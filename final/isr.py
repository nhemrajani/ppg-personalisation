"""Independent study, redesigned (November 2026).

"The cost of knowing someone's normal: per-person baselines inside a wearable
foundation model."

This module holds everything the Colab notebooks reuse, so no step exists in
two slightly different versions. It builds on the verified pipeline in the
ppg-personalisation repository (src.data, src.preprocess, src.papagei, src.ridge)
and adds only what the redesign needs.

Three questions:
  Q1  Label-free personalisation. Can a small stored summary of a person's own
      unlabelled signal improve the shared model, with no ground truth from them?
  Q2  A fair cost frontier. What do labels buy on top, once the population
      model is calibrated and every setting is chosen without seeing test data?
  Q3  Towards prediction. Does distance from a person's own baseline flag a
      physiological shift better than distance from the population, and how
      many minutes of baseline does it take?

Fixes to the autumn design, each enforced in code rather than promised:
  * The population model is recalibrated on out-of-fold population predictions,
    so a gain from personalisation cannot be the ridge's pull towards the mean.
  * Every hyperparameter is chosen by cross-validation that never sees the
    target's test block: subject-grouped folds for the population model, and
    contiguous folds inside the adaptation block for per-person models.
  * Windows never straddle two blocks with different roles, so no adaptation
    window overlaps a test window in time.
  * Budgets are reported under two protocols: mixed-activity (separates data
    volume from activity mix) and forward-in-time (what a device would see).
  * Every arm is placed on one cost axis: parameters and bytes stored per person.
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.ridge import Standardiser, group_fold_indices, mae

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
WINDOW_S = 8
SHIFT_S = 2
FS_MODEL = 125
INPUT_LENGTH = 1250
ACC_HZ = 32
ALPHAS = np.logspace(-1, 6, 15)
C1_LAMBDAS = np.logspace(0, 6, 13)
BLOCK_MIN = 2.0          # mixed-activity protocol: block length in minutes
FORWARD_POOL = 0.4       # forward protocol: first 40% is the adaptation pool
FORWARD_GAP = 0.1        # then a 10% gap, then the test block
BUDGETS_MIN = [1, 2, 5, 10, 20, np.inf]   # inf = everything in the pool
DETECT_BUDGETS_MIN = [1, 2, 5, 10]
EVENT_DELTA_BPM = 20     # a "shift" is heart rate 20 BPM above the person's resting level
REST_ACTIVITY = 1        # PPG-DaLiA code for sitting
BOOTSTRAP = 2000
ACTIVITY_NAMES = {0: "transition", 1: "sitting", 2: "stairs", 3: "table soccer", 4: "cycling",
                  5: "driving", 6: "lunch", 7: "walking", 8: "working"}


# --------------------------------------------------------------------------
# Step 1: embeddings, plus two label-free signals a device would also have
# --------------------------------------------------------------------------
def spectral_heart_rate(windows: np.ndarray) -> np.ndarray:
    """Heart rate read off the PPG spectrum, in BPM, with no learned model.

    The model-ready window is 8 s of signal centre-padded to 10 s, so only the
    middle 1,000 samples are real. The peak between 0.6 and 3.5 Hz (36-210 BPM)
    of a Hann-windowed, zero-padded FFT is taken. Reliable at rest, unreliable
    during motion: that is why it is only used on a person's stillest windows.
    """
    real = 8 * FS_MODEL
    left = (INPUT_LENGTH - real) // 2
    x = windows[:, left:left + real]
    x = x - x.mean(axis=1, keepdims=True)
    n_fft = 8192
    spec = np.abs(np.fft.rfft(x * np.hanning(real), n=n_fft, axis=1))
    freqs = np.fft.rfftfreq(n_fft, d=1 / FS_MODEL)
    band = (freqs >= 0.6) & (freqs <= 3.5)
    return freqs[band][spec[:, band].argmax(axis=1)] * 60


def wrist_motion(acc: np.ndarray, start_second: np.ndarray) -> np.ndarray:
    """Standard deviation of wrist acceleration magnitude in each window."""
    mag = np.sqrt((np.asarray(acc, float) ** 2).sum(axis=1))
    out = np.empty(len(start_second))
    for i, s in enumerate(start_second):
        lo = int(round(s * ACC_HZ))
        seg = mag[lo:lo + WINDOW_S * ACC_HZ]
        out[i] = seg.std() if len(seg) else np.nan
    return out


def build_embeddings(out_dir: Path, backbones=("p", "s"), device: str | None = None) -> pd.DataFrame:
    """Preprocess every subject once and embed with each backbone.

    Writes index.parquet (one row per window) and emb_<backbone>.npy, and returns
    the index. Uses PaPaGei's published preprocessing through src.preprocess,
    unmodified, and the as-recorded signal polarity.
    """
    import torch
    from src.data import available_subjects, load_subject
    from src.papagei import embed, load_backbone
    from src.preprocess import preprocess_subject

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    models = {b: load_backbone(b, device) for b in backbones}
    parts, embs = [], {b: [] for b in backbones}
    started = time.time()
    for subject in available_subjects():
        sw = preprocess_subject(subject)
        acc = load_subject(subject)["signal"]["wrist"]["ACC"]
        sid = int(subject[1:])
        parts.append(pd.DataFrame({
            "subject": sid,
            "start_s": sw.start_second.astype(float),
            "hr": sw.heart_rate.astype(float),
            "activity": sw.activity.astype(int),
            "spectral_hr": spectral_heart_rate(sw.windows),
            "motion": wrist_motion(acc, sw.start_second),
        }))
        for b, model in models.items():
            rows = []
            for lo in range(0, len(sw.windows), 256):
                batch = torch.from_numpy(sw.windows[lo:lo + 256]).unsqueeze(1).to(device)
                rows.append(embed(model, batch).float().cpu().numpy())
            embs[b].append(np.concatenate(rows))
        print(f"  {subject}: {len(sw.windows):5d} windows", flush=True)
    index = pd.concat(parts, ignore_index=True)
    index.to_parquet(out_dir / "index.parquet")
    for b in backbones:
        e = np.concatenate(embs[b]).astype(np.float32)
        assert len(e) == len(index) and np.isfinite(e).all()
        np.save(out_dir / f"emb_{b}.npy", e)
    (out_dir / "environment.json").write_text(json.dumps({
        "device": device, "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "rows": int(len(index)), "seconds": round(time.time() - started, 1),
    }, indent=2))
    return index


def load_embeddings(out_dir: Path, backbone: str) -> tuple[pd.DataFrame, np.ndarray]:
    out_dir = Path(out_dir)
    return pd.read_parquet(out_dir / "index.parquet"), np.load(out_dir / f"emb_{backbone}.npy")


# --------------------------------------------------------------------------
# Step 2: splitting
# --------------------------------------------------------------------------
@dataclass
class Split:
    pool: np.ndarray   # row indices (into the subject's rows) available for adaptation, in time order
    test: np.ndarray   # row indices for testing
    blocks: np.ndarray # block id of each pool row (for evenly spread budgets)


def _inside(start: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Windows that start and end inside [lo, hi): no straddling a boundary."""
    return (start >= lo) & (start + WINDOW_S <= hi)


def split_subject(start_s: np.ndarray, protocol: str) -> Split:
    """Adaptation pool and test block for one subject.

    mixed:   the recording is cut into 2-minute blocks; even blocks form the pool,
             odd blocks the test set. Both see every activity, so the budget
             measures volume rather than activity mix.
    forward: first 40% is the pool, then a 10% gap, then the rest is test. This is
             what a device sees: calibrate early, be judged later.
    """
    end = start_s.max() + WINDOW_S
    if protocol == "mixed":
        width = BLOCK_MIN * 60
        n_blocks = int(np.ceil(end / width))
        pool, test, blk = [], [], []
        for b in range(n_blocks):
            rows = np.flatnonzero(_inside(start_s, b * width, (b + 1) * width))
            if b % 2 == 0:
                pool.append(rows); blk.append(np.full(len(rows), b))
            else:
                test.append(rows)
        return Split(np.concatenate(pool), np.concatenate(test), np.concatenate(blk))
    if protocol == "forward":
        cut1, cut2 = FORWARD_POOL * end, (FORWARD_POOL + FORWARD_GAP) * end
        pool = np.flatnonzero(_inside(start_s, 0, cut1))
        test = np.flatnonzero(_inside(start_s, cut2, end + 1))
        return Split(pool, test, (start_s[pool] // (BLOCK_MIN * 60)).astype(int))
    raise ValueError(protocol)


def budget_rows(split: Split, start_s: np.ndarray, minutes: float | None, protocol: str) -> np.ndarray:
    """The adaptation rows a budget of `minutes` buys.

    forward: the first `minutes` of the pool, as a device would accumulate them.
    mixed:   whole blocks spread evenly across the pool, then trimmed to the budget,
             so a small budget still samples the whole day.
    """
    pool = split.pool
    if minutes is None or not np.isfinite(minutes):
        return pool
    n_windows = int(minutes * 60 / SHIFT_S)
    if protocol == "forward":
        return pool[:n_windows]
    blocks = np.unique(split.blocks)
    per_block = max(1, int(BLOCK_MIN * 60 / SHIFT_S) - WINDOW_S // SHIFT_S)
    k = min(len(blocks), max(1, int(np.ceil(n_windows / per_block))))
    chosen = blocks[np.unique(np.linspace(0, len(blocks) - 1, k).round().astype(int))]
    rows = pool[np.isin(split.blocks, chosen)]
    if len(rows) > n_windows:   # trim evenly within the chosen blocks
        rows = rows[np.unique(np.linspace(0, len(rows) - 1, n_windows).round().astype(int))]
    return rows


def assert_no_leakage(start_s: np.ndarray, adapt: np.ndarray, test: np.ndarray) -> None:
    """No adaptation window may overlap any test window in time."""
    if len(adapt) == 0 or len(test) == 0:
        return
    a = np.sort(start_s[adapt]); t = np.sort(start_s[test])
    pos = np.searchsorted(a, t)
    for side in (pos - 1, pos):
        ok = (side >= 0) & (side < len(a))
        gap = np.abs(t[ok] - a[side[ok]])
        assert (gap >= WINDOW_S).all(), "an adaptation window overlaps a test window"


# --------------------------------------------------------------------------
# Step 3: the population model, calibrated
# --------------------------------------------------------------------------
@dataclass
class Population:
    scaler: Standardiser
    alpha: float
    cal_a: float
    cal_b: float
    w: np.ndarray        # weights in standardised space
    b0: float            # intercept in standardised space
    mean_emb: np.ndarray # population mean of standardised embeddings

    def raw(self, x_std: np.ndarray) -> np.ndarray:
        return x_std @ self.w + self.b0

    def predict(self, x_std: np.ndarray) -> np.ndarray:
        return self.cal_a + self.cal_b * self.raw(x_std)


def _gram(x, y, weights=None):
    """Weighted, centred sufficient statistics for ridge with a free intercept."""
    wts = np.ones(len(x)) if weights is None else weights / weights.mean()
    sw = wts.sum()
    xm = (wts[:, None] * x).sum(0) / sw
    ym = float((wts * y).sum() / sw)
    xc = x - xm
    xw = xc * wts[:, None]
    return xw.T @ xc, xw.T @ (y - ym), xm, ym


def _solve(stats, alpha):
    g, xty, xm, ym = stats
    v = np.linalg.solve(g + alpha * np.eye(len(g)), xty)
    return v, ym - xm @ v


def fit_population(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5,
                   weights: np.ndarray | None = None, fixed: "Population | None" = None) -> Population:
    """Ridge on the population, alpha chosen on subject-grouped folds by MAE,
    then a global two-parameter recalibration fitted on out-of-fold predictions.

    The recalibration is shared by everyone and costs nothing per person. It is
    there so that the ridge's shrinkage towards the mean heart rate, which makes
    high-heart-rate people look under-predicted, is not later credited to
    personalisation.

    With `fixed`, alpha, calibration and scaler are reused from an earlier fit and
    only the weights are refitted (used for similarity reweighting, so that the
    reweighted model differs from Arm A in the weighting alone).
    """
    if fixed is not None:
        xs = fixed.scaler(x)
        v, c = _solve(_gram(xs, y, weights), fixed.alpha)
        return Population(fixed.scaler, fixed.alpha, fixed.cal_a, fixed.cal_b, v, float(c), fixed.mean_emb)
    scaler = Standardiser.fit(x)
    xs = scaler(x)
    oof = np.zeros((len(ALPHAS), len(y)))
    for f in group_fold_indices(groups, folds):
        tr = np.ones(len(y), bool); tr[f] = False
        stats = _gram(xs[tr], y[tr], None if weights is None else weights[tr])
        for i, a in enumerate(ALPHAS):
            v, c = _solve(stats, a)
            oof[i, f] = xs[f] @ v + c
    best = int(np.abs(oof - y).mean(axis=1).argmin())
    alpha = float(ALPHAS[best])
    cal_b, cal_a = np.polyfit(oof[best], y, 1)
    v, c = _solve(_gram(xs, y, weights), alpha)
    return Population(scaler, alpha, float(cal_a), float(cal_b), v, float(c), xs.mean(0))


_POP_CACHE: dict = {}


def population_for(index: pd.DataFrame, emb: np.ndarray, backbone: str, target: int) -> Population:
    """Leave-one-subject-out population model, fitted once per (backbone, target)."""
    key = (backbone, int(target), len(index))
    if key not in _POP_CACHE:
        rows = (index["subject"] != target).to_numpy()
        _POP_CACHE[key] = fit_population(emb[rows], index.loc[rows, "hr"].to_numpy(),
                                         index.loc[rows, "subject"].to_numpy())
    return _POP_CACHE[key]


# --------------------------------------------------------------------------
# Step 4: the arms
# --------------------------------------------------------------------------
# family, parameters stored per person, meaning
ARMS = {
    "A_raw":         ("population", 0,   "Population ridge, uncalibrated (the autumn baseline)"),
    "A":             ("population", 0,   "Population ridge, globally recalibrated: the baseline to beat"),
    "LF_centre":     ("label-free", 512, "Shift the person's embeddings onto the population mean"),
    "LF_reweight":   ("label-free", 0,   "Refit the population with similar people weighted up (stores 14 weights)"),
    "LF_rest":       ("label-free", 1,   "One offset, calibrated on the person's stillest moments using the signal's own spectral heart rate"),
    "L_offset":      ("labelled",   1,   "One offset from chest-strap labels"),
    "L_affine":      ("labelled",   2,   "Scale and offset from chest-strap labels"),
    "L_ridge":       ("labelled",   513, "Per-person ridge pulled towards the population, strength chosen by CV inside the adaptation block"),
}
STORED_FLOATS = {"A_raw": 0, "A": 0, "LF_centre": 512, "LF_reweight": 14, "LF_rest": 1,
                 "L_offset": 1, "L_affine": 2, "L_ridge": 513}


def _still_rows(motion: np.ndarray, frac: float = 0.25) -> np.ndarray:
    """The stillest quarter of windows, by wrist motion. No labels used."""
    k = max(1, int(np.ceil(frac * len(motion))))
    return np.argsort(motion)[:k]


def _per_person_ridge(xa, ya, pop: Population) -> tuple[np.ndarray, float, float]:
    """Ridge pulled towards the (recalibrated) population solution.

    Minimises |y - Xv - c|^2 + lambda |v - w_A|^2, c unpenalised, where w_A is
    Arm A's weight vector on the recalibrated scale, so a very large lambda
    reproduces Arm A. Lambda is chosen by 5 contiguous folds inside the
    adaptation block only. With fewer than 25 windows there is not enough to
    choose with, and Arm A itself is returned.
    """
    w_a = pop.cal_b * pop.w
    c_a = pop.cal_a + pop.cal_b * pop.b0
    if len(ya) < 25:
        return w_a, c_a, float("inf")

    def solve(x, y, lam):
        xm, ym = x.mean(0), y.mean()
        xc = x - xm
        v = np.linalg.solve(xc.T @ xc + lam * np.eye(x.shape[1]), xc.T @ (y - ym) + lam * w_a)
        return v, ym - xm @ v

    folds = np.array_split(np.arange(len(ya)), 5)
    scores = []
    for lam in C1_LAMBDAS:
        err = 0.0
        for f in folds:
            tr = np.ones(len(ya), bool); tr[f] = False
            v, c = solve(xa[tr], ya[tr], lam)
            err += np.abs(xa[f] @ v + c - ya[f]).sum()
        scores.append(err)
    lam = float(C1_LAMBDAS[int(np.argmin(scores))])
    v, c = solve(xa, ya, lam)
    return v, c, lam


def run_arms(xs_t: np.ndarray, rows_t: pd.DataFrame, adapt: np.ndarray, test: np.ndarray,
             pop: Population, pop_reweighted: Population | None) -> dict[str, np.ndarray]:
    """Predictions on the test block for every arm, for one person and budget."""
    xa, xt = xs_t[adapt], xs_t[test]
    ya = rows_t["hr"].to_numpy()[adapt]
    base_a, base_t = pop.predict(xa), pop.predict(xt)
    out = {"A_raw": pop.raw(xt), "A": base_t}
    # label-free
    shift = pop.mean_emb - xa.mean(0)
    out["LF_centre"] = pop.predict(xt + shift)
    out["LF_reweight"] = pop_reweighted.predict(xt) if pop_reweighted is not None else base_t
    still = _still_rows(rows_t["motion"].to_numpy()[adapt])
    pseudo = rows_t["spectral_hr"].to_numpy()[adapt][still]
    out["LF_rest"] = base_t + float(np.median(pseudo - base_a[still]))
    # labelled
    out["L_offset"] = base_t + float(np.median(ya - base_a))
    if len(ya) >= 3 and np.ptp(base_a) > 0:
        b, a = np.polyfit(base_a, ya, 1)
        out["L_affine"] = a + b * base_t
    else:
        out["L_affine"] = out["L_offset"]
    v, c, _ = _per_person_ridge(xa, ya, pop)
    out["L_ridge"] = xt @ v + c
    return out


def similarity_weights(xs_pop: np.ndarray, groups: np.ndarray, target_mean: np.ndarray) -> np.ndarray:
    """Weight each population window by how close its person is to the target.

    Distance between the target's mean embedding (unlabelled adaptation windows)
    and each population subject's mean; weight exp(-d^2 / median d^2).
    """
    subj = np.unique(groups)
    means = np.stack([xs_pop[groups == s].mean(0) for s in subj])
    d2 = ((means - target_mean) ** 2).sum(1)
    w_s = np.exp(-d2 / np.median(d2))
    return w_s[np.searchsorted(subj, groups)]


def run_estimation(index: pd.DataFrame, emb: np.ndarray, backbone: str,
                   protocols=("mixed", "forward"), budgets=BUDGETS_MIN, verbose=True) -> pd.DataFrame:
    """Q1 and Q2: every arm, every subject, every budget, both protocols."""
    records = []
    subjects = sorted(index["subject"].unique())
    for target in subjects:
        is_t = (index["subject"] == target).to_numpy()
        pop_rows = ~is_t
        pop = population_for(index, emb, backbone, target)
        rows_t = index[is_t].reset_index(drop=True)
        xs_t = pop.scaler(emb[is_t])
        xs_pop = pop.scaler(emb[pop_rows])
        start = rows_t["start_s"].to_numpy()
        for protocol in protocols:
            split = split_subject(start, protocol)
            test = split.test
            yt = rows_t["hr"].to_numpy()[test]
            for minutes in budgets:
                adapt = budget_rows(split, start, minutes, protocol)
                if len(adapt) == 0:
                    continue
                assert_no_leakage(start, adapt, test)
                wts = similarity_weights(xs_pop, index.loc[pop_rows, "subject"].to_numpy(), xs_t[adapt].mean(0))
                pop_rw = fit_population(emb[pop_rows], index.loc[pop_rows, "hr"].to_numpy(),
                                        None, weights=wts, fixed=pop)
                preds = run_arms(xs_t, rows_t, adapt, test, pop, pop_rw)
                for arm, p in preds.items():
                    records.append({
                        "backbone": backbone, "protocol": protocol, "subject": target,
                        "budget_min": minutes,
                        "adapt_minutes": len(adapt) * SHIFT_S / 60,
                        "arm": arm, "family": ARMS[arm][0], "params": ARMS[arm][1],
                        "bytes": STORED_FLOATS[arm] * 4,
                        "mae": mae(yt, p), "bias": float(np.mean(p - yt)), "n_test": len(test),
                    })
        if verbose:
            print(f"  S{target} done", flush=True)
    return pd.DataFrame(records)


# --------------------------------------------------------------------------
# Step 5: Q3, detecting a physiological shift
# --------------------------------------------------------------------------
def _auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _balanced_accuracy(flag: np.ndarray, label: np.ndarray) -> float:
    if label.all() or (~label).all():
        return float("nan")
    return float(0.5 * (flag[label].mean() + (~flag[~label]).mean()))


DETECTORS = {
    "pop_hr":      ("population", 0,    "Model's heart rate above the population's resting level + 20"),
    "personal_hr": ("personal",   1,    "Model's heart rate above the person's own resting level + 20 (level learned label-free)"),
    "pop_embed":   ("population", 0,    "Embedding far from the population's resting embeddings"),
    "personal_embed": ("personal", 1024, "Embedding far from the person's own still-moment embeddings (mean and spread)"),
}


def run_detection(index: pd.DataFrame, emb: np.ndarray, backbone: str,
                  budgets=DETECT_BUDGETS_MIN, verbose=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Q3. The event is ground truth used only for scoring: a test window whose
    chest-strap heart rate is at least 20 BPM above that person's median while
    sitting. Every detector is label-free for the target person.

    The baseline is the first `minutes` of the recording (a device calibrating
    when it is first worn). The test block is everything after the largest
    baseline, so it is identical at every budget and never overlaps a baseline.
    Returns per-subject metrics, and pooled scores for a pooled AUROC.
    """
    rec, pooled = [], []
    for target in sorted(index["subject"].unique()):
        is_t = (index["subject"] == target).to_numpy()
        pop_rows = ~is_t
        idx_pop = index[pop_rows]
        pop = population_for(index, emb, backbone, target)
        xs_pop = pop.scaler(emb[pop_rows])
        rest_pop = (idx_pop["activity"] == REST_ACTIVITY).to_numpy()
        pop_rest_hr = float(np.median(idx_pop["hr"].to_numpy()[rest_pop]))
        mu_p, sd_p = xs_pop[rest_pop].mean(0), xs_pop[rest_pop].std(0) + 1e-6
        d_pop_rest = np.sqrt((((xs_pop[rest_pop] - mu_p) / sd_p) ** 2).mean(1))
        thr_pop_embed = float(np.percentile(d_pop_rest, 95))

        rows_t = index[is_t].reset_index(drop=True)
        xs_t = pop.scaler(emb[is_t])
        start = rows_t["start_s"].to_numpy()
        hr = rows_t["hr"].to_numpy()
        rest_t = rows_t["activity"].to_numpy() == REST_ACTIVITY
        true_rest = float(np.median(hr[rest_t])) if rest_t.any() else float(np.percentile(hr, 20))
        test = np.flatnonzero(start >= max(budgets) * 60)   # same test block at every budget
        event = hr[test] >= true_rest + EVENT_DELTA_BPM
        pred_t = pop.predict(xs_t)
        d_pop_t = np.sqrt((((xs_t[test] - mu_p) / sd_p) ** 2).mean(1))
        for minutes in budgets:
            base = np.flatnonzero(start + WINDOW_S <= minutes * 60)
            if len(base) < 8:
                continue
            assert_no_leakage(start, base, test)
            still = base[_still_rows(rows_t["motion"].to_numpy()[base])]
            personal_rest = float(np.median(pred_t[still]))
            mu_b, sd_b = xs_t[still].mean(0), xs_t[still].std(0) + 1e-6
            d_b_base = np.sqrt((((xs_t[still] - mu_b) / sd_b) ** 2).mean(1))
            d_b_t = np.sqrt((((xs_t[test] - mu_b) / sd_b) ** 2).mean(1))
            scores = {
                "pop_hr": pred_t[test] - (pop_rest_hr + EVENT_DELTA_BPM),
                "personal_hr": pred_t[test] - (personal_rest + EVENT_DELTA_BPM),
                "pop_embed": d_pop_t - thr_pop_embed,
                "personal_embed": d_b_t - float(np.percentile(d_b_base, 95)),
            }
            for det, s in scores.items():
                rec.append({"backbone": backbone, "subject": target, "budget_min": minutes,
                            "detector": det, "kind": DETECTORS[det][0], "bytes": DETECTORS[det][1] * 4,
                            "auroc_within": _auroc(s, event),
                            "balanced_acc": _balanced_accuracy(s > 0, event),
                            "event_rate": float(event.mean()), "n_test": len(test)})
                pooled.append(pd.DataFrame({"backbone": backbone, "subject": target, "budget_min": minutes,
                                            "detector": det, "score": s, "event": event}))
        if verbose:
            print(f"  S{target} done", flush=True)
    return pd.DataFrame(rec), pd.concat(pooled, ignore_index=True)


def pooled_auroc(pooled: pd.DataFrame) -> pd.DataFrame:
    """AUROC with every person's windows pooled. Unlike a within-person AUROC,
    this rewards a threshold that is right for each person, which is the point
    of a personal baseline."""
    return (pooled.groupby(["backbone", "budget_min", "detector"])
            .apply(lambda g: _auroc(g["score"].to_numpy(), g["event"].to_numpy().astype(bool)))
            .rename("auroc_pooled").reset_index())


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def paired_vs(df: pd.DataFrame, metric: str, key: str, reference: str, by: list[str],
              lower_is_better: bool = True, seed: int = 0) -> pd.DataFrame:
    """Improvement of every arm over `reference`, paired by subject, with a
    bootstrap interval that resamples subjects (the unit that varies), not windows.
    Positive always means better than the reference."""
    rng = np.random.default_rng(seed)
    out = []
    for keys, g in df.groupby(by):
        wide = g.pivot_table(index="subject", columns=key, values=metric)
        if reference not in wide:
            continue
        for arm in wide.columns:
            diff = (wide[reference] - wide[arm]) if lower_is_better else (wide[arm] - wide[reference])
            diff = diff.dropna().to_numpy()
            if len(diff) == 0:
                continue
            boots = rng.choice(diff, (BOOTSTRAP, len(diff))).mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            row = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
            row.update({key: arm, "mean_improvement": float(diff.mean()), "ci_low": float(lo),
                        "ci_high": float(hi), "better_in": int((diff > 0).sum()), "n_subjects": len(diff),
                        "detectable": bool(lo > 0 or hi < 0)})
            out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Exploratory analysis of the representation
# --------------------------------------------------------------------------
def identity_share(emb: np.ndarray, subject: np.ndarray, hr: np.ndarray) -> dict:
    """How much of the embedding is 'who you are' versus 'what your heart is doing'.

    subject_share: fraction of total (standardised) variance that lies between
    subjects' means. hr_share: fraction of variance explained by a straight-line
    fit of each dimension on heart rate. Both are averaged over dimensions.
    """
    x = (emb - emb.mean(0)) / (emb.std(0) + 1e-9)
    total = (x ** 2).mean(0)
    means = pd.DataFrame(x).groupby(subject).transform("mean").to_numpy()
    between = (means ** 2).mean(0)
    h = (hr - hr.mean()) / hr.std()
    beta = (x * h[:, None]).mean(0)
    explained = beta ** 2
    return {"subject_share": float((between / total).mean()),
            "hr_share": float((explained / total).mean())}


def subject_id_accuracy(emb: np.ndarray, index: pd.DataFrame) -> float:
    """Can the embedding say who you are? Train on the first half of each
    person's recording, test on the second half (no overlapping windows)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    tr, te = [], []
    for s, g in index.groupby("subject"):
        mid = g["start_s"].median()
        tr.extend(g.index[g["start_s"] + WINDOW_S <= mid]); te.extend(g.index[g["start_s"] >= mid])
    sc = StandardScaler().fit(emb[tr])
    clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(emb[tr]), index.loc[tr, "subject"])
    return float((clf.predict(sc.transform(emb[te])) == index.loc[te, "subject"]).mean())
