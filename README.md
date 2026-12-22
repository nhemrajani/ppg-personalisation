# Can Per-Person Models Predict Changes in Health?

**MGT 690 Independent Study, Fall 2026 · Yale School of Management and Department of Computer Science, Yale University**
Neeharika (Neeha) Hemrajani · Advisor: Professor Sohee Park · Final report submitted 22 December 2026

Wearables increasingly monitor health far from a clinician: at home, in rural care and in space. Monitoring only helps if it can tell when a person's body has changed, and ideally warn before it does. This study asks how far per-person models get on three jobs that look progressively further ahead (knowing a person's normal level, spotting a change, forecasting it), and what each step of personalisation costs.

**Read the work:** [final report (PDF)](report/IS-Final-Report-Neeha-Hemrajani.pdf) · [poster (PDF)](report/IS-Poster-Neeha-Hemrajani.pdf)

## Main results (PPG-DaLiA, 15 people, wrist PPG against a chest-strap ECG)

| | Error per person (BPM) |
|---|---|
| Shared model, no personal data | 12.5 |
| + one free number: the watch's own resting reading in the first 10 minutes, no labels | **8.7** |
| + 20 minutes of chest-strap labels (per-person model) | 7.0 |
| MOMENT foundation model + free baseline + per-person head, 40 minutes of labels | **7.1** |

* **One free number does most of the work.** For the simple model, the label-free resting baseline gives 69% of the gain available with 20 minutes of labels (72% when labels come only from earlier in the day).
* **A few minutes of labels hurt.** With 1 to 2 minutes, every labelled method is worse than none; labels pay only past about 5 minutes.
* **PaPaGei:** a 513-number per-person head matches LoRA and full fine-tuning (about 5 million weights). Given the same inputs as the simple model, its embedding adds no clear gain (+0.4 BPM, interval includes zero).
* **MOMENT** (about 385 million parameters): its embedding adds a small, detectable gain (+0.9 BPM, 95% interval 0.1 to 1.7), the free step matters less (22% of the gain) and labels matter more. How much personalisation pays depends on the representation.

## Hypotheses and verdicts

| | Hypothesis | Verdict |
|---|---|---|
| H1 | A free, label-free personal baseline improves a shared heart-rate model | Supported: 12.5 to 8.7 BPM, interval for the gain 0.5 to 8.2 |
| H2 | Labels and more flexible personalisation add a worthwhile gain on top | Partly: +1.8 BPM at 20 minutes, but only past about 5 minutes, and 69 to 72% of the total gain is free |
| H3 | Personalising PaPaGei beats the simple model on the same inputs | Not supported: +0.4 (P) and +0.2 (S) BPM, intervals include zero |
| H3b | MOMENT does better than PaPaGei on the same test | Supported, modestly: +0.9 BPM over the simple model, interval 0.1 to 1.7, 15 people |
| H4 | A personal baseline catches real events better than a population rule (CPSC 1710) | Supported across people: 46% vs 25% of 24 COVID-19 onsets in 23 people, p = 0.006; in one person's WHOOP data 35% vs 26%, interval reaches zero |
| H5 | An early change forecasts the size of a later change (CPSC 1100, with Alison Yee) | Not supported for the planned early window; one later signal in NASA bed rest did not replicate in illness |

The COVID-19 test uses the Stanford COVID-19 wearables data (Mishra et al., 2020): 119 people set the population line; of 32 infected people with symptom-onset dates, 23 had at least 35 nights of data before onset (24 onsets). The companion studies on spotting change (CPSC 1710) and forecasting change (CPSC 1100) are in separate repositories.

## What comes next (Spring 2027)

The next term moves to the open problem this report identifies: forecasting change before it happens. The centrepiece is an **open benchmark for per-person forecasting with wearable data**, designed for remote and spaceflight health monitoring, where no clinician is nearby and no population norm fits each crew member. Methods will be scored on lead time against false alarms, as this term scored cost against accuracy. By May 2027 the aim is to release the benchmark and its per-person evaluation toolkit in this repository and to submit a single paper combining the three studies for peer review.

## Repository layout

```
report/                    final report and poster (PDF)
final/                     Fall 2026 final analysis (start here)
  notebooks/
    IS Final Notebook.ipynb          the method step by step, every number in the report (CPU, minutes)
    IS PaPaGei Frontier.ipynb        PaPaGei-P and -S: frozen, free baseline, offset, scale and offset, per-person head
    IS PaPaGei Fine-tuning.ipynb     LoRA and full fine-tuning (Colab GPU)
    IS PaPaGei Frontier v2.ipynb     fairness check: same inputs as the simple model
    IS MOMENT Comparison.ipynb       the same ladder and fairness check on MOMENT, plus add-on sizes
    01_data_eda_embeddings.ipynb     builds the windows and PaPaGei embeddings (Colab)
  isr.py                   helpers the Colab notebooks import
  figures/                 figures in the report, regenerated by the notebooks
  figures_src/             scripts for the diagrams (python final/figures_src/papagei_pipeline.py)
src/, docs/, figures/, results/   earlier pipeline (September to early November 2026), still used to build the windows
```

**Data.** PPG-DaLiA (Reiss et al., 2019) is public: https://archive.ics.uci.edu/dataset/495/ppg+dalia. No data, embeddings or weights are committed. `01_data_eda_embeddings.ipynb` downloads the data and weights and writes `index.parquet` and the embedding tables; MOMENT embeddings come from `src/embed_moment.py`.

**Running it.** Put `index.parquet` (and the embeddings, for the foundation-model notebooks) in `MyDrive/IS Redesign (Nov 2026)/results/embeddings/` and run the notebook in Colab, or set `IS_PROJECT` to a local folder with the same layout.

**Known caveat.** In `IS MOMENT Comparison.ipynb` the ridge penalty chosen for PaPaGei's heads sits at the edge of the searched range for all 15 people, so PaPaGei's per-person and fairness-check figures may shift slightly with a wider search. MOMENT's penalties do not reach the edge. This is listed in the report's limitations.

## How the study changed

The September proposal planned a six-method cost-accuracy frontier for personalising PaPaGei. The first round was built as a large agent-written pipeline (`src/`). Before the mid-term the design was rebuilt in the open, one step per notebook cell, after two problems surfaced: the methods were hard to check from the outside, and the comparison lacked a fair, free personal baseline, so a gain from adapting the foundation model could simply have been the gain from knowing each person's level. Putting that free baseline first changed the conclusion. The earlier pipeline's write-up is kept in [docs/earlier-pipeline.md](docs/earlier-pipeline.md).

## Citation

See [CITATION.cff](CITATION.cff). Hemrajani, N. (2026). *Can per-person models predict changes in health?* MGT 690 Independent Study final report, Yale University.

## Use of AI

Claude (Anthropic) was used as a coding agent to build and run the notebooks and to help draft text. The research questions, the redesign, the comparisons and the conclusions are the author's; every number is produced by notebook code from the data.

Drafted by Claude (Anthropic), based on the direction of Neeharika Hemrajani.
