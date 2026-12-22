import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(figsize=(13,6.4),dpi=200); ax.set_xlim(0,130); ax.set_ylim(-1.5,64); ax.axis('off')
DARK='#333333'; MID='#555555'; RED='#B5392F'; GREEN='#3B7D4F'
def box(x,y,w,h,fc,ec='#9A9A9A',lw=1,ls='-'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.0',fc=fc,ec=ec,lw=lw,ls=ls))
def arrow(x1,y1,x2,y2,c='#777777'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,color=c,lw=1.3))
def T(x,y,s,fs=8,c=MID,**k): ax.text(x,y,s,fontsize=fs,color=c,ha=k.pop('ha','center'),va=k.pop('va','center'),**k)
T(1,62,'How PaPaGei turns a wrist-PPG window into a heart-rate estimate in this study',12.5,DARK,ha='left')
T(1,58.6,'Grey parts are frozen and shared by everyone; red parts are fitted to one person (the personalisation ladder, Section 5.4).',9,'#666666',ha='left')
# pretraining
box(41,44,48,10,'#F6F6F6',ls='--')
T(65,51.6,'Pretraining, done once (Pillai et al., 2025)',8.6,DARK,weight='bold')
T(65,48.6,'20M PPG segments · 13,500 people · 57,000 hours',8)
T(65,46.0,'PaPaGei-P learns who a person is; PaPaGei-S ignores identity',7.6)
arrow(65,43.6,65,40.4)
y0,h=12,26
# 1
box(1,y0,20,h,'white'); T(11,y0+h-2.2,'1  One window',8.8,DARK,weight='bold')
t=np.linspace(0,8,400); sig=np.sin(2*np.pi*1.15*t)+0.35*np.sin(2*np.pi*2.3*t+0.6)
ax.plot(3+t*2.0,y0+14+1.8*sig,color=GREEN,lw=1)
T(11,y0+7.5,'8 s of wrist PPG\nat 64 Hz',7.6); T(11,y0+3,'64,697 windows,\n15 people',7.6)
arrow(21.6,y0+h/2,24.4,y0+h/2)
# 2
box(25,y0,20,h,'white'); T(35,y0+h-2.2,'2  Make it fit',8.8,DARK,weight='bold')
ax.add_patch(plt.Rectangle((27,y0+12.5),16,3.6,fc='#DDDDDD',ec='none'))
ax.add_patch(plt.Rectangle((28.6,y0+12.5),12.8,3.6,fc=GREEN,ec='none',alpha=.55))
T(35,y0+18.2,'1,250-sample input',7.6)
T(35,y0+6.5,'resample to 125 Hz\n(1,000 samples), then\ncentre-pad to 10 s',7.6)
arrow(45.6,y0+h/2,48.4,y0+h/2)
# 3 encoder
box(49,y0-2,32,h+4,'#E9E9E9'); T(65,y0+h-0.2,'3  Frozen PaPaGei encoder',8.8,DARK,weight='bold')
widths=[3.4,3.4,3.2,3.0,2.8,2.6]; labels=['in','×3','×4','×4','×4','×2']; hs=[15,15,12.5,10,7.5,5]; x=51.8
for w,hh,l in zip(widths,hs,labels):
    ax.add_patch(plt.Rectangle((x,y0+14-hh/2),w,hh,fc='#BFC7CF',ec='#8892A0',lw=.8)); T(x+w/2,y0+14-hh/2-1.3,l,6.8); x+=w+1.0
T(65,y0+1.4,'1-D ResNet with 18 convolutional blocks,\nabout 5 million weights',7.6,'#444444')
arrow(81.6,y0+h/2,84.4,y0+h/2)
# 4 embedding
box(85,y0,13,h,'white'); T(91.5,y0+h-2.2,'4  Embedding',8.8,DARK,weight='bold')
for i in range(16):
    ax.add_patch(plt.Rectangle((89.6,y0+3.5+i*0.95),3.8,0.78,fc=plt.cm.Blues(0.25+0.6*((i*37)%16)/16),ec='none'))
T(91.5,y0+h-5,'512 numbers',7.6)
arrow(98.6,y0+h/2,101.4,y0+h/2)
# 5 head
box(102,y0,27,h,'#FBEDEC',ec=RED); T(115.5,y0+h-2.2,'5  Ridge head → heart rate',8.8,DARK,weight='bold')
T(115.5,y0+17.5,'Shared head: fitted on the\nother 14 people',7.6,'#444444')
T(115.5,y0+10.5,"Per-person head: refitted on the\nperson's own labels (513 numbers)",7.6,RED)
T(115.5,y0+3.5,'Scored against the chest-strap ECG',7.4)
# ladder
box(1,0,128,7.2,'white',ec=RED,ls='--')
T(65,5.0,'Where personalisation enters, cheapest first (numbers stored per person):',7.6,RED,weight='bold')
T(65,1.9,'free baseline (1, given to the head)  ·  offset (2)  ·  scale and offset (3)  ·  per-person head (513)  ·  LoRA (small part of the encoder)  ·  full fine-tuning (~5 million)',7.4,RED)
plt.savefig('final/figures/papagei_pipeline.png',bbox_inches='tight',facecolor='white')
