import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(figsize=(11,4.2),dpi=200); ax.set_xlim(0,110); ax.set_ylim(0,42); ax.axis('off')
DARK='#333333'; MID='#555555'
ax.add_patch(FancyArrowPatch((6,38),(104,38),arrowstyle='-|>',mutation_scale=14,color='#2F5D8A',lw=1.6))
ax.text(55,40.2,'the further ahead the question, the harder every model finds it',ha='center',fontsize=9,color='#2F5D8A',weight='bold')
jobs=[('Know the level','now · wrist PPG · minutes','THIS STUDY','#3B7D4F','Mostly solved','12.5 → 8.7 BPM with one free,\nlabel-free number per person',True),
      ('Spot a change','tonight · nightly data · days','SPRING 2027','#8A8A8A','Next','Explored in separate coursework\n(CPSC 1710); not part of this study',False),
      ('Forecast change','weeks ahead · spaceflight analogs','SPRING 2027','#8A8A8A','Open problem','Explored in separate coursework\n(CPSC 1100); not part of this study',False)]
for i,(t,sub,tag,col,badge,txt,main) in enumerate(jobs):
    x=4+i*35.5
    ax.add_patch(FancyBboxPatch((x,3),31,30,boxstyle='round,pad=0.4,rounding_size=1.2',fc='white' if main else '#F6F6F6',ec=col if main else '#BBBBBB',lw=1.8 if main else 1,ls='-' if main else '--'))
    ax.text(x+15.5,29.6,tag,ha='center',fontsize=8,color=col,weight='bold')
    ax.text(x+15.5,25.6,t,ha='center',fontsize=13,color=DARK if main else '#666666',weight='bold')
    ax.text(x+15.5,22.2,sub,ha='center',fontsize=8.2,color=MID)
    ax.add_patch(FancyBboxPatch((x+8.5,14.6),14,4.2,boxstyle='round,pad=0.2,rounding_size=0.8',fc=col if main else '#DDDDDD',ec='none'))
    ax.text(x+15.5,16.7,badge,ha='center',va='center',fontsize=9.5,color='white' if main else '#555555',weight='bold')
    ax.text(x+15.5,8.4,txt,ha='center',va='center',fontsize=8.3,color=MID)
plt.savefig('three_jobs.png',bbox_inches='tight',facecolor='white')
