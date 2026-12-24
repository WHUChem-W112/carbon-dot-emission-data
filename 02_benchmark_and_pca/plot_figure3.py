"""Paired R² for 423 benchmark records by input set and splitting protocol."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
teal, rust, ink, muted = '#14647B', '#B4572F', '#20343B', '#53646B'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
                     'pdf.fonttype':42, 'svg.fonttype':'none', 'font.size':8.4, 'legend.frameon':False,
                     'axes.spines.right':False, 'axes.spines.top':False, 'axes.linewidth':.65,
                     'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink})
ab=pd.read_csv(base/'public_reanalysis_ablation.csv')
assert list(ab.input_set)==['All available inputs','All inputs except absorption peak',
                            'All inputs except TEM and lattice','Synthesis-time inputs']
fig,ax=plt.subplots(figsize=(6.65,2.85))
fig.subplots_adjust(left=.265,right=.96,bottom=.21,top=.73)
y=np.arange(4)
rand=ab.random20_r2_mean_10_seeds
grouped=ab.doi_grouped_5fold_oof_r2
assert np.isfinite([grouped,rand]).all() and (grouped<rand).all()
ax.hlines(y,grouped,rand,lw=1.8,color='#A6B5B8',zorder=1)
ax.scatter(grouped,y,marker='D',color=rust,s=32,label='Held-out papers',zorder=2)
ax.scatter(rand,y,color=teal,s=38,label='Random records',zorder=2)
for k,(g,h) in enumerate(zip(grouped,rand)):
    ax.annotate(f'{g:.3f}',(g,k),(-7,0),textcoords='offset points',ha='right',va='center',color=rust,fontsize=8.4)
    ax.annotate(f'{h:.3f}',(h,k),(7,0),textcoords='offset points',ha='left',va='center',color=teal,fontsize=8.4)
ax.set(xlim=(.17,.72),ylim=(3.55,-.55),yticks=y,yticklabels=['All fields','Without absorption','Without TEM / lattice','Presynthesis only'],xlabel='Coefficient of determination (R²)')
ax.tick_params(axis='y',length=0,pad=9)
ax.spines['left'].set_visible(False)
fig.legend(*ax.get_legend_handles_labels(),ncol=2,loc='upper center',bbox_to_anchor=(.61,.995))
ax.text(.5,1.05,'Line length = difference in R² between splits',ha='center',transform=ax.transAxes,color=muted,fontsize=8.3)
fig.canvas.draw()
fig.savefig(base/'Fig3_ablation.pdf',facecolor='white')
fig.savefig(base/'Fig3_ablation.png',dpi=600,facecolor='white')
fig.savefig(base/'Fig3_ablation.svg', facecolor='white')
fig.savefig(base/'Fig3_ablation.tiff',dpi=600,facecolor='white',pil_kwargs={'compression':'tiff_lzw'})
plt.close(fig)
