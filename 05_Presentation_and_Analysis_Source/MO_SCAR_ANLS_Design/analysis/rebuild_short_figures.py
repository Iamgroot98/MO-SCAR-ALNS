"""Rebuild the two readable figures in the short deck, without rerunning search."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
r=json.loads((root/'evidence/notebook_small_6000_1000000.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.right':False,'axes.spines.top':False,'savefig.bbox':'tight'})
blue='#102751';teal='#067c8c'
x=np.array([a['evaluations'] for a in r['trace']])/1e6;y=np.array([a['hypervolume'] for a in r['trace']])
fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained')
ax.step(x,y,where='post',lw=2,color=blue);ax.set(xlabel='Evaluated schedules (millions)',ylabel='Training archive hypervolume')
ax.annotate('Final HV: 0.545255',xy=(1,y[-1]),xytext=(.59,.485),color=teal,arrowprops={'arrowstyle':'->','color':teal},fontsize=13)
ax.grid(alpha=.2);fig.savefig(root/'assets/short_convergence.pdf');plt.close(fig)
F=np.array([a['f'] for a in r['archive']]);b=np.array(r['best_f'])
fig,ax=plt.subplots(figsize=(9,3.6),layout='constrained')
p=ax.scatter(F[:,0],F[:,1],c=F[:,2],cmap='viridis',s=55,vmin=0,vmax=.15)
ax.scatter(b[0],b[1],marker='*',s=200,c='#b33f36',edgecolors='white',lw=.6,label='Historical scalar best')
ax.set(xlabel='Weighted delivery shortfall',ylabel='Normalized scheduled energy',xlim=(.35,1.03));ax.legend(fontsize=11,loc='upper right');ax.grid(alpha=.2)
fig.colorbar(p,ax=ax,label='Normalized CVaR loss');fig.savefig(root/'assets/short_front.pdf');plt.close(fig)
