"""Rebuild the new figures and tables from the supplied million-evaluation JSON.
Run from the presentation folder: python analysis/rebuild_figures.py
Requires numpy and matplotlib. Does not rerun the optimizer.
"""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
r=json.loads((ROOT/'evidence/notebook_small_6000_1000000.json').read_text())
tr=r['trace']; x=np.array([t['evaluations'] for t in tr]);hv=np.array([t['hypervolume'] for t in tr]);sc=np.array([t['best_scalar'] for t in tr])
blue='#102751';teal='#067c8c';red='#b33f36'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':blue,'text.color':blue,'axes.titleweight':'bold','savefig.bbox':'tight'})
def save(fig,name):
 fig.savefig(ROOT/'assets'/f'{name}.pdf');fig.savefig(ROOT/'assets'/f'{name}.png',dpi=180);plt.close(fig)
def write(name,rows):
 with (ROOT/'evidence'/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def at(b):return tr[int(np.searchsorted(x,b,side='right')-1)]

fig,ax=plt.subplots(1,2,figsize=(12.6,3.75),layout='constrained')
ax[0].step(x/1e6,hv,where='post',color=blue,lw=1.8);ax[0].set(ylabel='Training archive hypervolume',title='Retained trade-off set improves')
ax[0].annotate(f"Final: {hv[-1]:.6f}",xy=(1,hv[-1]),xytext=(.51,.48),arrowprops={'arrowstyle':'->','color':teal},color=teal)
ax[1].step(x/1e6,sc,where='post',color=teal,lw=1.8);ax[1].set(ylabel='Best historical scalar (lower is better)',title='Scalar best stabilizes earlier')
ax[1].axvline(.3836,color=red,lw=1,ls='--');ax[1].text(.42,.385,'Last recorded improvement\n383,600 evaluations',color=red,fontsize=10)
for a in ax:a.set_xlabel('Search evaluations (millions)');a.grid(alpha=.18)
save(fig,'million_progress')

fig,ax=plt.subplots(1,2,figsize=(12.6,3.75),layout='constrained')
m=x>=900000;ax[0].step(x[m]/1000,hv[m],where='post',color=blue,lw=1.8);ax[0].ticklabel_format(axis='y',style='plain',useOffset=False);ax[0].set(xlabel='Search evaluations (thousands)',ylabel='Training archive hypervolume',title='Final 100,000 evaluations')
ax[0].annotate('Last gain at 999,727\n(iteration record)',xy=(999.727,hv[-1]),xytext=(922,.545251),fontsize=9,arrowprops={'arrowstyle':'->','color':teal})
ax[0].grid(alpha=.18)
bounds=list(range(0,1000001,100000));values=[r['initial_hypervolume']]+[at(b)['hypervolume'] for b in bounds[1:]];gain=100*np.diff(values)/np.array(values[:-1])
ax[1].bar(np.arange(1,11),gain,color=[blue]*8+[teal,red]);ax[1].set(xlabel='100,000-evaluation block',ylabel='Relative HV gain (%)',title='Later gains are much smaller',xticks=np.arange(1,11));ax[1].set_yscale('log');ax[1].grid(axis='y',alpha=.18)
save(fig,'million_tail')

F=np.array([e['f'] for e in r['archive']]);Ft=np.array([e['f_test'] for e in r['archive']]);bf=np.array(r['best_f'])
extra=json.loads((ROOT/'evidence/best_schedule_verification.json').read_text());bft=np.array(extra['best_test_objectives'])
fig,ax=plt.subplots(1,2,figsize=(12.6,3.75),layout='constrained')
for a,f,b,title in zip(ax,[F,Ft],[bf,bft],['Training: 50 fixed scenarios','Test: 100 independent scenarios']):
 p=a.scatter(f[:,0],f[:,1],c=f[:,2],vmin=0,vmax=max(F[:,2].max(),Ft[:,2].max()),cmap='viridis',s=36)
 a.scatter(b[0],b[1],marker='*',s=160,c=red,edgecolors='white',linewidths=.6,label='Historical scalar best')
 a.set(xlabel='Weighted delivery shortfall',ylabel='Normalized scheduled energy',title=title,xlim=(.35,1.03));a.grid(alpha=.18);a.legend(loc='upper right',fontsize=8)
fig.colorbar(p,ax=ax,shrink=.88,label='Normalized CVaR loss')
save(fig,'million_front')

hist=r['operator_history'];ex=np.array([h['evaluations'] for h in hist])/1e6
fig,ax=plt.subplots(1,2,figsize=(12.6,3.6),layout='constrained')
for a,group,title in zip(ax,['destroy','repair'],['Destroy selection probabilities','Repair selection probabilities']):
 for name in hist[0][group]:a.plot(ex,[h[group][name]['probability'] for h in hist],label=name.replace('_',' '),lw=1)
 a.set(xlabel='Search evaluations (millions)',ylabel='Selection probability',title=title,ylim=(0,1));a.legend(fontsize=8,loc='upper right');a.grid(alpha=.18)
save(fig,'million_operators')

checkpoints=[100000,250000,500000,750000,800000,900000,950000,990000,1000000]
write('million_checkpoints.csv',[{'evaluations':b,'hypervolume':at(b)['hypervolume'],'best_scalar':at(b)['best_scalar']} for b in checkpoints])
write('million_windows.csv',[{'window_evaluations':w,'start_evaluations':r['evaluations']-w,'absolute_hv_gain':hv[-1]-at(r['evaluations']-w)['hypervolume'],'relative_hv_gain_percent':100*(hv[-1]/at(r['evaluations']-w)['hypervolume']-1)} for w in [250000,100000,50000,25000,10000]])
summary={'budget':r['evaluations'],'elapsed_seconds':r['elapsed'],'initial_hv':r['initial_hypervolume'],'final_hv':r['hypervolume'],'best_scalar':r['best_scalar'],'iterations':len(r['iterations']),'archive_size':len(r['archive']),'last_scalar_trace_improvement':max(b['evaluations'] for a,b in zip(tr,tr[1:]) if a['best_scalar']-b['best_scalar']>1e-12),'last_hv_iteration_improvement':max(i['evaluations'] for i in r['iterations'] if i['hv_gain']>1e-12)}
(ROOT/'evidence/million_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
