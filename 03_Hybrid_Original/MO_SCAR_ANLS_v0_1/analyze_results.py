from pathlib import Path
import csv,json,argparse
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--input',default='initial_results.json');ap.add_argument('--output-dir',default='outputs');args=ap.parse_args()
R=json.load(open(P/args.input));OUT=P/args.output_dir;OUT.mkdir(parents=True,exist_ok=True)
rows=[]
for key,r in R['runs'].items():
    instance,variant,replicate=key.split('|')
    f=np.asarray([e['f'] for e in r['archive']])
    rows.append(dict(instance=instance,variant=variant,replicate=int(replicate),
        evaluations=r['evaluations'],initial_hv=r['initial_hypervolume'],final_hv=r['hypervolume'],
        hv_improvement=r['hypervolume']-r['initial_hypervolume'],archive_size=len(f),
        best_scalar=r['best_scalar'],best_scalar_test=r['best_scalar_test'],
        exact_repairs=sum(c['components']>0 for c in r['exact_certificates']),
        iterations=len(r['iterations']),seconds=r['elapsed'],verified=r['all_final_schedules_verified']))
def write_csv(path,records):
    with open(path,'w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
write_csv(OUT/'run_summary.csv',rows)
summary=[]
for name in ['small','medium','large']:
    for variant in ['hybrid','fixed_weights','no_exact']:
        group=[r for r in rows if r['instance']==name and r['variant']==variant]
        if not group:continue
        record=dict(instance=name,variant=variant,runs=len(group))
        for metric in ['initial_hv','final_hv','hv_improvement','best_scalar','best_scalar_test','archive_size']:
            values=np.array([r[metric] for r in group])
            record[metric+'_mean']=float(values.mean());record[metric+'_sd']=float(values.std(ddof=1)) if len(group)>1 else 0.
        summary.append(record)
write_csv(OUT/'development_summary.csv',summary)
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,3.7))
for ax,name in zip(axes,['small','medium','large']):
    runs=[v for k,v in R['runs'].items() if k.startswith(name+'|hybrid|')]
    grid=np.array([v['evaluations'] for v in runs[0]['trace']])
    values=np.array([[v['hypervolume'] for v in run['trace']] for run in runs])
    sd=values.std(0,ddof=1) if len(values)>1 else np.zeros(values.shape[1])
    ax.plot(grid,values.mean(0),color='#365e96',label='Mean +/- 1 sample SD')
    ax.fill_between(grid,values.mean(0)-sd,values.mean(0)+sd,color='#365e96',alpha=.15)
    ax.set(title=name.capitalize(),xlabel='Search objective evaluations')
axes[0].set_ylabel('Training hypervolume (higher is better)');axes[0].legend(fontsize=8)
fig.suptitle(f'Development trials: {R["config"]["runs"]} seeds per instance',y=1.03);save(fig,'hypervolume_progress')
fig,axes=plt.subplots(1,3,figsize=(12,3.9),layout='constrained')
for ax,name in zip(axes,['small','medium','large']):
    r=R['runs'][name+'|hybrid|0'];f=np.array([e['f'] for e in r['archive']])
    scatter=ax.scatter(f[:,0],f[:,1],c=f[:,2],cmap='viridis',s=32,vmin=0,vmax=1)
    best=np.array(r['best_f']);ax.scatter(best[0],best[1],marker='*',c='red',s=110,label='Best observed 0.4/0.3/0.3 point')
    ax.set(title=name.capitalize()+' / seed 6000',xlabel='Normalized throughput shortfall',ylabel='Normalized energy')
axes[0].legend(fontsize=6.5);fig.colorbar(scatter,ax=list(axes),label='Normalized CVaR loss')
fig.savefig(OUT/'pareto_examples.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'pareto_examples.pdf',bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,3.6));r=R['runs']['small|hybrid|0'];history=r['operator_history']
for ax,kind in zip(axes,['destroy','repair']):
    names=list(history[0][kind]);x=[r['config']['initial_solutions']]+[h['evaluations'] for h in history]
    for name in names:
        y=[1/len(names)]+[h[kind][name]['probability'] for h in history]
        ax.step(x,y,where='post',label=name)
    ax.set(title=kind.capitalize()+' selection / small seed 6000',xlabel='Search objective evaluations',ylabel='Selection probability',ylim=(0,1));ax.legend(fontsize=7)
save(fig,'operator_adaptation')
fig,axes=plt.subplots(1,2,figsize=(10,3.6))
variants=['hybrid','fixed_weights','no_exact'];labels=['Full hybrid','Fixed selection','No exact repair']
for ax,metric,title in zip(axes,['final_hv','best_scalar'],['Final training hypervolume','Best observed scalar fitness']):
    data=[[r[metric] for r in rows if r['instance']=='small' and r['variant']==v] for v in variants]
    ax.boxplot(data,tick_labels=labels);ax.set_title(title);ax.tick_params(axis='x',labelsize=8)
fig.suptitle(f'Small-instance ablations: exploratory, {R["config"]["runs"]} seeds, equal objective-call budgets');save(fig,'exploratory_ablations')
# Compact human-readable results; no hypothesis tests with this development sample.
text=['MO-SCAR-ANLS v0.1 - INITIAL DEVELOPMENT RESULTS','',
      f'Each trial uses {R["config"]["budget"]:,} search objective calls. {R["config"]["runs"]} seeds per instance; no formal superiority claim.',
      'All final archive schedules and scalar monitors were independently verified on training/test scenarios.','']
for item in summary:
    text.append(f"{item['instance']} / {item['variant']}: HV {item['initial_hv_mean']:.6f} -> {item['final_hv_mean']:.6f} (final sample SD {item['final_hv_sd']:.6f}); best fixed-weight monitor mean {item['best_scalar_mean']:.6f}.")
warm=R['snapshot_demo']['result']
text+=['',f"Changed-snapshot demo: {warm['evaluations']} evaluations; {warm['changes']} assignment changes <= {warm['stability_limit']}; archive {len(warm['archive'])}.",
       'The snapshot changes channel/interference scenarios while preserving candidate-link identities.',
       'It is a synthetic per-snapshot API demonstration, not a live deployment or deadline test.',
       '', 'These runs were used for software development. Separate benchmark instances, more seeds, tuning and fair Pareto-method baselines are still required.']
(OUT/'INITIAL_RESULTS.txt').write_text('\n'.join(text)+'\n')
print('\n'.join(text))
