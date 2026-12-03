"""Analyze only explicit, fingerprinted suite manifests; never glob stale runs."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from experiment_suite import load_suite
from diagnostics import MAIN_METHODS

def row(r):
    profile=r['profile'];h=r['operator_history']
    return dict(method=r['method'],nodes=r['spec']['N'],instance_seed=r['spec']['instance_seed'],
                seed=r['spec']['seed'],budget=r['evaluations'],warm=bool(r['spec']['warm_hash']),
                training_F=r['best_scalar'],test_F=r['best_test_scalar'],
                training_HV=r['hypervolume'],test_HV=r['test_hypervolume'],
                delivered_train=1-r['best_f'][0],delivered_test=1-r['best_f_test'][0],
                energy=r['best_f'][1],cvar_train=r['best_f'][2],cvar_test=r['best_f_test'][2],
                search_seconds=r['elapsed_seconds'],postsearch_seconds=r['postsearch_seconds'],
                model_seconds=profile['model_seconds'],archive_seconds=profile['archive_seconds'],
                feasibility_seconds=profile['feasibility_seconds'],
                feasible=r['all_final_schedules_verified'],
                resumed_from_checkpoint=r.get('resumed_from_checkpoint',False),
                destroy_floor_fraction=(float(np.mean([x['destroy']['all_at_floor'] for x in h])) if h else np.nan),
                repair_floor_fraction=(float(np.mean([x['repair']['all_at_floor'] for x in h])) if h else np.nan))

def descriptive(df):
    metrics=['training_F','test_F','training_HV','test_HV','search_seconds','delivered_train',
             'delivered_test','energy','cvar_train','cvar_test','destroy_floor_fraction','repair_floor_fraction']
    rows=[]
    for key,g in df.groupby(['nodes','instance_seed','budget','warm','method'],sort=False):
        for metric in metrics:
            v=g[metric].dropna().to_numpy()
            if not len(v):continue
            rows.append(dict(zip(['nodes','instance_seed','budget','warm','method'],key))|
                        dict(metric=metric,n=len(v),mean=float(v.mean()),sample_sd=float(v.std(ddof=1)) if len(v)>1 else np.nan,
                             median=float(np.median(v)),iqr=float(np.quantile(v,.75)-np.quantile(v,.25)),
                             minimum=float(v.min()),maximum=float(v.max())))
    return pd.DataFrame(rows)

def paired_tests(df):
    # Prespecified comparisons: MO_original against SA/ILS/GA; two endpoints.
    rows=[]
    for (N,inst,budget,warm),g in df.groupby(['nodes','instance_seed','budget','warm']):
        mo=g[g.method=='MO_original'].set_index('seed')
        for alg in ['SA','ILS','GA']:
            other=g[g.method==alg].set_index('seed');seeds=mo.index.intersection(other.index)
            for metric in ['training_F','test_HV']:
                if not len(seeds):continue
                d=np.round((mo.loc[seeds,metric]-other.loc[seeds,metric]).to_numpy(),12)
                enough=len(seeds)>=10
                p=(1. if np.all(d==0) else float(wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='auto').pvalue)) if enough else np.nan
                rows.append(dict(nodes=N,instance_seed=inst,budget=budget,warm=warm,baseline=alg,metric=metric,
                                 paired_runs=len(seeds),median_MO_minus_baseline=float(np.median(d)),p_raw=p,
                                 status='Exploratory two-sided Wilcoxon; >=10 matched blocks' if enough else 'Descriptive only: fewer than 10 paired runs'))
    table=pd.DataFrame(rows)
    if table.empty:return table
    table['p_holm']=np.nan
    # One family over every eligible prespecified test in this analysis invocation.
    ids=table.index[table.p_raw.notna()].tolist();ids.sort(key=lambda i:table.loc[i,'p_raw'])
    prev=0.;m=len(ids)
    for rank,i in enumerate(ids):
        prev=max(prev,min(1.,(m-rank)*table.loc[i,'p_raw']));table.loc[i,'p_holm']=prev
    return table

def step_values(trace,key,grid):
    x=np.array([a['evaluations'] for a in trace]);v=np.array([a[key] for a in trace])
    ix=np.searchsorted(x,grid,side='right')-1
    return np.where(ix>=0,v[np.maximum(ix,0)],np.nan)

def analyze(results,out,primary_only=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if primary_only:results=[r for r in results if r['method'] in MAIN_METHODS]
    df=pd.DataFrame([row(r) for r in results]);summary=descriptive(df)
    df.to_csv(out/'per_run.csv',index=False);summary.to_csv(out/'descriptive_statistics.csv',index=False)
    tests=paired_tests(df);tests.to_csv(out/'paired_tests.csv',index=False)
    for (N,inst,budget,warm),g in df.groupby(['nodes','instance_seed','budget','warm']):
        selected=[r for r in results if r['spec']['N']==N and r['spec']['instance_seed']==inst
                  and r['evaluations']==budget and bool(r['spec']['warm_hash'])==warm]
        methods=list(dict.fromkeys(r['method'] for r in selected));grid=np.arange(min(100,budget),budget+1,min(100,budget))
        if grid[-1]!=budget:grid=np.r_[grid,budget]
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for alg in methods:
            rs=[r for r in selected if r['method']==alg]
            for ax,key in zip(axes,['best_scalar','hypervolume']):
                Y=np.array([step_values(r['trace'],key,grid) for r in rs]);mean=np.nanmean(Y,axis=0)
                sd=np.nanstd(Y,axis=0,ddof=1) if len(Y)>1 else np.zeros(len(grid))
                line=ax.plot(grid,mean,label=f'{alg} (n={len(rs)})')[0]
                ax.fill_between(grid,mean-sd,mean+sd,color=line.get_color(),alpha=.12)
        axes[0].set(ylabel='Best historical scalar F (lower is better)');axes[1].set(ylabel='Reporting archive HV (higher is better)')
        for ax in axes:ax.set_xlabel('Counted full-schedule evaluations');ax.grid(alpha=.2);ax.legend(fontsize=7)
        title=f'N{N}_I{inst}_B{budget}_{"warm" if warm else "cold"}'
        fig.suptitle('Matched objective-call accounting; shaded bands are sample SD')
        fig.savefig(out/(title+'_convergence.png'),dpi=170);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for ax,key,title_metric in zip(axes,['test_F','test_HV'],['Fixed training-selected schedule: test F','Retained schedule set: test HV']):
            vals=[g[g.method==a][key].values for a in methods]
            ax.boxplot(vals,tick_labels=methods,showmeans=True);ax.set_title(title_metric);ax.tick_params(axis='x',rotation=55,labelsize=8);ax.grid(axis='y',alpha=.2)
        fig.savefig(out/(title+'_holdout.png'),dpi=170);plt.close(fig)
    message='''This is an exploratory development comparison with a common objective-call counter.
Initialization, cores, kicked starts and all candidate objective computations count.
The same passive reporting archive observes SA/ILS/GA; the hybrid also uses its archive to search.
The holdout never guides search or warm-source selection. Its pilot results may inform development;
use fresh topologies and independent scenario seeds after freezing a final configuration.
F is minimized; HV is maximized. Neither metric alone establishes all practical benefits.
Warm phases have extra offline source-generation cost and are diagnostic, not equal-total-cost wins.
Proposed floor/reward levels are experimental probes, not validated fixes.
Three-seed bands are descriptive SD, not confidence intervals or proof of superiority.
Wilcoxon/one-family Holm outputs are only enabled with at least 10 matched runs per comparison;
the threshold is a reporting guard, not a statistical power guarantee.
Wilcoxon concerns a paired-difference distribution symmetric about zero; examine that assumption
and ties before interpreting a final study. Twelve-decimal difference rounding stabilizes ranks.
Runtime includes common observation/checkpoint overhead; profile columns separate major work.
'''
    (out/'INTERPRETATION.txt').write_text(message)
    return df,summary,tests

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('--output',default='analysis')
    p.add_argument('--primary-only',action='store_true');a=p.parse_args()
    results,_=load_suite(a.manifest);df,s,t=analyze(results,a.output,a.primary_only)
    print(s[s.metric.isin(['training_F','test_HV','search_seconds'])].to_string(index=False))
