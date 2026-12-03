"""Export the existing UOWSN synthetic instance/scenario model; no optimizer runs."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from uowsn import (Instance,State,LAM,AREA,TAU,EPS_TX,EPS_RX,C_REF,R_REF,
                   R_INT,HALF_DIV,FLOAT_FRAC,DRIFT,RATE_MAX)

INSTANCES={'small':(20,120),'medium':(30,130),'large':(40,140)}

def write_csv(path,columns,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(columns);writer.writerows(rows)

def export_instance(label='small',output=None,schedule_seed=6000):
    if label not in INSTANCES:raise ValueError('Choose small, medium or large')
    N,seed=INSTANCES[label];I=Instance(N,seed)
    out=Path(output) if output is not None else Path(__file__).resolve().parent/'outputs'/label
    out.mkdir(parents=True,exist_ok=True)
    arrays=dict(positions_m=I.pos,floating_drift_radius_m=I.drift,
                link_transmitter=I.u,link_receiver=I.v,node_energy_J=I.B,
                link_priority=I.w,link_activation_cap=I.n,link_demand_Mb=I.q,
                link_nominal_rate_Mbps=I.rbar,hard_conflicts=I.HC,
                train_availability=I.avail,train_rate_Mbps=I.rate,train_conflicts=I.C,
                test_availability=I.test[0],test_rate_Mbps=I.test[1],test_conflicts=I.test[2])
    # Demonstration schedules are examples, not optimized solutions.
    state=State(I);state.random_feasible(np.random.default_rng(schedule_seed))
    arrays['example_random_schedule']=state.x.copy()
    np.savez_compressed(out/'instance_scenarios.npz',**arrays)
    write_csv(out/'nodes.csv',['node','x_m','y_m','energy_budget_J','drift_radius_m'],
              [[i,*I.pos[i],I.B[i],I.drift[i]] for i in range(I.N)])
    write_csv(out/'links.csv',['link','transmitter','receiver','priority','activation_cap','demand_Mb','nominal_rate_Mbps'],
              [[e,I.u[e],I.v[e],I.w[e],I.n[e],I.q[e],I.rbar[e]] for e in range(I.E)])
    for split,(available,rate,conflicts) in [('train',(I.avail,I.rate,I.C)),('test',I.test)]:
        rows=[[s+1,int(available[s].sum()),I.E,float(rate[s].mean()),int(np.triu(conflicts[s],1).sum())]
              for s in range(len(available))]
        write_csv(out/(split+'_scenarios.csv'),
                  ['scenario_id','available_links','candidate_links','mean_rate_Mbps_including_outages','interfering_pairs'],rows)
    write_csv(out/'example_schedule.csv',['link']+[f'slot_{t}' for t in range(I.H)],
              [[e,*state.x[e].astype(int).tolist()] for e in range(I.E)])
    metrics={}
    for name,x in [('empty',np.zeros((I.E,I.H),bool)),('random_feasible',state.x)]:
        assert I.check_feasible(x)
        tf,T,loss=I.full_eval(x,(I.avail,I.rate,I.C));vf,VT,Vloss=I.full_eval(x,I.test)
        metrics[name]=dict(feasible=True,assignments=int(x.sum()),training_objectives=tf.tolist(),
                           test_objectives=vf.tolist(),training_F=float(LAM@tf),test_F=float(LAM@vf),
                           training_weighted_delivered_Mb=float(T),test_weighted_delivered_Mb=float(VT),
                           training_mean_weighted_failed_attempt_loss=float(loss),
                           test_mean_weighted_failed_attempt_loss=float(Vloss))
    assert np.allclose(metrics['empty']['training_objectives'],[1,0,0])
    assert np.allclose(state.objectives(),metrics['random_feasible']['training_objectives'],atol=1e-12,rtol=0)
    summary=dict(instance=label,nodes=I.N,links=I.E,slots=I.H,training_scenarios=I.S,
                 test_scenarios=I.S_test,topology_seed=seed,training_seed=seed+1,test_seed=seed+2,
                 example_schedule_seed=schedule_seed,theta=I.theta,cvar_alpha=I.alpha,
                 model_sha256=hashlib.sha256((Path(__file__).parent/'uowsn.py').read_bytes()).hexdigest(),
                 constants=dict(area_side_m=AREA,slot_duration_s=TAU,tx_energy_J=EPS_TX,rx_energy_J=EPS_RX,
                                nominal_attenuation_per_m=C_REF,reference_range_m=R_REF,
                                interference_range_m=R_INT,beam_half_angle_rad=HALF_DIV,
                                floating_fraction=FLOAT_FRAC,drift_radius_m=DRIFT,rate_ceiling_Mbps=RATE_MAX,
                                attenuation_log_sd=I.sigma_c,pointing_sd_rad=I.sigma_p),
                 scenario_semantics='Fixed scenarios during a search; each scenario is constant over slots.',
                 model_scope='Synthetic scenario generator and schedule evaluator, using inherited assumptions.',
                 optimization_performed=False,example_schedule_metrics=metrics)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7,7),layout='constrained')
    for e in range(I.E):
        a,b=I.pos[I.u[e]],I.pos[I.v[e]]
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#8c9dad',lw=.6,alpha=.5))
    ax.scatter(*I.pos.T,c=np.where(I.drift>0,'#e28b2e','#21568c'),s=55,zorder=3)
    for i,(x,y) in enumerate(I.pos):ax.annotate(str(i),(x,y),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlim=(0,AREA),ylim=(0,AREA),xlabel='x (m)',ylabel='y (m)',
           title=f'{label}: {I.N} nodes, {I.E} directed candidate links\nOrange: floating nodes; blue: fixed nodes',aspect='equal')
    fig.savefig(out/'network_topology.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].plot(np.arange(1,I.S+1),I.avail.sum(1),'.-')
    axes[0].set(xlabel='Training scenario ID',ylabel='Available candidate links',ylim=(0,I.E+1))
    axes[1].plot(np.arange(1,I.S+1),I.rate.mean(1),'.-')
    axes[1].set(xlabel='Training scenario ID',ylabel='Mean link rate including outages (Mbps)')
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('Fixed environmental scenarios; IDs are not time slots')
    fig.savefig(out/'training_scenarios.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    ax.imshow(state.x,origin='lower',aspect='auto',cmap='Blues',interpolation='nearest',vmin=0,vmax=1)
    ax.set(xlabel='Slot (zero based)',ylabel='Link (zero based)',title='One random feasible example schedule; not optimized')
    fig.savefig(out/'example_schedule.png',dpi=150);plt.close(fig)
    print(f'{label}: nodes={I.N}, links={I.E}, slots={I.H}, scenarios={I.S}/{I.S_test}; {out}')
    return I,summary,out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',choices=[*INSTANCES,'all'],default='small')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'outputs')
    parser.add_argument('--schedule-seed',type=int,default=6000)
    args=parser.parse_args()
    for label in INSTANCES if args.instance=='all' else [args.instance]:
        export_instance(label,args.output/label,args.schedule_seed)
