"""Enumerate affordable shopper/traffic designs and certify their pricing risks."""
from pathlib import Path
import argparse, itertools, json, time, hashlib
import pandas as pd
import numpy as np
from scipy.special import expit,logit
from audit_design import full_likelihood,solve_signals,compressed_game
from game_core import Game
from hybrid_core import Hybrid

from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

def evaluate_grid(record):
    case=SimpleNamespace(**record)
    logs=[];selected=[];outside=[]
    model_list=list(itertools.product([.2,.7],[.4,.8]))
    probs=np.array(model_list)
    budget=24
    grid=json.loads(case.grid);anchor=case.anchor;beta=150/anchor
    for cap,T in [(1,8),(2,8),(4,8),(2,16)]:
        g=Game(grid,anchor,beta,cap=(cap,cap),T=T,models=[(p,.4) for p,l in model_list],arrival=probs[:,1])
        h=Hybrid(g)
        # Duplicate policy columns are harmless. Keep any upper-bound plan executable.
        base=solve_signals(g.base,np.ones((4,1))); base_lo=max(h.bound(q,1) for q in base['priors'])
        for cost in [1,2]:
            rows=[]
            for ni in range(budget//cost+1):
                nt=budget-ni*cost
                F=full_likelihood(probs,[ni,nt]);s=solve_signals(g.base,F)
                lb=max(float(h.tail(T,g.initial,(F*q[:,None]).T).sum()) for q in s['priors'])
                lb=max(lb,F.min(axis=0).sum()*base_lo)
                assert lb<=s['upper']+1e-8
                rows.append(dict(source=case.source,context=case.key,cap=cap,T=T,shopper_cost=cost,shopper=ni,traffic=nt,
                    upper=s['upper'],lower=lb,class_error=1-F.max(axis=0).sum()/g.M,
                    restricted_gap=s['restricted_gap'],baseline_upper=base['upper'],baseline_lower=base_lo))
            logs+=rows
            pick=min(rows,key=lambda x:(x['upper'],x['shopper']))
            blind=min(rows,key=lambda x:(x['class_error'],x['shopper']))
            bal=rows[budget//(2*cost)]
            selected.append(dict(**pick,design_opt_lower=min(x['lower'] for x in rows),
                id_shopper=blind['shopper'],id_upper=blind['upper'],equal_spend_upper=bal['upper'],
                uniform_mean_upper=np.mean([r['upper'] for r in rows]),
                # Uniform lottery over feasible designs has worst risk <= this average.
                cert_vs_blind=max(0.,blind['lower']-pick['upper']),
                cert_vs_balanced=max(0.,bal['lower']-pick['upper'])))
            if cost==1 and cap==2 and T==8:
                alternate=list(itertools.product([.08,.45,.90],[.25,.60,1.]))
                gx=Game(grid,anchor,beta,cap=(cap,cap),T=T,models=[(p,.4) for p,l in alternate],
                        arrival=[l for p,l in alternate])
                def evaluate(policy):
                    old=np.zeros((gx.M,len(gx.states)))
                    for t in range(1,T+1):
                        v=np.zeros_like(old)
                        for i,(K,R,ns) in enumerate(gx.kern):
                            j=policy[t,i]
                            v[:,i]=R[:,j]+np.sum(K[:,j,:]*old[:,ns],axis=1)
                        old=v
                    return 1-old[:,gx.initial]/gx.Z
                GG=np.maximum(0,np.stack([evaluate(pol) for pol in g.policies],axis=1))
                for strategy,rr in [('pricing',pick),('identification',blind),('equal_spend',bal)]:
                    trials=[rr['shopper'],rr['traffic']]
                    sol=solve_signals(g.base,full_likelihood(probs,trials))
                    FF=full_likelihood(alternate,trials)
                    risk=sum(w*(FF*GG[:,j]).sum(axis=1) for w,j in zip(sol['weights'],sol['actions']))
                    outside.append(dict(source=case.source,context=case.key,method=strategy,fitted=rr['upper'],outside_worst=float(risk.max())))
    return logs,selected,outside

def run(cases,out,workers):
    grids=pd.read_csv(cases)
    assert grids.source.value_counts().to_dict()=={'ATM2026':142,'Expedia2022':142}
    assert not grids.duplicated(['source','key']).any()
    out.mkdir(parents=True,exist_ok=True)
    records=[[],[],[]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,parts in enumerate(pool.map(evaluate_grid,grids.to_dict('records')),1):
            for target,rows in zip(records,parts):target.extend(rows)
            if i%50==0:print('Completed',i,flush=True)
    for name,rows in zip(['frontier','selected','stress'],records):
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    assert len(records[0])==43168 and len(records[1])==2272 and len(records[2])==852

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['cases','out']:parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    run(args.cases,args.out,args.workers)
