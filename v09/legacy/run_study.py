"""Current study, exact expected regret and independently generated audit data.

Run after prepare_sources.py. Uses actual offered-price grids; demand parameters,
arrival rates and residual inventory are designed experimental factors.
"""
import argparse,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from game_core import Game,MODELS
from hybrid_core import Hybrid
from incidence_audit import likelihoods,experiment_game

ROOT=Path(__file__).resolve().parents[1]

def evaluate(g,policy):
    E=np.zeros((g.M,g.T+1,len(g.states)))
    for t in range(1,g.T+1):
        for i,(K,R,ns) in enumerate(g.kern):
            a=policy[t,i]
            E[:,t,i]=R[:,a]+np.sum(K[:,a]*E[:,t-1,ns],axis=1)
    return E

def augment(g,grid,anchor,beta,central_model=(.45,.4),central_arrival=.8):
    central=Game(grid,anchor,beta,cap=g.states[g.initial],T=g.T,
                 models=[central_model],arrival=central_arrival).policies[0]
    h=Hybrid(g)
    U=np.zeros((g.T+1,len(g.states)));rect=np.zeros_like(U,dtype=int)
    for t in range(1,g.T+1):
        for i,(K,R,ns) in enumerate(g.kern):
            Q=h.D[t,i]+K@U[t-1,ns]
            rect[t,i]=np.argmin(Q.max(axis=0))
            U[t,i]=Q[:,rect[t,i]].max()
    extras=[evaluate(g,central),evaluate(g,rect)]
    g.lib=np.concatenate([g.lib,np.stack(extras,axis=1)],axis=1)
    g.policies.extend([central,rect])
    g.base=np.maximum(0,1-g.lib[:,:,g.T,g.initial]/g.Z[:,None])
    return h

def keyhash(k,salt):return hashlib.sha256((salt+'|'+k).encode()).hexdigest()

def run(cases,out,adaptive_n=32,audit_n=32):
    out.mkdir(exist_ok=True,parents=True)
    base=[];adapt=[];audits=[];adaptive_records=[];audit_records=[]
    chosen=cases.copy()
    chosen['hash']=chosen.key.map(lambda s:keyhash(s,'adaptive-v6'))
    adaptive_keys=set(chosen[chosen.source=='ATM2026'].sort_values('hash').head(adaptive_n).key)
    chosen['hash']=chosen.key.map(lambda s:keyhash(s,'audit-v6'))
    audit_keys=set(chosen[chosen.source=='ATM2026'].sort_values('hash').head(audit_n).key)
    start=time.perf_counter()
    for j,row in cases.iterrows():
        grid=json.loads(row.grid);anchor=float(row.anchor)
        for eta in [.5,1.5,3.]:
            beta=100*eta/anchor
            g=Game(grid,anchor,beta)
            h=augment(g,grid,anchor,beta)
            ub,q,w=g.lp(g.base)
            qs=[np.ones(g.M)/g.M,q]
            l0=max(h.bound(v,0) for v in qs)
            l1=max(h.bound(v,1) for v in qs)
            record=dict(source=row.source,key=row.key,eta=eta,anchor=anchor,
                        grid_size=len(grid),central=float(g.base[:,-2].max()),
                        rectangular_residual=float(g.base[:,-1].max()),
                        average_kernel=float(g.base[:,g.M+1].max()),
                        best_deterministic=float(g.base.max(axis=0).min()),
                        mixture_upper=float(ub),partition_lower=l0,prefix1_lower=l1,
                        gap=float(ub-l1),active_policies=int((w>1e-9).sum()),
                        oracle_mean=float(g.Z.mean()))
            record['base_dual_prior']=json.dumps(q.tolist())
            record['base_weights']=json.dumps(w.tolist())
            assert -1e-8<=l0<=l1+1e-8<=ub+2e-8
            base.append(record)
            if eta==1.5 and row.key in adaptive_keys:
                sol=g.solve(2,False,iterations=48)
                relaxed=g.solve(2,True,iterations=48)
                lb=max(l1,relaxed['lower'],h.bound(q,2))
                au=min(ub,sol['upper'])
                assert lb<=au+1e-7
                adapt.append(dict(key=row.key,base_upper=ub,base_lower=l1,
                                  adaptive_upper=au,adaptive_lower=lb,
                                  gap=au-lb,columns=sol['columns']))
                adaptive_records.append(dict(key=row.key,feasible=sol,relaxed=relaxed))
            if eta==1.5 and row.key in audit_keys:
                for n in [0,16,64,128]:
                    for design in (['none'] if n==0 else ['equal','split']):
                        F=likelihoods(MODELS,n,'equal' if n==0 else design,grid,anchor,beta)
                        result=experiment_game(g,F,h,return_plan=True)
                        audit_records.append(dict(key=row.key,n=n,design=design,
                            weights=result.pop('plan_weights').tolist(),
                            policy_indices=result.pop('plan_actions').tolist(),
                            dual_priors=result.pop('dual_priors').tolist()))
                        # The common likelihood component preserves a fraction
                        # of ANY valid baseline global lower certificate.
                        result['global_lower']=max(result['global_lower'],
                                                   result['likelihood_overlap']*l1)
                        assert result['global_lower']<=result['upper']+1e-7
                        audits.append(dict(key=row.key,n=n,design=design,
                            baseline_upper=ub,baseline_lower=l1,
                            guaranteed_improvement=max(0,l1-result['upper']),
                            possible_improvement_upper=ub-result['global_lower'],**result))
        if (j+1)%10==0:
            print('cases',j+1,'elapsed',round(time.perf_counter()-start,1),flush=True)
            pd.DataFrame(base).to_csv(out/'base.csv',index=False)
            pd.DataFrame(adapt).to_csv(out/'adaptive.csv',index=False)
            pd.DataFrame(audits).to_csv(out/'audits.csv',index=False)
    for name,data in [('base',base),('adaptive',adapt),('audits',audits)]:
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    (out/'adaptive_policy_records.json').write_text(json.dumps(adaptive_records))
    (out/'audit_policy_records.json').write_text(json.dumps(audit_records))
    (out/'run_metadata.json').write_text(json.dumps(dict(models=MODELS,eta=[.5,1.5,3.],
        arrival=.8,capacity=[2,2],horizon=8,adaptive_n=adaptive_n,audit_n=audit_n,
        seconds=time.perf_counter()-start),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT/'results');p.add_argument('--adaptive-n',type=int,default=32)
    p.add_argument('--audit-n',type=int,default=32);a=p.parse_args()
    run(pd.read_csv(a.cases),a.out,a.adaptive_n,a.audit_n)
