"""Export and replay chosen policies under fitted and omitted demand laws."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from refine_fees import HERE, MODELS, LIKELIHOODS, game_for, solve_signals, event_policy
from validate import OUTSIDE, full_likelihood

def values(g,policies,horizon):
    M,J,I=g.M,len(policies),len(g.states)
    previous=np.zeros((M,J,I))
    for t in range(1,horizon+1):
        nextv=np.zeros_like(previous)
        for i,(kernel,reward,states) in enumerate(g.kern):
            a=policies[:,t,i]
            v=reward[:,a].copy()
            for e,j in enumerate(states): v+=kernel[:,a,e]*previous[:,:,j]
            nextv[:,:,i]=v
        previous=nextv
    return previous

def replay(g,entries,likelihood,rules):
    cont=values(g,entries,g.T-1)
    K,R,states=g.kern[g.initial]
    revenue=np.zeros(g.M)
    for part in rules:
        rule=part['rule']
        if 'entry' in rule or 'entries' in rule:
            j=rule.get('entries',rule.get('entry'))
            j=np.broadcast_to(j,(likelihood.shape[1],))
            a=entries[j,g.T,g.initial]
            pick=np.broadcast_to(j[:,None],(len(j),3))
        else:
            a=np.array(rule['first']);pick=np.array(rule['after'])
        ret=R[:,a].copy()
        for e,s in enumerate(states):
            ret+=K[:,a,e]*cont[:,pick[:,e],s]
        revenue+=part['weight']*(likelihood*ret).sum(1)
    return revenue

def library_rules(sol):
    return [dict(weight=float(w),rule=dict(entries=a.tolist())) for w,a in zip(sol['weights'],sol['actions'])]

def one(task,export=False):
    idx,row,n,expected=task
    g=game_for(row,MODELS,8,2)
    a=row['anchor'];G=g.Z[:,None]*g.base/a
    keep=solve_signals(G,LIKELIHOODS[12]);inc=keep['row_risk']
    frozen=library_rules(keep)
    def fitted(n):
        low,plan=event_policy(g,a,inc,n,True)
        lib=solve_signals(G,LIKELIHOODS[n],cost=inc.max()-inc)
        lower=(inc.max()-lib['upper'])*a
        return library_rules(lib) if lower>low else plan
    buyer=fitted(n)
    retuned=fitted(12)
    policies=np.stack(g.policies)
    if export:
        prices=json.loads(row['grid'])
        return dict(grid=idx,labels=n,traffic=24-n,price_grid_usd=prices,stocks=g.states,
            price_vectors=[list(product(*[prices if q else [0.] for q in state])) for state in g.states],
            policy_entry_by_remaining_periods_and_state=policies.tolist(),frozen=frozen,retuned=retuned,changed=buyer)
    record=dict(grid=idx,labels=n)
    for name,laws,h in [('fit',MODELS,g),('stress',OUTSIDE,game_for(row,OUTSIDE,8,2))]:
        equal=full_likelihood(laws,[12,12]);signal=full_likelihood(laws,[n,24-n])
        base=replay(h,policies,equal,frozen)
        buy=replay(h,policies,signal,buyer)
        tune=replay(h,policies,equal,retuned)
        record[name+'_gain']=(buy-base).min()
        record[name+'_retune']=(tune-base).min()
    assert abs(record['fit_gain']-expected)<1e-5,(idx,record['fit_gain'],expected)
    return record

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True,type=Path)
    p.add_argument('--bounds',type=Path,default=HERE/'bounds.csv.gz')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--export-grid',type=int)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    bounds=pd.read_csv(a.bounds).query('labels!=12').sort_values(['grid','low','labels'],ascending=[True,False,True]).drop_duplicates('grid')
    cases=pd.read_csv(a.cases).sort_values(['source','key']).to_dict('records')
    tasks=[(r.grid,cases[r.grid-1],r.labels,r.low) for r in bounds.itertuples()]
    if a.export_grid is not None:
        if not 1<=a.export_grid<=284:raise ValueError('Grid must be in 1..284')
        a.out.write_text(json.dumps(one(tasks[a.export_grid-1],True))+'\n')
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            result=list(pool.map(one,tasks))
        pd.DataFrame(result).to_csv(a.out,index=False,float_format='%.12g')
