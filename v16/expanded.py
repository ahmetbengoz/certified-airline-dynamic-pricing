"""Refit the count-to-policy mapping on the eight benchmarks and nine stress models."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from fees import HERE, MODELS, LIKELIHOODS, game_for, solve_signals
from validate import OUTSIDE, returns, full_likelihood

ALL=np.vstack([MODELS,OUTSIDE])
SIGNALS=[full_likelihood(ALL,[n,24-n]) for n in range(25)]

def evaluate(item):
    idx,row,ceilings=item
    g=game_for(row,MODELS,8,2)
    extra=game_for(row,OUTSIDE,8,2)
    oracle=np.r_[g.Z,extra.Z]
    v=np.vstack([g.lib[:,:,8,g.initial],returns(extra,g.policies)])
    losses=(oracle[:,None]-v)/row.anchor
    losses[:8]=g.Z[:,None]*g.base/row.anchor
    keep=solve_signals(losses[:8],LIKELIHOODS[12])
    risk=sum(w*(SIGNALS[12]*losses[:,actions]).sum(axis=1) for w,actions in zip(keep['weights'],keep['actions']))
    shift=risk.max()-risk
    rows=[]
    for n,f in enumerate(SIGNALS):
        fit=solve_signals(losses,f,cost=shift)
        inner=(risk.max()-fit['upper'])*row.anchor
        upper=min(ceilings[n],risk.min()*row.anchor)
        assert inner<=upper+1e-5
        rows.append(dict(grid=idx,archive=row.source,labels=n,feasible=inner,
            library_ceiling=inner+fit['restricted_gap']*row.anchor,ceiling=upper))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',default=4,type=int)
    a=p.parse_args()
    base=pd.read_csv(HERE/'main.csv.gz').pivot(index='grid',columns='labels',values='ceiling')
    cases=pd.read_csv(a.cases).sort_values(['source','key'])
    with ProcessPoolExecutor(a.workers) as pool:
        blocks=list(pool.map(evaluate,[(idx,row,base.loc[idx].to_numpy()) for idx,(_,row) in enumerate(cases.iterrows(),1)]))
    pd.DataFrame([x for b in blocks for x in b]).to_csv(a.out,index=False,float_format='%.10g')
