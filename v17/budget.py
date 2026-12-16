"""Perturb the record budget on the same twelve fare pairs (matched 12/24/48)."""
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from refine_fees import HERE, MODELS, game_for, solve_signals, event_policy, audit_maps, pair_values
from validate import full_likelihood

def init(budget):
    global SIGNALS,MAPPING
    SIGNALS=[full_likelihood(MODELS,[n,budget-n]) for n in range(budget+1)]
    MAPPING=list(audit_maps(65,SIGNALS))

def one(task):
    idx,row,B=task
    g=game_for(row,MODELS,8,2);a=row['anchor'];G=g.Z[:,None]*g.base/a
    inc=solve_signals(G,SIGNALS[B//2])['row_risk'];base=g.Z-inc*a
    q=np.linspace(0,1,33);hi=np.full(B+1,inc.min()*a)
    for i,j,mat in MAPPING:
        hi=np.minimum(hi,(mat@pair_values(g,i,j,65)-q*base[i]-(1-q)*base[j]).min(1))
    low=np.array([max(event_policy(g,a,inc,n,signals=SIGNALS),(inc.max()-solve_signals(G,f,cost=inc.max()-inc)['upper'])*a) for n,f in enumerate(SIGNALS)])
    assert np.all(low<=hi+1e-5)
    changed=np.arange(B+1)!=B//2
    return dict(grid=idx,budget=B,frozen_low=low[changed].max(),frozen_high=hi[changed].max(),retain_low=low[B//2],retain_high=hi[B//2],
        fee_lower=low[changed].max()-max(0,hi[B//2]),fee_upper=hi[changed].max()-max(0,low[B//2]))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--cases',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    cases=pd.read_csv(a.cases).sort_values(['source','key']).to_dict('records')
    ranks=[offset+i for offset in (0,142) for i in np.linspace(0,141,6).round().astype(int)]
    results=[]
    for b in (12,24,48):
        with ProcessPoolExecutor(a.workers,initializer=init,initargs=(b,)) as pool:
            results.extend(pool.map(one,[(i+1,cases[i],b) for i in ranks]))
    pd.DataFrame(results).to_csv(a.out,index=False,float_format='%.12g')
