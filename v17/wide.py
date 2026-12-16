"""Refine every case that could still cover ten cents in the 17-model family."""
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
from refine_fees import HERE, MODELS, LIKELIHOODS, solve_signals, game_for, event_policy, audit_maps, pair_values
from validate import OUTSIDE, full_likelihood
from test_transfer import values

LAWS=np.vstack([MODELS,OUTSIDE])
SIG=[full_likelihood(LAWS,[n,24-n]) for n in range(25)]
FEE=.1
TOL=1e-5

def init():
    global MAPPING
    MAPPING=list(audit_maps(65,SIG))

def joint_game(row):
    g=game_for(row,MODELS,8,2)
    other=game_for(row,OUTSIDE,8,2)
    entry=np.stack(g.policies)
    a=row['anchor']
    extra=np.stack([values(other,entry,t) for t in range(9)],axis=2)
    lib=np.concatenate([g.lib,extra])
    Z=np.r_[g.Z,other.Z]
    loss=(Z[:,None]-lib[:,:,8,g.initial])/a
    loss[:8]=g.base*g.Z[:,None]/a
    keep=solve_signals(loss[:8],LIKELIHOODS[12])
    inc=sum(w*(SIG[12]*loss[:,actions]).sum(axis=1) for w,actions in zip(keep['weights'],keep['actions']))
    kernel=[(np.concatenate([k,kk]),np.concatenate([r,rr]),s) for (k,r,s),(kk,rr,_) in zip(g.kern,other.kern)]
    h=SimpleNamespace(T=8,states=g.states,initial=g.initial,base=loss*a/Z[:,None],lib=lib,Z=Z,kern=kernel)
    return g,h,loss,inc,keep

def refine(task):
    idx,row,base,small=task
    g,h,loss,inc,keep=joint_game(row)
    a=row['anchor']
    rev=h.Z-a*inc
    hi=np.minimum(base.ceiling.to_numpy(),small.high.to_numpy())
    lo=base.feasible.to_numpy().copy()
    q=np.linspace(0,1,33)
    for i,j,mat in MAPPING:
        if j<8:continue
        hi=np.minimum(hi,(mat@pair_values(h,i,j,65)-q*rev[i]-(1-q)*rev[j]).min(1))
    for n in range(25):
        lo[n]=max(lo[n],event_policy(h,a,inc,n,signals=SIG))
    assert np.all(lo<=hi+TOL)
    return [dict(grid=idx,archive=row['source'],labels=n,low=lo[n],high=hi[n],refined=1) for n in range(25)]

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    base=pd.read_csv(HERE.parent/'v16/expanded.csv.gz').sort_values(['grid','labels'])
    small=pd.read_csv(HERE/'bounds.csv.gz').sort_values(['grid','labels'])
    base['ceiling']=np.minimum(base.ceiling,small.high.to_numpy())
    cases=pd.read_csv(a.cases).sort_values(['source','key']).to_dict('records')
    tasks=[];other=[]
    for idx,part in base.groupby('grid'):
        if part[part.labels!=12].ceiling.max()<FEE-TOL:
            other.extend(part.rename(columns={'feasible':'low','ceiling':'high'}).assign(refined=0)[['grid','archive','labels','low','high','refined']].to_dict('records'))
        else:
            tasks.append((idx,cases[idx-1],part,small[small.grid==idx]))
    with ProcessPoolExecutor(a.workers,initializer=init) as pool:
        for batch in pool.map(refine,tasks):other.extend(batch)
    pd.DataFrame(other).sort_values(['grid','labels']).to_csv(a.out,index=False,float_format='%.12g')
