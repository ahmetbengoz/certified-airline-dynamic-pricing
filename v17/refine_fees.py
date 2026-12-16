"""Bound the price of changing the audit when the incumbent can learn from selling."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v16'))
from fees import MODELS, LIKELIHOODS, game_for, risk_lp, solve_signals

def pair_values(game,i,j,mesh):
    """Secant interpolation of convex Bayes revenue gives an optimistic continuation."""
    b=np.linspace(0,1,mesh)
    current=np.zeros((len(game.states),mesh))
    # Transition and interpolation maps do not depend on remaining time.
    maps=[]
    for K,R,ns in game.kern:
        mass=b[:,None,None]*K[i]+(1-b[:,None,None])*K[j]
        loc=np.divide(b[:,None,None]*K[i],mass,out=np.zeros_like(mass),where=mass>0)*(mesh-1)
        lo=np.minimum(loc.astype(int),mesh-2)
        frac=loc-lo
        offset=np.array(ns)[None,None,:]*mesh+lo
        maps.append((b[:,None]*R[i]+(1-b[:,None])*R[j],offset,mass*(1-frac),mass*frac))
    for _ in range(game.T):
        flat=current.ravel()
        current=np.stack([(r+(left*flat[idx]+right*flat[idx+1]).sum(2)).max(1)
                          for r,idx,left,right in maps])
    return current[game.initial]

def positive_response(game,F,prior,trace=False):
    # First action and the following sale event determine a continuation from the library.
    K,R,states=game.kern[game.initial]
    mass=F.T*prior
    values=np.broadcast_to(R.T,(len(mass),*R.T.shape)).copy()
    choices=[]
    for e,s in enumerate(states):
        prob=K[:,:,e].T
        cont=game.lib[:,:,game.T-1,s].T
        best=((mass[:,None,:]*prob)@cont.T).argmax(axis=2)
        if trace: choices.append(best)
        values+=prob*cont[best]
    a=(mass[:,None,:]*values).sum(2).argmax(1)
    value=(F.T*values[np.arange(len(F.T)),a]).sum(0)
    if trace:
        y=np.arange(len(a))
        return value,dict(first=a.tolist(),after=np.stack([m[y,a] for m in choices],axis=1).tolist())
    return value

def event_policy(game,anchor,inc,n,trace=False,signals=LIKELIHOODS):
    F=signals[n]
    shift=inc.max()-inc
    columns=game.base*game.Z[:,None]/anchor+shift[:,None]
    added=[]
    for _ in range(256):
        up,q,_=risk_lp(columns)
        col=(game.Z-positive_response(game,F,q))/anchor+shift
        if up-q@col<=1e-8:
            break
        added.append(q)
        columns=np.column_stack([columns,col])
    # Any restricted master mixture remains implementable at the iteration cap.
    up,_,w=risk_lp(columns)
    lower=(inc.max()-up)*anchor
    if not trace:return lower
    rules=[]
    length=game.base.shape[1]
    for k in np.flatnonzero(w>0):
        rule=dict(entry=int(k)) if k<length else positive_response(game,F,added[k-length],True)[1]
        rules.append(dict(weight=float(w[k]),rule=rule))
    return lower,rules

def audit_maps(mesh,signals=LIKELIHOODS):
    priors=np.linspace(0,1,33)[:,None]
    length=[f.shape[1] for f in signals]
    all_f=np.concatenate(signals,axis=1)
    starts=np.r_[0,np.cumsum(length)[:-1]]
    for i,j in combinations(range(len(all_f)),2):
        mass=priors*all_f[i]+(1-priors)*all_f[j]
        loc=np.divide(priors*all_f[i],mass,out=np.zeros_like(mass),where=mass>0)*(mesh-1)
        lo=np.minimum(loc.astype(int),mesh-2)
        frac=loc-lo
        left=mass*(1-frac)
        right=mass*frac
        # Aggregate audit outcomes on the 1-D belief mesh before pricing.
        mat=np.zeros((len(signals),len(priors),mesh))
        for n,start in enumerate(starts):
            sl=slice(start,start+length[n])
            for k in range(len(priors)):
                mat[n,k]=np.bincount(lo[k,sl],weights=left[k,sl],minlength=mesh)+np.bincount(lo[k,sl]+1,weights=right[k,sl],minlength=mesh)
        yield i,j,mat

def initialize(mesh):
    global MAPS
    MAPS=list(audit_maps(mesh))

def evaluate(task):
    idx,case,base,mesh=task
    game=game_for(case,MODELS,8,2)
    a=float(case['anchor'])
    inc=solve_signals(game.base*game.Z[:,None]/a,LIKELIHOODS[12])['row_risk']
    revenue=game.Z-inc*a
    q=np.linspace(0,1,33)
    outer=base.ceiling.to_numpy().copy()
    for i,j,mat in MAPS:
        v=pair_values(game,i,j,mesh)
        assert np.allclose(v[[0,-1]],game.Z[[j,i]],atol=1e-7)
        upper=(mat@v-q*revenue[i]-(1-q)*revenue[j]).min(axis=1)
        outer=np.minimum(outer,upper)
    inner=base.feasible.to_numpy().copy()
    # Compute both sides with the same one-event policy class on every allocation.
    for n in range(25):
        inner[n]=max(inner[n],event_policy(game,a,inc,n))
    assert np.all(inner<=outer+1e-5),(idx,(inner-outer).max())
    return [dict(grid=idx,archive=case['source'],labels=n,low=inner[n],high=outer[n]) for n in range(25)]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--mesh',type=int,default=65)
    a=p.parse_args()
    base=pd.read_csv(HERE.parent/'v16/main.csv.gz').sort_values(['grid','labels'])
    cases=pd.read_csv(a.cases).sort_values(['source','key'])
    tasks=[(i,r,base[base.grid==i],a.mesh) for i,r in enumerate(cases.to_dict('records'),1)]
    with ProcessPoolExecutor(a.workers,initializer=initialize,initargs=(a.mesh,)) as pool:
        blocks=list(pool.map(evaluate,tasks))
    pd.DataFrame([x for b in blocks for x in b]).to_csv(a.out,index=False,float_format='%.12g')
