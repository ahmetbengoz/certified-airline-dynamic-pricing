"""Controlled exposure calibration, misspecification, scale and Gumbel replay."""
import argparse,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp
from scipy.stats import binomtest
from game_core import Game,MODELS
from hybrid_core import Hybrid
from run_study import augment,evaluate,keyhash
from incidence_audit import likelihoods,experiment_game,confidence_models

ROOT=Path(__file__).resolve().parents[1]

def simulate(g,grid,anchor,beta,true_model,policies,weights,episodes,rng):
    """Independent utility-maximization simulator; never samples from g.kern."""
    c,r=MODELS[true_model];cap=g.states[g.initial]
    stock=np.tile(cap,(episodes,1));revenues=np.zeros(episodes)
    component=rng.choice(len(policies),episodes,p=weights)
    bad=0
    index={s:i for i,s in enumerate(g.states)}
    for t in range(g.T,0,-1):
        before=stock.copy()
        # Group only for speed. Prices are read from the policy's action index.
        for state,i in index.items():
            ix=np.flatnonzero((before==state).all(axis=1))
            if not len(ix) or not any(state):continue
            active=np.array(state)>0
            actions=np.array(list(itertools.product(*[grid if q else [0.] for q in state])))
            price=actions[policies[component[ix],t,i]]
            u=np.full((len(ix),3),-np.inf);u[:,0]=0
            inside=np.log(c/(2*(1-c)))-beta*(price[:,active]-anchor)/100
            inside-=r*beta*np.abs(price[:,active]-price[:,active].mean(axis=1,keepdims=True))/100
            u[:,1:][:,active]=inside
            choice=np.argmax(u+rng.gumbel(size=u.shape),axis=1)
            arrival=rng.random(len(ix))<.8
            for product in [1,2]:
                sold=ix[(choice==product)&arrival]
                if len(sold):
                    revenues[sold]+=price[(choice==product)&arrival,product-1]
                    stock[sold,product-1]-=1
    bad=int(np.any(stock<0,axis=1).sum())
    return dict(mean=float(revenues.mean()),se=float(revenues.std(ddof=1)/np.sqrt(episodes)),
                invalid_inventory_paths=bad,episodes=episodes)

def run(cases,out):
    a=cases[cases.source=='ATM2026'].copy()
    a['hash']=a.key.map(lambda s:keyhash(s,'extended-v6'))
    a=a.sort_values('hash').head(16)
    calibration=[];stress=[];scale=[];simulation=[]
    rng=np.random.default_rng(20261203)
    for j,row in enumerate(a.itertuples()):
        grid=json.loads(row.grid);anchor=row.anchor;beta=150/anchor
        g=Game(grid,anchor,beta);h=augment(g,grid,anchor,beta)
        ub,q,w=g.lp(g.base)
        expanded=list(itertools.product([.05,.2,.45,.7,.95],[0.,.4,.8,1.2]))
        gx=Game(grid,anchor,beta,models=expanded)
        Eg=np.stack([evaluate(gx,pol)[:,gx.T,gx.initial] for pol in g.policies],axis=1)
        Gx=np.maximum(0,1-Eg/gx.Z[:,None])
        stress.append(dict(key=row.key,fitted_upper=ub,
            expanded_mixture_regret=float((Gx@w).max()),
            expanded_central_regret=float(Gx[:,-2].max())))
        for cap,T in [((2,2),8),((5,5),20),((10,10),40)]:
            start=time.perf_counter();gs=Game(grid,anchor,beta,cap=cap,T=T)
            hs=augment(gs,grid,anchor,beta)
            su,sq,sw=gs.lp(gs.base)
            sl=max(hs.bound(sq,0),hs.bound(np.ones(6)/6,0))
            scale.append(dict(key=row.key,capacity=cap[0],T=T,states=len(gs.states),
                upper=su,lower=sl,central=float(gs.base[:,-2].max()),
                seconds=time.perf_counter()-start))
        # Conditional on listed model truth, exact binomial-test screening.
        p=np.array([min(grid),max(grid)],float)
        z=logsumexp(-beta*(p-anchor)/100)-np.log(2)
        spread=beta*(p.max()-p.min())/200
        probs=np.array([[c,expit(np.log(c/(1-c))+z-r*spread)] for c,r in MODELS])
        cache={}
        for n in [16,64,128]:
            trials=[n//2,n-n//2]
            for rep in range(30):
                truth=(j*30+rep)%6
                counts=rng.binomial(trials,probs[truth])
                try: keep=tuple(confidence_models(probs,counts,trials))
                except ValueError:
                    calibration.append(dict(key=row.key,n=n,rep=rep,truth=truth,
                        retained=0,covered=False,empty=True,upper=np.nan,true_regret=np.nan))
                    continue
                if keep not in cache:
                    gc=Game(grid,anchor,beta,models=[MODELS[k] for k in keep])
                    augment(gc,grid,anchor,beta)
                    cu,cq,cw=gc.lp(gc.base)
                    E=np.stack([evaluate(g,p)[:,g.T,g.initial] for p in gc.policies],axis=1)
                    truth_regret=np.maximum(0,1-(E@cw)/g.Z)
                    cache[keep]=(cu,truth_regret)
                cu,tr=cache[keep]
                if truth in keep:assert tr[truth]<=cu+1e-8
                calibration.append(dict(key=row.key,n=n,rep=rep,truth=truth,
                    retained=len(keep),covered=truth in keep,empty=False,
                    upper=cu,true_regret=float(tr[truth])))
        # Independently reproduce policy revenues and inventory updates.
        if j<3:
            pols=np.stack(g.policies)
            for truth in range(6):
                zsim=simulate(g,grid,anchor,beta,truth,pols,w,30000,rng)
                exact=float(g.lib[truth,:,g.T,g.initial]@w)
                zscore=abs(zsim['mean']-exact)/max(zsim['se'],1e-10)
                assert zsim['invalid_inventory_paths']==0
                assert zscore<5
                simulation.append(dict(key=row.key,truth=truth,exact=exact,zscore=zscore,**zsim))
        print('extended',j+1,flush=True)
    for name,data in [('calibration',calibration),('misspecification',stress),
                      ('scale',scale),('simulation',simulation)]:
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT/'results');a=p.parse_args()
    run(pd.read_csv(a.cases),a.out)
