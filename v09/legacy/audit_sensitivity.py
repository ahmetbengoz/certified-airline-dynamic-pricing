"""Designed-model separation and unknown-arrival experiments.

No actual shoppers, arrivals or seat histories are estimated here. All designs
are fixed before optimization and use the same 16 hash-selected quote contexts.
"""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp
from scipy.stats import binom
from game_core import Game,MODELS
from run_study import augment,keyhash
from incidence_audit import experiment_game

FAMILIES={
 'wide':list(itertools.product([.2,.7],[0.,.4,.8])),
 'close_c':list(itertools.product([.425,.475],[0.,.4,.8])),
 'close_both':list(itertools.product([.425,.475],[.35,.4,.45])),
}

def bernoulli_experiment(probabilities,trials):
    probs=np.asarray(probabilities,float);trials=np.asarray(trials,int)
    assert probs.ndim==2 and probs.shape[1]==len(trials)
    assert np.all((probs>0)&(probs<1)) and np.all(trials>=0)
    rows=[]
    for row in probs:
        f=np.ones(1)
        for p,n in zip(row,trials):f=np.multiply.outer(f,binom.pmf(np.arange(n+1),n,p)).ravel()
        rows.append(f)
    F=np.array(rows)
    assert np.allclose(F.sum(axis=1),1,atol=1e-12)
    return F

def diagnostics(probabilities,trials):
    """Class error under ML and the product-affinity union bound.

    Classes have exactly identical probability signatures in observed menus.
    Error is worst across distinct classes, with deterministic argmax ties.
    """
    probs=np.asarray(probabilities,float);trials=np.asarray(trials,int)
    signature=probs[:,trials>0]
    unique,inverse=np.unique(signature,axis=0,return_inverse=True)
    Fc=bernoulli_experiment(unique,trials[trials>0])
    chosen=np.argmax(Fc,axis=0)
    error=max(float(1-Fc[i,chosen==i].sum()) for i in range(len(unique)))
    bayes_error=max(0.,float(1-Fc.max(axis=0).sum()/len(unique)))
    assert bayes_error<=error+1e-10
    affinity=np.ones((len(unique),len(unique)))
    for k,n in enumerate(trials[trials>0]):
        p=unique[:,k]
        one=np.sqrt(p[:,None]*p)+np.sqrt((1-p[:,None])*(1-p))
        affinity*=one**n
    np.fill_diagonal(affinity,0.)
    bound=min(1.,float(affinity.sum(axis=1).max()))
    assert error<=bound+1e-10
    class_signal=np.eye(len(unique))[inverse]
    return dict(classes=len(unique),ml_worst_error=max(0.,error),bayes_uniform_error=bayes_error,
                affinity_error_bound=bound),class_signal

def incidence_probs(models,grid,anchor,beta):
    p=np.asarray([min(grid),max(grid)],float)
    z=logsumexp(-beta*(p-anchor)/100)-np.log(2)
    spread=beta*(p.max()-p.min())/200
    return np.array([[c,expit(np.log(c/(1-c))+z-r*spread)] for c,r in models])

def solve(g,h,F,baseline_lower):
    z=experiment_game(g,F,h,return_plan=True)
    record=dict(weights=z.pop('plan_weights').tolist(),
                policy_indices=z.pop('plan_actions').tolist(),
                dual_priors=z.pop('dual_priors').tolist())
    z['global_lower']=max(z['global_lower'],z['likelihood_overlap']*baseline_lower)
    assert z['global_lower']<=z['upper']+1e-8
    return z,record

def baseline(g,h):
    u,q,w=g.lp(g.base)
    lo=max(h.bound(q,1),h.bound(np.ones(g.M)/g.M,1))
    assert lo<=u+1e-8
    return u,lo

def run(cases,out):
    out.mkdir(parents=True,exist_ok=True)
    a=cases[cases.source=='ATM2026'].copy()
    a['hash']=a.key.map(lambda s:keyhash(s,'sensitivity-v7'))
    a=a.sort_values('hash').head(16)
    separation=[];known=[];unknown=[];records=[]
    for j,row in enumerate(a.itertuples()):
        grid=json.loads(row.grid);anchor=row.anchor;beta=150/anchor
        for family,models in FAMILIES.items():
            g=Game(grid,anchor,beta,models=models)
            h=augment(g,grid,anchor,beta)
            ub,lb=baseline(g,h);probs=incidence_probs(models,grid,anchor,beta)
            for n in [16,64,128]:
                for design in ['equal','split']:
                    trials=[n,0] if design=='equal' else [n//2,n-n//2]
                    F=bernoulli_experiment(probs,trials)
                    d,C=diagnostics(probs,trials)
                    z,rec=solve(g,h,F,lb)
                    zinf,_=solve(g,h,C,lb)
                    separation.append(dict(key=row.key,family=family,n=n,design=design,
                        baseline_upper=ub,baseline_lower=lb,
                        class_upper=zinf['upper'],class_lower=zinf['global_lower'],
                        benefit_lower=max(0,lb-z['upper']),**d,**z))
                    records.append(dict(kind='separation',key=row.key,family=family,
                                        n=n,design=design,**rec))
        # Same six incidence/dispersion models, with arrival known at each level.
        for arrival in [.4,.6,.8,1.]:
            g=Game(grid,anchor,beta,arrival=arrival)
            h=augment(g,grid,anchor,beta,central_arrival=arrival)
            ub,lb=baseline(g,h)
            F=bernoulli_experiment(incidence_probs(MODELS,grid,anchor,beta),[64,64])
            z,rec=solve(g,h,F,lb)
            known.append(dict(key=row.key,arrival=arrival,baseline_upper=ub,
                              baseline_lower=lb,**z))
            records.append(dict(kind='known_arrival',key=row.key,arrival=arrival,**rec))
        # A separate six-model family: c x arrival, dispersion fixed at 0.4.
        params=list(itertools.product([.2,.7],[.4,.6,.8]))
        models=[(c,.4) for c,arrival in params]
        arrivals=np.array([arrival for c,arrival in params])
        g=Game(grid,anchor,beta,models=models,arrival=arrivals)
        h=augment(g,grid,anchor,beta,central_arrival=.6)
        ub,lb=baseline(g,h)
        probs=np.array([[c,arrival] for c,arrival in params])
        for design,trials in [('incidence',[128,0]),('traffic',[0,128]),('joint',[64,64])]:
            F=bernoulli_experiment(probs,trials);d,C=diagnostics(probs,trials)
            z,rec=solve(g,h,F,lb)
            zinf,_=solve(g,h,C,lb)
            unknown.append(dict(key=row.key,design=design,n=128,
                baseline_upper=ub,baseline_lower=lb,class_upper=zinf['upper'],
                class_lower=zinf['global_lower'],benefit_lower=max(0,lb-z['upper']),**d,**z))
            records.append(dict(kind='unknown_arrival',key=row.key,design=design,**rec))
        print('sensitivity context',j+1,'of',len(a),flush=True)
    for name,data in [('separation',separation),('known_arrival',known),('unknown_arrival',unknown)]:
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    (out/'sensitivity_policy_records.json').write_text(json.dumps(records))
    (out/'sensitivity_design.json').write_text(json.dumps(dict(context_keys=a.key.tolist(),
        selection_salt='sensitivity-v7',families=FAMILIES,known_arrivals=[.4,.6,.8,1.],
        unknown_arrival_parameters=params,unknown_dispersion=.4,
        audit_units=dict(incidence='known shopper at equal anchor fares',
                        traffic='externally observed arrival indicator per selling opportunity'),
        audit_is_external=True,capacity=[2,2],horizon=8,eta=1.5),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    run(pd.read_csv(a.cases),a.out)
