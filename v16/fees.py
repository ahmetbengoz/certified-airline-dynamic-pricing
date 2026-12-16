"""Model-by-model break-even fees in fare dollars for a frozen equal-split policy."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import argparse
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v15'))
from outer import MODELS, LIKELIHOODS, game_for, Hybrid, one_step, solve_signals
from audit_design import risk_lp


def two_period_response(g,likelihood,prior,anchor):
    """Unrestricted Bayes best response after each pair of audit counts (two sales periods)."""
    weights=likelihood.T*prior
    kernel,reward,succ=g.kern[g.initial]
    returns=np.broadcast_to(reward.T,(len(weights),*reward.T.shape)).copy()
    for event,state in enumerate(succ):
        k=kernel[:,:,event].T
        if not k.any():
            continue
        prices=g.kern[state][1]
        posterior=weights[:,None,:]*k
        selected=(posterior@prices).argmax(axis=2)
        returns+=k*prices.T[selected]
    choice=np.einsum('ym,yam->ya',weights,returns).argmax(axis=1)
    revenue=(likelihood.T*returns[np.arange(len(weights)),choice]).sum(axis=0)
    return (g.Z-revenue)/anchor


def exact_interval(g,f,inc,anchor):
    cost=inc.max()-inc
    columns=g.base*g.Z[:,None]/anchor+cost[:,None]
    low=0.
    for _ in range(256):
        up,q,_=risk_lp(columns)
        response=two_period_response(g,f,q,anchor)+cost
        low=max(low,float(q@response))
        if up-low<2e-8:
            return (inc.max()-up)*anchor,(inc.max()-low)*anchor
        columns=np.column_stack([columns,response])
    raise ArithmeticError('Unrestricted check did not converge')


def run_case(task):
    idx,case,seats,horizon=task
    anchor=float(case['anchor'])
    g=game_for(case,MODELS,horizon,seats)
    losses=g.Z[:,None]*g.base/anchor
    incumbent=solve_signals(losses,LIKELIHOODS[12])['row_risk']
    shift=incumbent.max()-incumbent
    groups=[Hybrid(game_for(case,MODELS[i:i+4],horizon,seats)) for i in (0,4)]
    atoms=np.eye(4)
    priors=np.stack([np.ones(4)/4,*[(atoms[i]+atoms[j])/2 for i,j in combinations(range(4),2)]])
    result=[]
    for n,f in enumerate(LIKELIHOODS):
        sol=solve_signals(losses,f,cost=shift)
        inner=incumbent.max()-sol['upper']
        outer=incumbent.min()
        for start,h in zip((0,4),groups):
            sl=slice(start,start+4)
            dual=sol['priors'][-1][sl]
            pp=np.vstack([priors,dual/dual.sum()]) if dual.sum()>1e-10 else priors
            post=pp[:,None,:]*f[sl].T[None,:,:]*(g.Z[sl]/anchor)
            bayes=one_step(h,post.reshape(-1,4)).reshape(len(pp),-1).sum(axis=1)
            outer=min(outer,float((pp@incumbent[sl]-bayes).min()))
        assert inner<=outer+1e-7
        check=(np.nan,np.nan)
        if horizon==2:
            check=exact_interval(g,f,incumbent,anchor)
            assert inner*anchor <= check[1]+1e-5 and check[0] <= outer*anchor+1e-5
        result.append(dict(grid=idx,archive=case['source'],seats=seats,horizon=horizon,labels=n,
            feasible=inner*anchor,ceiling=outer*anchor,library_gap=anchor*sol['restricted_gap'],
            oracle_ceiling=incumbent.min()*anchor,exact_lower=check[0],exact_upper=check[1]))
    assert abs(result[12]['feasible'])<1e-4
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--study',choices=['main','factorial','exact'],default='main')
    a=p.parse_args()
    cases=pd.read_csv(a.cases).sort_values(['source','key']).reset_index(drop=True)
    assert len(cases)==284
    if a.study=='main':
        ids=range(284);configs=[(2,8)]
    else:
        ranks=np.linspace(0,141,12 if a.study=='factorial' else 4).round().astype(int)
        ids=[int(x)+offset for offset in (0,142) for x in ranks]
        configs=[(c,t) for c in (2,4,8) for t in (8,16,24)] if a.study=='factorial' else [(2,2)]
    tasks=[(i+1,cases.iloc[i].to_dict(),c,t) for c,t in configs for i in ids]
    with ProcessPoolExecutor(a.workers) as pool:
        blocks=list(pool.map(run_case,tasks))
    pd.DataFrame([row for block in blocks for row in block]).to_csv(a.out,index=False,float_format='%.10g')
