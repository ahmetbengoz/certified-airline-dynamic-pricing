"""Re-evaluate the two focal comparator bounds after one exact selling decision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import pandas as pd
import numpy as np
from incidence import FAMILIES, Game, Hybrid, solve_signals, full_likelihood

def one_step(h, weights):
    g=h.g
    t,i=g.T,g.initial
    kernel, revenue, successors=g.kern[i]
    costs=weights@h.D[t,i]
    samples,actions=costs.shape
    for event,next_state in enumerate(successors):
        updated=weights[:,None,:]*kernel[:,:,event].T[None,:,:]
        costs+=h.tail(t-1,next_state,updated.reshape(-1,g.M)).reshape(samples,actions)
    return costs.min(axis=1)

def evaluate(args):
    record, family, comparator, price, old_class, old_even=args
    pairs=np.array(list(product(FAMILIES[family],(.4,.8))))
    g=Game(json.loads(record['grid']),record['anchor'],150/record['anchor'],
           cap=(2,2),T=8,models=[(p,.4) for p,_ in pairs],arrival=pairs[:,1])
    h=Hybrid(g)
    q=np.ones(4)/4
    assert abs(one_step(h,q[None,:])[0]-h.bound(q,1))<1e-10
    improved={}
    for n in {int(comparator),12}:
        F=full_likelihood(pairs,[n,24-n])
        plan=solve_signals(g.base,F)
        lb=max(one_step(h,(F*q[:,None]).T).sum() for q in np.unique(plan['priors'],axis=0))
        assert lb<=plan['upper']+1e-8
        improved[n]=lb
    return dict(source=record['source'],grid=record['id'],family=family,
                refined_class=int(old_class or improved[comparator]-price>1e-7),
                refined_even=int(old_even or improved[12]-price>1e-7))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=4); a=p.parse_args()
    cases=pd.read_csv(a.cases).sort_values(['source','key']).reset_index(drop=True)
    cases['id']=cases.index+1;records=cases.to_dict('records')
    tasks=[(records[r.grid-1],r.family,r.class_shoppers,r.price_upper,r.strict_class,r.strict_even)
           for r in pd.read_csv(a.out/'incidence_grids.csv').itertuples()]
    with ProcessPoolExecutor(a.workers) as pool:
        results=pd.DataFrame(pool.map(evaluate,tasks,chunksize=4))
    results.to_csv(a.out/'refined_grids.csv',index=False)
    results.groupby(['family','source'])[['refined_class','refined_even']].sum().to_csv(a.out/'refined_summary.csv')
