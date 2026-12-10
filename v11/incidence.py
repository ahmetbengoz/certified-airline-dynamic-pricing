"""Finite-family stress tests anchored to published airline search conversion rates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v09'/'code'))
from audit_design import full_likelihood, solve_signals
from game_core import Game
from hybrid_core import Hybrid

FAMILIES = {'original': (.20,.70), 'itinerary': (.082,.197), 'login': (.048,.196)}
def evaluate(row):
    output = []
    for family, rates in FAMILIES.items():
        pairs = np.array(list(product(rates, (.4,.8))))
        game = Game(json.loads(row.grid),row.anchor,150/row.anchor,T=8,cap=(2,2),
                    models=[(p,.4) for p,_ in pairs],arrival=pairs[:,1])
        hybrid = Hybrid(game)
        base = solve_signals(game.base,np.ones((4,1)))
        base_lower = max(hybrid.bound(q,1) for q in base['priors'])
        designs = []
        for n in range(25):
            likelihood = full_likelihood(pairs,[n,24-n])
            plan = solve_signals(game.base,likelihood)
            lower = max(float(hybrid.tail(8,game.initial,(likelihood*q[:,None]).T).sum())
                        for q in plan['priors'])
            lower = max(lower,likelihood.min(axis=0).sum()*base_lower)
            upper = plan['upper']
            assert lower <= upper+1e-8
            designs.append((n,upper,lower,1-likelihood.max(axis=0).sum()/4))
        pick = min(designs,key=lambda d:(d[1],d[0]))
        classify = min(designs,key=lambda d:(d[3],d[0]))
        even = designs[12]
        output.append(dict(source=row.source, grid=row.grid_id, family=family,
                           shoppers=pick[0],class_shoppers=classify[0],
                           price_upper=pick[1],class_upper=classify[1],even_upper=even[1],
                           strict_class=int(classify[2]-pick[1]>1e-7),
                           strict_even=int(even[2]-pick[1]>1e-7)))
    return output

if __name__=='__main__':
    from types import SimpleNamespace
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4); args=p.parse_args()
    cases=pd.read_csv(args.cases).sort_values(['source','key'])
    assert len(cases)==284 and not cases.duplicated(['source','key']).any()
    cases['grid_id']=range(1,len(cases)+1)
    rows=[SimpleNamespace(**r) for r in cases.to_dict('records')]
    with ProcessPoolExecutor(args.workers) as pool:
        result=pd.DataFrame([r for batch in pool.map(evaluate,rows) for r in batch])
    args.out.mkdir(exist_ok=True,parents=True)
    result.to_csv(args.out/'incidence_grids.csv',index=False)
    summary=result.groupby(['family','source']).agg(grids=('grid','size'),mean_shoppers=('shoppers','mean'),class_shoppers=('class_shoppers','mean'),price_upper=('price_upper','mean'),class_upper=('class_upper','mean'),even_upper=('even_upper','mean'),strict_class=('strict_class','sum'),strict_even=('strict_even','sum'))
    summary.to_csv(args.out/'incidence_summary.csv')
