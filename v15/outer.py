"""Upper bounds on the best attainable common gain, for all 25 measurement allocations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v12'))
from common_plan import MODELS, LIKELIHOODS, Game, Hybrid, one_step, solve_signals


def game_for(case, models, horizon, seats):
    return Game(json.loads(case['grid']),float(case['anchor']),150/float(case['anchor']),
        T=horizon,cap=(seats,seats),models=[(p,0.4) for p,_ in models],arrival=models[:,1])

def group_floor(case, start, horizon=8, seats=2):
    group = slice(start,start+4)
    game = game_for(case, MODELS[group], horizon, seats)
    hybrid = Hybrid(game)
    equal = solve_signals(game.base, LIKELIHOODS[12][group])
    atoms = np.eye(4)
    priors = np.vstack([np.ones(4)/4, equal['priors'][-1],
                        *[(atoms[i]+atoms[j])/2 for i,j in combinations(range(4),2)]])
    floors = []
    for likelihood in LIKELIHOODS:
        F = likelihood[group]
        posterior = (priors[:,None,:] * F.T[None,:,:]).reshape(-1,4)
        scores = one_step(hybrid,posterior).reshape(len(priors),-1)
        floors.append(scores.sum(axis=1).max())
    return equal['upper'], np.array(floors)


def evaluate(task):
    idx,case=task
    u0,l0=group_floor(case,0)
    u1,l1=group_floor(case,4)
    return [dict(grid=idx,source=case['source'],shoppers=n,
                 incumbent_itinerary=u0, incumbent_login=u1,
                 floor_itinerary=l0[n],floor_login=l1[n]) for n in range(25)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--workers',type=int,default=4)
    a=parser.parse_args()
    cases=pd.read_csv(a.cases).sort_values(['source','key']).to_dict('records')
    assert len(cases)==284
    with ProcessPoolExecutor(a.workers) as pool:
        blocks=list(pool.map(evaluate,enumerate(cases,1)))
    pd.DataFrame([d for block in blocks for d in block]).to_csv(a.out,index=False,float_format='%.15g')
if __name__=='__main__':
    main()
