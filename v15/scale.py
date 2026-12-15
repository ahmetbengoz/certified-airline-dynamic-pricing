"""Recompute both endpoints at three inventory sizes on systematic archive ranks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from outer import MODELS, LIKELIHOODS, group_floor, game_for, solve_signals

HERE=Path(__file__).resolve().parent

def run(task):
    idx,case,horizon,cap=task
    start=perf_counter()
    incumbent=[]
    floors=[]
    for group in (0,4):
        u,l=group_floor(case,group,horizon,cap)
        incumbent.append(u);floors.append(l)
    ceiling=np.max(np.min(np.array(incumbent)[:,None]-np.array(floors),axis=0))
    lower=np.array(floors)[:,12].repeat(4)
    shift=lower.max()-lower
    game=game_for(case,MODELS,horizon,cap)
    plans=[solve_signals(game.base,f,cost=shift) for f in LIKELIHOODS]
    n=int(np.argmin([p['upper'] for p in plans]))
    margin=lower.max()-plans[n]['upper']
    assert margin<=ceiling+1e-7
    return dict(grid=idx,archive=case['source'],horizon=horizon,seats=cap,inventory_states=(cap+1)**2,
                shoppers=n,lower_pp=100*margin,upper_pp=100*ceiling,seconds=perf_counter()-start)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,default=HERE/'normalized_cases.csv')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    cases=pd.read_csv(a.cases).sort_values(['source','key']).reset_index(drop=True)
    ranks=[0,28,56,85,113,141]
    ids=[i+j for j in (0,142) for i in ranks]
    tasks=[(i+1,cases.iloc[i].to_dict(),h,c) for h,c in [(8,2),(16,4),(24,8)] for i in ids]
    with ProcessPoolExecutor(a.workers) as pool:
        result=list(pool.map(run,tasks))
    pd.DataFrame(result).to_csv(a.out,index=False,float_format='%.10g')
