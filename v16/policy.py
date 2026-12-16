"""Export a complete feasible contingent pricing policy for one archive grid and chosen split."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from fees import HERE, MODELS, LIKELIHOODS, game_for, solve_signals

def export(cases,grid,n):
    if not (1<=grid<=284 and 0<=n<=24):
        raise ValueError('Use a grid in 1..284 and a label count in 0..24')
    case=pd.read_csv(cases).sort_values(['source','key']).iloc[grid-1]
    g=game_for(case,MODELS,8,2)
    losses=g.Z[:,None]*g.base/case.anchor
    keep=solve_signals(losses,LIKELIHOODS[12])
    risk=keep['row_risk']
    change=solve_signals(losses,LIKELIHOODS[n],cost=risk.max()-risk)
    prices=json.loads(case.grid)
    def serialize(sol):
        return dict(mixture_weights=sol['weights'].tolist(),policy_entry_by_count=sol['actions'].tolist())
    return dict(grid=grid,labels=n,traffic=24-n,price_levels_usd=prices,incumbent=serialize(keep),
        candidate=serialize(change),model_order=MODELS.tolist(),incumbent_loss_usd=(risk*case.anchor).tolist(),
        candidate_gain_usd=((risk.max()-change['row_risk'])*case.anchor).tolist(),states=g.states,
        available_fare_vectors=[[list(a) for a in itertools.product(*[prices if q else [0.] for q in state])] for state in g.states],
        price_vector_index_by_entry_period_state=np.stack(g.policies).tolist(),
        instructions='Draw a column using mixture_weights. Its array gives the policy entry at count index successes_labels*(traffic+1)+successes_traffic. Use remaining periods and stock state to look up that entry’s price vector. The incumbent uses 12 traffic and 12 label trials.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--grid',type=int,required=True)
    p.add_argument('--labels',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(export(a.cases,a.grid,a.labels),indent=1)+'\n')
