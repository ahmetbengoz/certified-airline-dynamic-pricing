"""Export and check the policy associated with the lower fee endpoint for a given quote."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from contract import quote, HERE
from wide import SIG, joint_game
from refine_fees import LIKELIHOODS, MODELS, game_for, solve_signals, event_policy
from test_transfer import replay, library_rules
from validate import OUTSIDE

def export(case,grid,n,wide,bounds):
    a=case['anchor']
    if wide:
        g,h,G,inc,keep=joint_game(case);signals=SIG
    else:
        g=game_for(case,MODELS,8,2);h=g;signals=LIKELIHOODS
        G=g.Z[:,None]*g.base/a;keep=solve_signals(G,signals[12]);inc=keep['row_risk']
    frozen=library_rules(keep)
    entries=np.stack(g.policies)
    def get(n):
        sol=solve_signals(G,signals[n],cost=inc.max()-inc)
        lower=(inc.max()-sol['upper'])*a
        rules=library_rules(sol)
        if not wide or bounds.iloc[0].refined:
            val,expanded=event_policy(h,a,inc,n,True,signals=signals)
            if val>lower:rules=expanded
        def gains(model_game,signal,base_signal):
            return replay(model_game,entries,signal,rules)-replay(model_game,entries,base_signal,frozen)
        gain=gains(g,signals[n][:8],signals[12][:8])
        if wide:gain=np.r_[gain,gains(game_for(case,OUTSIDE,8,2),signals[n][8:],signals[12][8:])]
        assert abs(gain.min()-bounds.set_index('labels').loc[n,'low'])<1e-5
        return dict(rules=rules,paired_gross_gain_usd=gain.tolist())
    prices=json.loads(case['grid'])
    return dict(grid=grid,labels=int(n),traffic=int(24-n),models=signals[n].shape[0],stock_states=g.states,
        available_prices=[list(product(*[prices if q else [0.] for q in state])) for state in g.states],
        price_action_by_entry_time_stock=entries.tolist(),frozen=frozen,changed=get(n),retuned=get(12))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True,type=Path);p.add_argument('--grid',required=True,type=int)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--wide',action='store_true')
    p.add_argument('--margin',type=float,default=1.);p.add_argument('--premium',type=float,default=0.)
    a=p.parse_args()
    b=pd.read_csv(HERE/('wide.csv.gz' if a.wide else 'bounds.csv.gz'))
    part=b[b.grid==a.grid];case=pd.read_csv(a.cases).sort_values(['source','key']).iloc[a.grid-1]
    n=int(quote(part,margin=a.margin,premium=a.premium).iloc[0].labels)
    a.out.write_text(json.dumps(export(case,a.grid,n,a.wide,part))+'\n')
