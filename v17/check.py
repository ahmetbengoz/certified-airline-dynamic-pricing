"""Check the fee ceilings against unrestricted two-period solves and a finer nested mesh."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from refine_fees import HERE, MODELS, LIKELIHOODS, game_for, solve_signals, audit_maps, pair_values, event_policy

def run(cases):
    archived=pd.read_csv(HERE.parent/'v16/exact.csv')
    maps={k:list(audit_maps(k)) for k in (33,65,129)}
    rows=[]
    for idx,part in archived.groupby('grid'):
        row=cases[idx-1];a=row['anchor'];g=game_for(row,MODELS,2,2)
        inc=solve_signals(g.base*g.Z[:,None]/a,LIKELIHOODS[12])['row_risk']
        rev=g.Z-a*inc;previous=np.full(25,np.inf);q=np.linspace(0,1,33)
        lower=np.array([event_policy(g,a,inc,n) for n in range(25)])
        for k,mapping in maps.items():
            top=np.full(25,inc.min()*a)
            for i,j,mat in mapping:
                bound=pair_values(g,i,j,k)
                top=np.minimum(top,(mat@bound-q*rev[i]-(1-q)*rev[j]).min(1))
            assert (top<=previous+1e-6).all()
            assert (top>=part.exact_lower.to_numpy()-1e-5).all()
            assert (lower<=part.exact_upper.to_numpy()+1e-5).all()
            previous=top
            rows.append(dict(grid=idx,mesh=k,designs=25,max_feasible_shortfall=(part.exact_upper.to_numpy()-lower).max(),
                             max_upper_slack=(top-part.exact_lower.to_numpy()).max()))
    return pd.DataFrame(rows)
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();run(pd.read_csv(a.cases).sort_values(['source','key']).to_dict('records')).to_csv(a.out,index=False)
