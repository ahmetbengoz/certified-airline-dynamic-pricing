"""Regenerate the procurement and chronological forecast exhibits from archived aggregate outputs."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from quote import HERE, screen, TOL
from booking import choose

def produce(out):
    out.mkdir(parents=True,exist_ok=True)
    main=pd.read_csv(HERE/'main.csv.gz')
    assert len(main)==7100 and main.library_gap.abs().max()<1e-5
    decisions=[]
    for retune in [False,True]:
        for fee in (0,.01,.05,.1,.25,.5,1,2):
            s=screen(main,fee,free_retuning=retune)
            counts=s.decision.value_counts()
            decisions.append(dict(free_retuning=retune,fee=fee,**{k:int(counts.get(k,0)) for k in ['covers','excluded','unresolved']},oracle_excludes=int((s.simple<fee-TOL).sum())))
    pd.DataFrame(decisions).to_csv(out/'decisions.csv',index=False)
    s=screen(main,0)
    s.to_csv(out/'grid_intervals.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,3.8))
    x=np.arange(1,285)
    for col,name,color in [('high','Upper fee bound','#23665f'),('low','Attainable fee','#b55427')]:
        ax.plot(x,s[col].sort_values(),label=name,color=color,lw=2.3)
    ax.set(xlabel='Grid rank within each series (284 grids)',ylabel='USD per selling episode',xlim=(1,284),ylim=(-.02,2))
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.25)
    ax.legend(frameon=False,loc='upper left')
    fig.tight_layout()
    fig.savefig(out/'fees.png',dpi=300)
    fig.savefig(out/'Figure_1.png',dpi=1100)
    plt.close(fig)
    factorial=screen(pd.read_csv(HERE/'factorial.csv.gz'),.1)
    factorial.groupby(['seats','horizon']).agg(cases=('grid','size'),median_low=('low','median'),median_high=('high','median'),covers=('decision',lambda s:(s=='covers').sum()),excludes=('decision',lambda s:(s=='excluded').sum())).to_csv(out/'factorial.csv')
    e=pd.read_csv(HERE/'exact.csv').query('labels!=12')
    assert (e.exact_lower<=e.exact_upper+TOL).all() and (e.feasible<=e.exact_upper+TOL).all() and (e.exact_lower<=e.ceiling+TOL).all()
    e.groupby('grid')[['feasible','exact_lower','exact_upper','ceiling']].max().to_csv(out/'exact.csv')
    outside=pd.read_csv(HERE/'outside.csv')
    plus=pd.read_csv(HERE/'expanded.csv.gz').query('labels!=12').groupby('grid')[['feasible','library_ceiling','ceiling']].max()
    assert len(plus)==284 and (plus.feasible<=plus.ceiling+TOL).all()
    sensitivity=outside.set_index('grid').join(plus.add_prefix('refit_'))
    sensitivity.to_csv(out/'model_sensitivity.csv')
    weeks=pd.read_csv(HERE/'booking_weeks.csv.gz')
    picks=choose(weeks)
    picks.to_csv(out/'weekly_decisions.csv',index=False)
    picks.groupby(['mode','history','rule']).agg(mae=('mae','mean'),weeks=('mae','size'),bought=('labels',lambda x:(x>=0).sum())).to_csv(out/'booking.csv')
    rng=np.random.default_rng(451)
    ix=((rng.integers(16,size=(5000,6))[:,:,None]+np.arange(3))%16).reshape(5000,-1)[:,:16]
    checks=[]
    for (mode,history),g in picks.groupby(['mode','history']):
        wide=g.pivot(index='fold',columns='rule',values='mae')
        for rule in ['optional','recent_agreement','must_buy','traffic','equal','labels']:
            diff=(wide[rule]-wide.history).to_numpy()
            low,high=np.quantile(diff[ix].mean(1),[.025,.975])
            checks.append(dict(mode=mode,history=history,rule=rule,difference=diff.mean(),low=low,high=high))
    pd.DataFrame(checks).to_csv(out/'paired.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    produce(p.parse_args().out)
