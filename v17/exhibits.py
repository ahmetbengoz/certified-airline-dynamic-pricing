"""Reproduce the procurement counts, benchmark diagnostic, stress curve and booking decisions."""
from pathlib import Path
from argparse import ArgumentParser
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from contract import quote, HERE, TOL
from historical_choices import compare,summarize

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    old=pd.read_csv(HERE.parent/'v16/main.csv.gz').rename(columns={'feasible':'low','ceiling':'high'})
    narrow=pd.read_csv(HERE/'bounds.csv.gz')
    wide=pd.read_csv(HERE/'wide.csv.gz')
    rows=[]
    for family,b in [('original',old),('eight',narrow),('seventeen',wide)]:
        for frozen in (True,False):
            for fee in (0,.01,.05,.1,.25,.5,1.):
                x=quote(b,fee,frozen=frozen)
                counts=x.decision.value_counts()
                rows.append(dict(family=family,frozen=frozen,fee=fee,**{v:int(counts.get(v,0)) for v in ('covered','excluded','open')},
                            median_lower=x.fee_lower.median(),median_upper=x.fee_upper.median()))
    pd.DataFrame(rows).to_csv(out/'counts.csv',index=False)
    for name,b in [('eight',narrow),('seventeen',wide)]:
        quote(b,.10).to_csv(out/(name+'_decisions.csv'),index=False)
    oldq=quote(old,.1).set_index('grid')
    newq=quote(narrow,.1).set_index('grid')
    comparison=[]
    for low,lo in [('old',oldq.low),('event',newq.low)]:
        for upper,hi in [('old',oldq.retain_high),('pair',newq.retain_high)]:
            comparison.append(dict(lower=low,incumbent_ceiling=upper,covered=int((lo-hi>.1+TOL).sum())))
    pd.DataFrame(comparison).to_csv(out/'ablation.csv',index=False)
    t=pd.read_csv(HERE/'transfer.csv')
    s=t[t.fit_gain>.1+TOL].copy()
    assert (s.stress_gain<0).all()
    s['radius']=(s.fit_gain-.10)/(s.fit_gain-s.stress_gain)
    s.to_csv(out/'tolerance.csv',index=False)
    b=np.r_[0,np.sort(s.radius.to_numpy()),.5]
    y=np.r_[len(s),np.arange(len(s)-1,-1,-1),0]
    fig,ax=plt.subplots(figsize=(7,3.8))
    ax.step(100*b,y,where='post',color='#145b68',linewidth=2.3)
    ax.set(xlabel='Allowed share of episodes under omitted demand laws (%)',ylabel='Policies covering ten cents',xlim=(0,50),ylim=(0,59))
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.25)
    fig.tight_layout()
    for name,dpi in [('figure.png',300),('Figure_1.png',1100)]:fig.savefig(out/name,dpi=dpi)
    plt.close(fig)
    weeks=compare(pd.read_csv(HERE/'hotel_scores.csv.gz'))
    weeks.to_csv(out/'hotel_decisions.csv',index=False)
    summarize(weeks).to_csv(out/'hotel_summary.csv',index=False)
if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path)
    run(p.parse_args().out)
