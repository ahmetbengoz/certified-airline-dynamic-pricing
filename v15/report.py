"""Reproduce the two-sided threshold and chronological forecast exhibits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from screen import intervals,decide,TOLERANCE

HERE=Path(__file__).resolve().parent

def report(out, designs, weeks):
    out.mkdir(parents=True,exist_ok=True)
    b=pd.read_csv(designs)
    a=intervals(b,pd.read_csv(HERE.parent/'v14/assurance_grids.csv'))
    rows=[]
    trivial=b[b.shoppers==12][['incumbent_itinerary','incumbent_login']].min(axis=1)
    for t in (0,.01,.05,.10,.25,.50,1.):
        counts=decide(a,t).decision.value_counts()
        rows.append(dict(threshold=t,qualifies=counts.get('qualifies',0),ruled_out=counts.get('ruled_out',0),
                         unresolved=counts.get('unresolved',0),perfect_info_only=(trivial<t/100-TOLERANCE).sum()))
    table=pd.DataFrame(rows)
    assert (table[['qualifies','ruled_out','unresolved']].sum(axis=1)==len(a)).all()
    assert (table.ruled_out>=table.perfect_info_only).all()
    table.to_csv(out/'screen_counts.csv',index=False)
    w=pd.read_csv(weeks)
    assert not w.duplicated(['history','prior','budget','labels','fold']).any()
    folds=w.fold.nunique()
    # Circular blocks preserve adjacent test weeks; treat intervals as descriptive.
    rng=np.random.default_rng(451)
    starts=rng.integers(folds,size=(5000,(folds+2)//3))
    idx=((starts[:,:,None]+np.arange(3)[None,None,:])%folds).reshape(5000,-1)[:,:folds]
    results=[]
    for (history,k,budget),group in w[w.budget>0].groupby(['history','prior','budget']):
        panel=group.pivot(index='fold',columns='labels',values='mae').sort_index()
        panel[-1]=w[(w.history==history)&(w.budget==0)].set_index('fold').mae
        for n in [-1,0,budget//2,budget]:
            gain=(panel[budget//2]-panel[n]).to_numpy()
            low,high=np.quantile(gain[idx].mean(axis=1),[.025,.975])
            results.append(dict(history=history,k=k,budget=budget,labels=n,mae=panel[n].mean(),
                 improvement_over_equal=gain.mean(),low=low,high=high,weeks_better=(gain>0).sum()))
    res=pd.DataFrame(results)
    res.to_csv(out/'forecast_summary.csv',index=False,float_format='%.10g')
    vis=table.iloc[1:].reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(6,3),layout='constrained')
    bottom=np.zeros(len(vis))
    for col,name,color in [('ruled_out','Ruled out','#37657A'),('unresolved','Unresolved','#d9dfe1'),('qualifies','Qualifies','#aa552d')]:
        ax.bar(np.arange(len(vis)),vis[col],bottom=bottom,label=name,color=color,width=.7)
        bottom+=vis[col]
    ax.set_xticks(np.arange(len(vis)),[f'{t:.2f}' for t in vis.threshold])
    ax.set_xlabel('Required improvement in each group (percentage points)')
    ax.set_ylabel('Fare grids')
    ax.set_ylim(0,320)
    ax.legend(loc='upper center',ncols=3,fontsize=8,frameon=False)
    ax.spines[['right','top']].set_visible(False)
    fig.savefig(out/'screen.png',dpi=220)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--designs',type=Path,default=HERE/'design_bounds.csv')
    p.add_argument('--weeks',type=Path,default=HERE/'value_weeks.csv')
    a=p.parse_args()
    report(a.out,a.designs,a.weeks)
