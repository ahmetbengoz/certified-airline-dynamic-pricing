"""Reproduce the published tables, paired-week sensitivity intervals and figure."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(root, out, assurance=None, replay=None):
    out.mkdir(parents=True, exist_ok=True)
    a = pd.read_csv(assurance or root/'assurance_grids.csv')
    b = pd.read_csv(root.parent/'v12/common_grids.csv')
    a = a.merge(b[['grid','source','equal_lower','strict_both']], on=['grid','source'],validate='one_to_one')
    a['new_union'] = (a.equal_lower - a[['itinerary_risk','login_risk']].max(axis=1)) > 1e-7
    a['positive_001'] = a.margin > .0001
    a['positive_005'] = a.margin > .0005
    a.groupby('source').agg(grids=('grid','size'),pooled_union=('union_strict','sum'),
        pooled_both=('strict_both','sum'),targeted_both=('both','sum'),targeted_union=('new_union','sum'),
        mean_linked=('shoppers','mean'),over_001=('positive_001','sum'),
        over_005=('positive_005','sum')).to_csv(out/'screen.csv')
    w = pd.read_csv(replay or root/'replay_weeks.csv')
    assert not w.duplicated(['fold','quota','shoppers','prior_strength']).any()
    n = w.fold.nunique()
    # Use the same sampled weeks in each paired descriptive interval.
    draws = np.random.default_rng(815).integers(n, size=(5000, n))
    rows = []
    for (q,k), group in w[w.prior_strength>0].groupby(['quota','prior_strength']):
        p = group.pivot(index='fold',columns='shoppers',values='credit').sort_index()/168
        for base in (-2,-1):
            p[base] = w[(w.quota==q)&(w.shoppers==base)].set_index('fold').credit/168
        for s in (-2,-1,0,12,24):
            diff = (p[s]-p[12]).to_numpy()
            low,high = np.quantile(diff[draws].mean(axis=1), [.025,.975])
            rows.append(dict(quota=q,prior=k,shoppers=s,weekly_count=n,
                credit_per_hour=p[s].mean(),difference=diff.mean(),low=low,high=high,
                weeks_positive=(diff>1e-8).sum(),weeks_negative=(diff < -1e-8).sum()))
    result = pd.DataFrame(rows)
    result.to_csv(out/'replay_summary.csv',index=False,float_format='%.9g')
    vis = result[(result.prior==12)&result.shoppers.isin([0,24])]
    fig,ax=plt.subplots(figsize=(6.3,2.95),layout='constrained')
    for s,offset,color,marker,label in [(0,-.09,'#144b67','o','24 traffic windows'),(24,.09,'#9b421e','s','24 booking labels')]:
        v = vis[vis.shoppers==s]
        x = np.arange(len(v))+offset
        ax.errorbar(x,v.difference,yerr=np.stack([v.difference-v.low,v.high-v.difference]),
                    color=color,fmt=marker,capsize=4,lw=1.5,label=label)
    ax.axhline(0,color='#444444',lw=.8)
    ax.set_xticks(range(3),['1','2','4'])
    ax.set_xlabel('Booking quota per hour')
    ax.set_ylabel('Change in credit per hour (USD)')
    ax.legend(frameon=False,fontsize=8)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'replay.png',dpi=220)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--assurance', type=Path)
    p.add_argument('--replay', type=Path)
    args=p.parse_args()
    report(Path(__file__).resolve().parent,args.out,args.assurance,args.replay)
