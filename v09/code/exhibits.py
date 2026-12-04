"""Generate manuscript exhibits directly from the experiment and test outputs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(root):
    figdir=root/'figures';figdir.mkdir(exist_ok=True)
    sel=pd.read_csv(root/'design/allocation_selected.csv')
    grid=pd.read_csv(root/'design/allocation_grid.csv')
    assert len(sel)==96 and len(grid)==1824 and (grid.lower<=grid.upper+1e-8).all()
    key=['cap','T','shopper_cost']
    metrics=['shopper','id_shopper','design_opt_lower','upper','id_upper','equal_spend_upper','uniform_mean_upper']
    table=sel.groupby(key)[metrics].mean().reset_index()
    table.to_csv(figdir/'allocation_means.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(1,2,figsize=(8,3.55),sharey=True,layout='constrained')
    for axis,(cost,part) in zip(ax,grid.query('cap==2 and T==8').groupby('shopper_cost')):
        grp=part.groupby('shopper')
        x=np.array(sorted(grp.groups))
        lo=100*grp.lower.mean().values;hi=100*grp.upper.mean().values
        axis.fill_between(x,lo,hi,color='#86b2c1',alpha=.6,label='Global lower to feasible upper')
        axis.plot(x,hi,'-',color='#085469',lw=1.6,label='Feasible pricing loss')
        optimum=part.loc[part.groupby('context').class_error.idxmin(),'shopper'].mean()
        axis.axvline(optimum,color='#ab4a27',ls='--',label='Lowest classification error')
        axis.set(xlabel='Shopper records',title=f'Shopper cost {cost}, traffic cost 1',xlim=(0,x.max()))
    ax[0].set_ylabel('Mean worst-case relative regret (%)')
    ax[0].legend(fontsize=7.6,frameon=False)
    for ext in ['png','pdf']:fig.savefig(figdir/f'Allocation.{ext}',dpi=600)
    plt.close(fig)
    r=pd.read_csv(root/'replay/replay_summary.csv').query("method=='all_calibration'").sort_values('quota')
    fig,ax=plt.subplots(figsize=(6.3,2.7),layout='constrained')
    ax.axvline(0,color='#737373',lw=0.8)
    ax.errorbar(r.difference,r.quota,xerr=[r.difference-r.lo,r.hi-r.difference],fmt='o',ms=6,color='#085469',capsize=4,lw=1.7)
    ax.set(yticks=[1,2,4],yticklabels=['1 booking','2 bookings','4 bookings'],ylabel='Artificial quota',xlabel='Change in posted-price credit per 16 searches (USD)',ylim=(4.6,.4))
    for ext in ['png','pdf']:fig.savefig(figdir/f'Replay.{ext}',dpi=600)
    plt.close(fig)
    allbounds=pd.read_csv(root/'design/signal_scale.csv')
    assert len(allbounds)==18 and (allbounds.global_lower<=allbounds.upper+1e-7).all()
    allbounds.groupby(['n_per_channel','target'])[['raw_outcomes','bins','upper','full_restricted_lower','global_lower','seconds']].mean().to_csv(figdir/'compression_means.csv')
    for cohort in ['empirical','empirical_random']:
        reveal=pd.read_csv(root/cohort/'label_reveal.csv')
        sums=reveal.groupby('n').nll.agg(['mean','median','min','max'])
        sums.to_csv(figdir/(cohort+'_reveal_means.csv'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
