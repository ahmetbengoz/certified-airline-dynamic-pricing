"""Summarize the budget frontier and model-family stress test on both sources."""
import argparse
import hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def summarize(out):
    selected=pd.read_csv(out/'selected.csv')
    front=pd.read_csv(out/'frontier.csv')
    stress=pd.read_csv(out/'stress.csv').pivot(index=['source','context'],columns='method',values='outside_worst').reset_index()
    newer=selected.loc[selected.source=='ATM2026','context'].unique()
    core=sorted(newer,key=lambda k:hashlib.sha256(('allocation-v8|'+k).encode()).hexdigest())[:12]
    groups={'2026 core':lambda d:(d.source=='ATM2026')&d.context.isin(core),'2026 additional':lambda d:(d.source=='ATM2026')&~d.context.isin(core),'2026 all':lambda d:d.source=='ATM2026','2022 all':lambda d:d.source=='Expedia2022','Both sources':lambda d:d.source.notna()}
    records=[];other=[]
    for panel,mask in groups.items():
        for (c,t,k),z in selected[mask(selected)].groupby(['cap','T','shopper_cost']):
            records.append(dict(panel=panel,stock=c,horizon=t,cost=k,grids=len(z),shopper=z.shopper.mean(),classification_shopper=z.id_shopper.mean(),lower=z.design_opt_lower.mean(),upper=z.upper.mean(),class_upper=z.id_upper.mean(),strict=int((z.cert_vs_blind>1e-7).sum())))
        z=stress[mask(stress)];diff=z.pricing-z.identification
        other.append(dict(panel=panel,grids=len(z),pricing=z.pricing.mean(),classification=z.identification.mean(),equal_spend=z.equal_spend.mean(),higher=int((diff>1e-7).sum()),lower=int((diff < -1e-7).sum()),tied=int((diff.abs()<=1e-7).sum())))
    df=pd.DataFrame(records);df.to_csv(out/'allocation_summary.csv',index=False)
    pd.DataFrame(other).to_csv(out/'stress_summary.csv',index=False)
    f=front.query('cap==2 and T==8').groupby(['source','shopper_cost','shopper'])[['lower','upper']].mean().reset_index()
    f.to_csv(out/'frontier_means.csv',index=False)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,sharey=True,figsize=(7,5.25))
    fig.subplots_adjust(left=.1,right=.98,top=.92,bottom=.18,hspace=.48,wspace=.16)
    for i,source in enumerate(['ATM2026','Expedia2022']):
        for j,cost in enumerate([1,2]):
            ax=axes[i,j];d=f[(f.source==source)&(f.shopper_cost==cost)]
            ax.fill_between(d.shopper,100*d.lower,100*d.upper,color='#bdced2',label='Global lower to feasible upper')
            ax.plot(d.shopper,100*d.upper,color='#09596c',label='Feasible upper')
            ax.axvline(10 if cost==1 else 6,color='#a13a12',ls='--',label='Classification design')
            ax.set(title=f'{source[-4:]} fare grids  ·  cost {cost}:1',xlim=(0,d.shopper.max()),ylim=(0,4.4))
            ax.grid(axis='y',alpha=.2);ax.set_xticks(np.arange(0,d.shopper.max()+1,4 if cost==1 else 2))
            if i==1:ax.set_xlabel('Shopper records')
            if j==0:ax.set_ylabel('Relative regret (%)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3,fontsize=8)
    for ext in ['png','pdf']:fig.savefig(out/f'Allocation.{ext}',dpi=600)
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);summarize(p.parse_args().out)
