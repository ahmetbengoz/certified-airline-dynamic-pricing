"""Generate every manuscript number and publication figures from clean outputs."""
import argparse,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run(results,figures):
    figures.mkdir(parents=True,exist_ok=True)
    b=pd.read_csv(results/'base.csv');a=pd.read_csv(results/'adaptive.csv')
    d=pd.read_csv(results/'audits.csv');c=pd.read_csv(results/'calibration.csv')
    s=pd.read_csv(results/'scale.csv');m=pd.read_csv(results/'misspecification.csv')
    v=pd.read_csv(results/'simulation.csv')
    summary={
      'base':b.groupby(['source','eta']).mean(numeric_only=True).reset_index().to_dict('records'),
      'adaptive':a.mean(numeric_only=True).to_dict(),
      'audit':d.groupby(['n','design']).mean(numeric_only=True).reset_index().to_dict('records'),
      'calibration':c.groupby('n').mean(numeric_only=True).reset_index().to_dict('records'),
      'scale':s.groupby(['capacity','T','states']).mean(numeric_only=True).reset_index().to_dict('records'),
      'misspecification':m.mean(numeric_only=True).to_dict(),
      'simulation':dict(paths=int(v.episodes.sum()),max_zscore=float(v.zscore.max()),
                         invalid_paths=int(v.invalid_inventory_paths.sum())),
      'maximum_restricted_audit_gap':float(d.restricted_gap.max()),
      'covered_calibration_violations':int(((c.true_regret>c.upper+1e-8)&c.covered).sum()),
      'python':platform.python_version(),
    }
    (results/'summary.json').write_text(json.dumps(summary,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42})
    def save(fig,name):
        fig.savefig(figures/(name+'.pdf'),bbox_inches='tight')
        fig.savefig(figures/(name+'.png'),dpi=600,bbox_inches='tight')
        fig.savefig(figures/(name+'.jpg'),dpi=600,bbox_inches='tight',pil_kwargs={'quality':95})
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(7,2.9),sharey=True)
    for ax,source in zip(axs,['ATM2026','Expedia2022']):
        x=np.arange(3);z=b[b.source==source].groupby('eta').mean(numeric_only=True)*100
        ax.bar(x-.17,z.central,.32,label='Central nominal',color='#b9c9d6')
        ax.bar(x+.17,z.mixture_upper,.32,label='Mixture upper bound',color='#32658a')
        ax.scatter(x+.17,z.prefix1_lower,c='#b14534',marker='_',s=170,
                   label='Global lower bound',zorder=4)
        ax.set_xticks(x,['0.5','1.5','3.0']);ax.set_xlabel('Designed price sensitivity η')
        ax.set_title('2026 Google Flights quotes' if source=='ATM2026' else '2022 Expedia quotes')
    axs[0].set_ylabel('Mean worst-case relative regret (%)')
    axs[0].legend(loc='upper left',frameon=False)
    fig.tight_layout();save(fig,'Figure_1')
    fig,ax=plt.subplots(figsize=(6.7,3.1))
    for vals,label,color in [(a.base_upper-a.base_lower,'Fixed-library interval','#a7b9c7'),
                              (a.gap,'Two-decision adaptive interval','#32658a')]:
        ax.step(np.sort(vals)*100,np.arange(1,len(a)+1)/len(a),where='post',label=label,color=color,lw=2)
    ax.set_xlabel('Upper–lower width (percentage points)');ax.set_ylabel('Fraction of 32 contexts')
    ax.legend(frameon=False);ax.set_ylim(0,1.03);fig.tight_layout();save(fig,'Figure_2')
    fig,ax=plt.subplots(figsize=(6.7,3.2))
    inset=ax.inset_axes([.19,.47,.29,.40])
    base=d[d.n==0][['upper','global_lower']].mean()*100
    for design,color,label in [('equal','#ba6c35','Equal-price incidence audit'),
                                ('split','#32658a','Split equal/unequal-price audit')]:
        z=d[d.design==design].groupby('n')[['upper','global_lower']].mean()*100
        n=np.r_[0,z.index.to_numpy()];lo=np.r_[base.global_lower,z.global_lower];hi=np.r_[base.upper,z.upper]
        ax.plot(n,hi,'o-',color=color,label=label+' (upper)')
        ax.plot(n,lo,'--',color=color,lw=1)
        ax.fill_between(n,lo,hi,color=color,alpha=.12)
        inset.plot(n[1:],hi[1:],'o-',color=color,lw=1,markersize=3)
        inset.plot(n[1:],lo[1:],'--',color=color,lw=.8)
    ax.set_xlabel('Known shopper exposures before selling');ax.set_ylabel('Mean relative regret (%)')
    ax.set_xticks([0,16,64,128]);ax.legend(frameon=False)
    inset.set_xticks([16,64,128]);inset.set_ylim(0,.42)
    inset.tick_params(labelsize=6)
    inset.set_title('Detail: N ≥ 16',fontsize=7)
    ax.text(.98,.96,'Dashed: global lower bound\nShading: bound interval',transform=ax.transAxes,
            ha='right',va='top',fontsize=8)
    fig.tight_layout();save(fig,'Figure_3')
    fig,ax=plt.subplots(figsize=(6.3,3.1))
    vals=[m.fitted_upper.mean(),m.expanded_mixture_regret.mean(),m.expanded_central_regret.mean()]
    bars=ax.bar([0,1,2],np.array(vals)*100,color=['#32658a','#ba6c35','#b9c9d6'],width=.58)
    ax.set_xticks([0,1,2],['Mixture: six models\n(fitted upper bound)',
                          'Same mixture:\n20-model stress','Central nominal:\n20-model stress'])
    ax.set_ylabel('Mean worst-case relative regret (%)')
    ax.set_ylim(0,max(vals)*115)
    for bar,val in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.2,
                                         f'{val*100:.2f}%',ha='center',fontsize=9)
    fig.tight_layout();save(fig,'Figure_4')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True)
    p.add_argument('--figures',type=Path,required=True);a=p.parse_args();run(a.results,a.figures)
