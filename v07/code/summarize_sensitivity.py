"""Summarize predetermined sensitivity designs and draw Figure 5."""
import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run(results,figures):
    a=pd.read_csv(results/'separation.csv')
    k=pd.read_csv(results/'known_arrival.csv')
    u=pd.read_csv(results/'unknown_arrival.csv')
    summary=dict(
        contexts=int(a.key.nunique()),
        separation=a.groupby(['family','n','design']).mean(numeric_only=True).reset_index().to_dict('records'),
        known_arrival=k.groupby('arrival').mean(numeric_only=True).reset_index().to_dict('records'),
        unknown_arrival=u.groupby('design').mean(numeric_only=True).reset_index().to_dict('records'),
        positive_incidence_class_lowers=int(((u.design=='incidence')&(u.class_lower>1e-8)).sum()),
        maximum_restricted_gap=float(max(a.restricted_gap.max(),k.restricted_gap.max(),u.restricted_gap.max())),
    )
    (results/'sensitivity_summary.json').write_text(json.dumps(summary,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'legend.fontsize':8,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.7,3.2))
    for family,label,color in [('wide','Wide','#32658a'),('close_c','Close conversion','#ba6c35'),
                                ('close_both','Close conversion and dispersion','#5c825b')]:
        z=a[(a.family==family)&(a.design=='split')].groupby('n').mean(numeric_only=True)
        baseline=float(z.baseline_upper.iloc[0])
        x=[0,*z.index.tolist()];y=[100,*(100*z.upper/baseline).tolist()]
        ax.plot(x,y,'o-',color=color,label=f'{label} (baseline {100*baseline:.3f}%)')
    ax.set_xticks([0,16,64,128]);ax.set_ylim(0,104)
    ax.set_xlabel('Simulated known-shopper exposures, split menus')
    ax.set_ylabel('Mean audit upper / mean no-audit upper (%)')
    ax.legend(frameon=False,loc='center right');fig.tight_layout()
    figures.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png','jpg']:
        kwargs={'dpi':600} if ext!='pdf' else {}
        if ext=='jpg':kwargs['pil_kwargs']={'quality':95}
        fig.savefig(figures/('Figure_5.'+ext),bbox_inches='tight',**kwargs)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True)
    p.add_argument('--figures',type=Path,required=True);a=p.parse_args();run(a.results,a.figures)
