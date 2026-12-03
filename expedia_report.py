"""Summarize computed CSV files; regenerate publication-oriented research figures."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent/'results_expedia'
d=pd.read_csv(P/'experiment.csv');a=pd.read_csv(P/'adaptive_subset.csv');s=pd.read_csv(P/'scale.csv');x=pd.read_csv(P/'exact_tiny.csv');t=pd.read_csv(P/'triple_experiment.csv');z=pd.read_csv(P/'stress_subset.csv')
assert len(d)==6183 and len(a)==128 and len(t)==128 and len(x)==24 and len(z)==128 and len(s)==216
assert (d.enhanced_lower<=d.augmented_mixture_upper+1e-8).all() and (d.augmented_mixture_upper<=d.mixture_upper+1e-8).all()
assert (a.adaptive_upper<=a.mixture_upper+1e-8).all();assert (x.enhanced_lower<=x.exact_minimax+1e-8).all() and (x.exact_minimax<=x.augmented_mixture_upper+1e-8).all()
cols=['nominal_worst_regret','rectangular_worst_regret','average_kernel_worst_regret','central_nominal','rectangular_residual','best_library_deterministic','mixture_upper','augmented_mixture_upper','envelope_lower','pair_lower','enhanced_lower','certificate_gap','enhanced_gap','augmented_gap']
summary={'n':len(d),'main':d[cols].agg(['mean','median','max']).to_dict(),'common_optimum':int(d.common_optimal_policy.sum()),'positive_full_lower':int((d.envelope_lower>1e-10).sum()),'enhanced_lower_improved':int((d.enhanced_lower-d.envelope_lower>1e-10).sum()),'augmented_improved':int((d.mixture_upper-d.augmented_mixture_upper>1e-8).sum()),'within_1pp':{k:int((d[k]<=.01+1e-12).sum()) for k in ['certificate_gap','enhanced_gap','augmented_gap']},'adaptive_mean':a.drop(columns='index').mean(numeric_only=True).to_dict(),'matched_scale_24':s[s['index'].isin(s[s.capacity_each==10]['index'])].groupby('capacity_each').mean(numeric_only=True).to_dict(orient='index'),'exact_tiny_mean':x.drop(columns='index').mean(numeric_only=True).to_dict(),'three_flight_mean':t.select_dtypes('number').mean().to_dict(),'stress_mean':z.drop(columns='index').mean().to_dict()};(P/'summary.json').write_text(json.dumps(summary,indent=2))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
labels=['Nominal (low)','Rectangular revenue','Average kernel','Central nominal','Rectangular residual','Best deterministic','Original mixture','Augmented mixture']; keys=cols[:8]
fig,ax=plt.subplots(figsize=(7.1,4.2));vals=d[keys].mean().to_numpy()*100; yy=np.arange(len(keys));ax.barh(yy,vals,color=['#8c99a8']*6+['#47718e','#23506d']);ax.set_yticks(yy,labels);ax.invert_yaxis();ax.set_xlabel('Mean worst-case relative regret (%)');ax.set_xlim(0,4.5);ax.bar_label(ax.containers[0],fmt='%.3f',padding=3,fontsize=9);ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(P/'figure_policy_comparison.png',dpi=300);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.6,4.1)); vals=np.sort(d.augmented_gap.to_numpy()*100);ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),color='#23506d',label='Enhanced certificate + augmented mixture');vals=np.sort(d.certificate_gap.to_numpy()*100);ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),color='#9a5c43',ls='--',label='Full-set certificate + original mixture');ax.axvline(1,ls=':',color='gray');ax.set_xlabel('Certified upper–lower gap (percentage points)');ax.set_ylabel('Cumulative fraction of contexts');ax.legend(fontsize=8,loc='lower right');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(P/'figure_certificate_cdf.png',dpi=300);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.1)); groups=['train','interior','expanded','beta_ci'];names=['Original six','Interior grid','Expanded grid','Price sensitivity CI'];m=z.mean(numeric_only=True);X=np.arange(4);w=.25
for j,(key,label,col) in enumerate([('nominal_mid','Central nominal','#8c99a8'),('mixture','Narrow training','#23506d'),('wide_mixture','Wide training','#a96543')]):ax.bar(X+(j-1)*w,[m[g+'_'+key]*100 for g in groups],w,label=label,color=col)
ax.set_xticks(X,names);ax.set_ylabel('Mean worst-case relative regret (%)');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(P/'figure_ambiguity_stress.png',dpi=300);plt.close(fig)
print('Report generated; all consistency checks passed.')
