from pathlib import Path
import json,sys
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;R=P/'results_expedia';F=Path(sys.argv[1]) if len(sys.argv)>1 else R;F.mkdir(exist_ok=True,parents=True)
a=pd.read_csv(R/'experiment.csv');b=pd.read_csv(R/'belief_depth3.csv');h=pd.read_csv(R/'hybrid_certificate.csv');q=pd.read_csv(R/'posterior_benchmark.csv');o=pd.read_csv(R/'block_benchmark.csv');s=pd.read_csv(R/'market_sensitivity.csv');assert len(a)==6183 and len(b)==len(h)==len(q)==len(o)==128 and len(s)==160
assert set(b['index'])==set(h['index'])==set(q['index'])==set(o['index']);assert np.all(q.hybrid_lower<=q.combined_upper+1e-7)
x=b.merge(q,on=['index','key'],suffixes=('_prefix','_final')).merge(o,on=['index','key']);x['old_gap']=x.augmented_upper-x.old_lower
cols=['nominal_worst_regret','rectangular_worst_regret','average_kernel_worst_regret','central_nominal','rectangular_residual','best_library_deterministic','mixture_upper','augmented_mixture_upper','enhanced_lower','augmented_gap']
summary={'full_2022':a[cols].mean().to_dict(),'subset_128':x.select_dtypes('number').mean().to_dict(),'subset_gap_le_1pp':int((q.certified_gap<=.01+1e-10).sum()),'subset_gap_le_half_pp':int((q.certified_gap<=.005+1e-10).sum()),'subset_gap_le_1e_8':int((q.certified_gap<=1e-8).sum()),'subset_runtime_seconds':{'prefix_median':float(b.seconds.median()),'hybrid_median':float(h.seconds.median()),'posterior_median':float(q.seconds.median())},'sensitivity_32':s.groupby('regime')[['nominal','average_kernel','fixed_mixture','prefix_upper','lower','gap']].mean().to_dict(orient='index'),'tiny2_max_gap':float((pd.read_csv(R/'belief_tiny2.csv').exact_upper-pd.read_csv(R/'belief_tiny2.csv').exact_lower).max()),'tiny3_max_gap':float((pd.read_csv(R/'belief_tiny3.csv').exact_upper-pd.read_csv(R/'belief_tiny3.csv').exact_lower).max())};(R/'summary_v03.json').write_text(json.dumps(summary,indent=2));
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
labels=['Low-conversion nominal','Rectangular revenue','Average kernel','Central nominal','Rectangular residual','Best deterministic','Fixed-library mixture','Augmented mixture'];vals=a[cols[:8]].mean().to_numpy()*100;fig,ax=plt.subplots(figsize=(7,4.0));ax.barh(range(8),vals,color=['#a4a4a4']*6+['#53768c','#264b63']);ax.set_yticks(range(8),labels);ax.invert_yaxis();ax.set_xlabel('Mean worst-case relative regret (%)');ax.set_xlim(0,4.5);ax.bar_label(ax.containers[0],fmt='%.3f',padding=3,fontsize=9);ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(F/'Figure_1.png',dpi=300);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.6,3.8));
for v,lab,style in [(x.old_gap,'Fixed library + subset envelope','--'),(x.combined_gap,'Three-step prefix + delayed revelation',':'),(x.certified_gap,'Enriched library + hybrid certificate','-')]:
 v=np.sort(np.maximum(0,v)*100);ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=lab,ls=style,lw=1.8)
ax.set_xlabel('Certified optimality gap (percentage points)');ax.set_ylabel('Fraction of 128 contexts');ax.legend(fontsize=8,loc='lower right');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(F/'Figure_2.png',dpi=300);plt.close(fig)
z=pd.read_csv(R/'stress_subset.csv').mean(numeric_only=True);groups=['train','interior','expanded','beta_ci'];names=['Original six','Interior grid','Expanded grid','Price coefficient CI'];fig,ax=plt.subplots(figsize=(7,3.7));X=np.arange(4);w=.25
for j,(key,label,col) in enumerate([('nominal_mid','Central nominal','#aaa'),('mixture','Narrow ambiguity set','#264b63'),('wide_mixture','Wide ambiguity set','#b07349')]):ax.bar(X+(j-1)*w,[z[g+'_'+key]*100 for g in groups],w,label=label,color=col)
ax.set_xticks(X,names);ax.set_ylabel('Mean worst-case relative regret (%)');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(F/'Figure_3.png',dpi=300);plt.close(fig)
print(json.dumps(summary,indent=2))
