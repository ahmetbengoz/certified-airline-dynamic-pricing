from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent/'results_full';d=pd.read_csv(P/'all_cases.csv');labels=['Nominal','Rectangular robust','Average kernel','Best deterministic','Fixed mixture','Adaptive mixture'];cols=['nominal_worst_regret','rectangular_worst_regret','average_kernel_worst_regret','best_library_deterministic','mixture_upper','adaptive_upper'];fig,ax=plt.subplots(figsize=(7.1,3.8));v=d[cols].mean()*100;ax.barh(labels[::-1],v.values[::-1],color=['#173f5f']+['#7c93a2']*5);ax.set_xlabel('Mean worst-case relative regret (%)');ax.set_xlim(0,5.9);ax.spines[['right','top']].set_visible(False)
for i,x in enumerate(v.values[::-1]):ax.text(x+.08,i,f'{x:.2f}%',va='center',fontsize=9)
fig.tight_layout();fig.savefig(P/'figure_regret.png',dpi=220);plt.close(fig)
fig,ax=plt.subplots(figsize=(5.4,4.5));x=d.combined_lower*100;y=d.adaptive_upper*100;mx=max(x.max(),y.max())+.3;ax.plot([0,mx],[0,mx],linestyle='--',color='0.5',label='Exact certificate');ax.scatter(x,y,s=14,alpha=.55,color='#173f5f');ax.set(xlabel='Certified lower bound (%)',ylabel='Feasible adaptive upper bound (%)',xlim=(-.2,mx),ylim=(-.2,mx));ax.spines[['right','top']].set_visible(False);ax.legend(frameon=False,loc='upper left');fig.tight_layout();fig.savefig(P/'figure_certificate.png',dpi=220);plt.close(fig)
