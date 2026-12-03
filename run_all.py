from pathlib import Path
import subprocess,sys,argparse,os
P=Path(__file__).parent
p=argparse.ArgumentParser();p.add_argument('--survey',type=Path,required=True);p.add_argument('--prices',type=Path,required=True);a=p.parse_args()
env={**os.environ,'OPENBLAS_NUM_THREADS':'1'}
def run(script,*args):subprocess.run([sys.executable,str(P/script),*map(str,args)],cwd=P,env=env,check=True)
for i,(lo,hi) in enumerate([(0,80),(80,160),(160,244)],1):run('pilot.py','--survey',a.survey.resolve(),'--prices',a.prices.resolve(),'--start',lo,'--stop',hi,'--out',P/f'part{i}')
run('combine.py');run('sensitivity.py')
for lo,hi in [(0,60),(60,120),(120,180),(180,244)]:run('adaptive.py','--start',lo,'--stop',hi)
run('certificate.py');run('combine.py');run('plot_results.py')
