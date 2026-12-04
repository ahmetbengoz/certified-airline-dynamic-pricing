"""One clean invocation, from source archives through every reported experiment."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--atm-archive',type=Path,required=True)
    p.add_argument('--expedia-export',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    def snapshot():
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(here.glob('*.py'))}
    code_hashes=snapshot()
    (out/'clean_run.json').unlink(missing_ok=True)
    (out/'code_snapshot.json').write_text(json.dumps(code_hashes,indent=2))
    stages=[('prepare_sources.py',['--archive',str(a.atm_archive.resolve()),'--out',str(out)]),
            ('expedia_cases.py',['--input',str(a.expedia_export.resolve()),'--out',str(out/'expedia')]),
            ('make_cases.py',['--out',str(out)]),
            ('verify_math.py',['--out',str(out/'math_verification.json')]),
            ('run_study.py',['--cases',str(out/'study_cases.csv'),'--out',str(out)]),
            ('extended_checks.py',['--cases',str(out/'study_cases.csv'),'--out',str(out)]),
            ('audit_sensitivity.py',['--cases',str(out/'study_cases.csv'),'--out',str(out)]),
            ('summarize.py',['--results',str(out),'--figures',str(out/'figures')]),
            ('summarize_sensitivity.py',['--results',str(out),'--figures',str(out/'figures')])]
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
    records=[]
    for script,args in stages:
        assert snapshot()==code_hashes,'Analysis source changed during reproduction'
        start=time.perf_counter()
        print('Running',script,flush=True)
        result=subprocess.run([sys.executable,str(here/script),*args],env=env,check=True,
                              capture_output=True,text=True)
        assert snapshot()==code_hashes,'Analysis source changed during reproduction'
        (out/(script+'.log')).write_text(result.stdout+result.stderr)
        records.append(dict(stage=script,seconds=time.perf_counter()-start,status='passed'))
    (out/'clean_run.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__':main()
