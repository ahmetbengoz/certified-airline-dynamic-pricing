"""Reproduce the two empirical cohorts, allocation experiments and numerical checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['atm-archive', 'expedia-export', 'hotel-archive', 'out']:
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('Choose an empty output directory for a fresh reproduction.')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    stages = [
        ('legacy/reproduce.py', ['--atm-archive', args.atm_archive.resolve(), '--expedia-export', args.expedia_export.resolve(), '--out', out/'controlled']),
        ('code/prepare_hotel.py', ['--archive', args.hotel_archive.resolve(), '--out', out/'data']),
        ('code/fit_hotel.py', ['--data', out/'data', '--out', out/'empirical']),
        ('code/fit_hotel.py', ['--data', out/'data', '--out', out/'empirical_random', '--random-only']),
        ('code/replay.py', ['--data', out/'data', '--emp', out/'empirical_random', '--out', out/'replay']),
        ('code/verify_design.py', ['--out', out/'checks']),
        ('code/allocation.py', ['--cases', out/'controlled/study_cases.csv', '--data', out/'empirical_random', '--out', out/'design']),
        ('code/seat_proxy.py', ['--archive', args.expedia_export.resolve(), '--out', out/'seat_proxy.json']),
        ('code/exhibits.py', ['--out', out]),
        ('code/expanded_allocation.py', ['--cases', out/'controlled/study_cases.csv','--out',out/'expanded']),
        ('code/report_expanded.py', ['--out',out/'expanded'])]
    records = []
    for i, (script, arguments) in enumerate(stages):
        script_path = root/script
        start = time.perf_counter()
        print(script, flush=True)
        with (out/f'{i+1:02d}.log').open('w') as log:
            subprocess.run([sys.executable, script_path, *arguments], stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        records.append(dict(stage=script, seconds=time.perf_counter()-start, sha256=hashlib.sha256(script_path.read_bytes()).hexdigest()))
    (out/'run.json').write_text(json.dumps(records, indent=2))

if __name__ == '__main__':
    main()
