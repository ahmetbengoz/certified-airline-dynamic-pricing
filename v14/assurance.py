"""Optimize the minimum certified margin across benchmark families, with one common policy."""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'v12'))
from common_plan import make_game, MODELS, LIKELIHOODS, MARGIN, solve_signals, direct


def records(path):
    with open(path, newline='') as stream:
        return list(csv.DictReader(stream))


def evaluate(pair):
    base, row = pair
    bounds = np.repeat([float(row[k + '_equal_lower']) for k in ('itinerary','login')], 4)
    # A common nonnegative shift preserves all optimal plans and keeps the solver lower bound valid.
    shift = bounds.max() - bounds
    sols = [solve_signals(base, f, cost=shift) for f in LIKELIHOODS]
    n = min(range(25), key=lambda k: (sols[k]['upper'], k))
    sol = sols[n]
    risk = sol['row_risk'] - shift
    margin = float(min(bounds - risk))
    old = min(float(row[k+'_equal_lower'])-float(row[k+'_risk']) for k in ('itinerary','login'))
    gap = max(s['restricted_gap'] for s in sols)
    assert margin >= old - 5e-8 and gap < 6e-8
    error = ''
    if int(row['grid']) in (1,143):
        error = abs(direct(base, LIKELIHOODS[n],shift) - sol['upper'])
        assert error < 1e-7
    return dict(grid=row['grid'],source=row['source'],shoppers=n,margin=margin,
                old_margin=old,itinerary_risk=max(risk[:4]),login_risk=max(risk[4:]),
                itinerary_lower=bounds[0],login_lower=bounds[-1],union_strict=row['strict_union'],
                both=int(margin>MARGIN),max_lp_gap=gap,direct_error=error)

if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases',help='Optional original identified grid file for reconstructing the payoff matrices')
    ap.add_argument('--save-arrays',help='Save reconstructed normalized policy payoffs')
    ap.add_argument('--arrays',default=str(Path(__file__).with_name('policy_losses.npz')))
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--out',required=True)
    a=ap.parse_args()
    rows = records(ROOT/'v12/common_grids.csv')
    if a.cases:
        cases = sorted(records(a.cases),key=lambda r:(r['source'],r['key']))
        assert len(cases)==len(rows)==len({(r['source'],r['key']) for r in cases})==284
        assert all(c['source']==r['source'] and int(r['grid'])==i
                   for i,(c,r) in enumerate(zip(cases,rows),1))
        matrices = np.stack([make_game(c,MODELS).base for c in cases])
        if a.save_arrays:
            np.savez_compressed(a.save_arrays, losses=matrices)
    else:
        with np.load(a.arrays, allow_pickle=False) as archive:
            matrices = archive['losses']
    assert matrices.shape == (len(rows),8,94)
    with ProcessPoolExecutor(a.workers) as pool, open(a.out,'w',newline='') as f:
        for i,row in enumerate(pool.map(evaluate,zip(matrices,rows))):
            if i==0:
                w=csv.DictWriter(f,fieldnames=row);w.writeheader()
            w.writerow(row);f.flush()
