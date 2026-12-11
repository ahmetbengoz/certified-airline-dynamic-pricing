"""One measurement allocation and one signal-contingent policy for two conversion benchmarks."""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'v11'))
from incidence import FAMILIES, Game, Hybrid, full_likelihood, solve_signals
from refine import one_step
from verify_design import direct

BUDGET = 24
EQUAL = BUDGET // 2
RATES = FAMILIES['itinerary'] + FAMILIES['login']
MODELS = np.array(list(product(RATES, (0.4, 0.8))))
LIKELIHOODS = [full_likelihood(MODELS, (n, BUDGET - n)) for n in range(BUDGET + 1)]
MARGIN = 1e-7

def make_game(row, pairs):
    return Game(json.loads(row['grid']), float(row['anchor']), 150 / float(row['anchor']),
                T=8, cap=(2, 2), models=[(p, 0.4) for p, _ in pairs], arrival=pairs[:, 1])

def equal_family_lower(row, start):
    group = slice(start, start + 4)
    game = make_game(row, MODELS[group])
    hybrid = Hybrid(game)
    f = LIKELIHOODS[EQUAL][group]
    plan = solve_signals(game.base, f)
    no_signal = solve_signals(game.base, np.ones((4, 1)))
    overlap = f.min(axis=0).sum() * max(hybrid.bound(q, 1) for q in no_signal['priors'])
    lower = max(overlap, *(one_step(hybrid, (f * q[:, None]).T).sum()
                           for q in np.unique(plan['priors'], axis=0)))
    assert lower <= plan['upper'] + 1e-8
    return lower

def evaluate(task):
    index, row, check_lp = task
    game = make_game(row, MODELS)
    plans = [solve_signals(game.base, f) for f in LIKELIHOODS]
    n = min(range(BUDGET + 1), key=lambda k: (plans[k]['upper'], k))
    selected, even = plans[n], plans[EQUAL]
    gaps = max(p['restricted_gap'] for p in plans)
    assert gaps < 1.1e-8, gaps
    model_risk = selected['row_risk']
    assert np.isclose(model_risk.max(), selected['upper'], atol=1e-8, rtol=0)
    hybrid = Hybrid(game)
    # Both full-family priors and family-restricted lower bounds are valid
    # against an equal split that must cover the entire union.
    priors = np.unique(np.stack([np.full(len(MODELS), 1 / len(MODELS)),
                                 even['priors'][-1]]), axis=0)
    joint_lower = max(one_step(hybrid, (LIKELIHOODS[EQUAL] * q[:, None]).T).sum()
                      for q in priors)
    family_lower = [equal_family_lower(row, start) for start in (0, 4)]
    equal_lower = max(joint_lower, *family_lower)
    assert equal_lower <= even['upper'] + 1e-8
    feasible = float(model_risk.max())
    family_risks = [float(part.max()) for part in np.split(model_risk, 2)]
    error = ''
    if check_lp:
        error = max(abs(direct(game.base, LIKELIHOODS[k], np.zeros(len(MODELS)))
                        - plans[k]['upper']) for k in {n, EQUAL})
        assert error < 1e-7, error
    return dict(grid=index, source=row['source'], shoppers=n, upper=feasible,
                equal_upper=even['upper'], equal_lower=equal_lower,
                itinerary_risk=family_risks[0], login_risk=family_risks[1],
                itinerary_equal_lower=family_lower[0], login_equal_lower=family_lower[1],
                strict_union=int(equal_lower - feasible > MARGIN),
                strict_both=int(all(b - u > MARGIN for b, u in zip(family_lower, family_risks))),
                max_library_gap=gaps, direct_lp_error=error)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with args.cases.open() as f:
        cases = sorted(csv.DictReader(f), key=lambda r: (r['source'], r['key']))
    assert len(cases) == len({(r['source'], r['key']) for r in cases}) == 284
    sources = [r['source'] for r in cases]
    first = {sources.index(source) + 1 for source in set(sources)}
    tasks = [(i, row, i in first) for i, row in enumerate(cases, 1)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(evaluate, tasks))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)

if __name__ == '__main__':
    main()
