"""Chronological decision replay with a fixed budget of traffic windows and booking labels."""
import argparse
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

REPS = 64
BUDGET = 24
QUOTAS = np.array([1, 2, 4])
STRENGTHS = [4, 12, 36]
SEED = 2173


def thresholds(lam, rates, shares, prices):
    """Marginal inventory values before a possible exposure in each remaining minute."""
    assert (lam >= 0).all() and (lam < 60).all()
    value = np.zeros((len(lam), QUOTAS.max() + 1))
    out = np.zeros((61, *value.shape))
    for minutes in range(1, 61):
        marginal = np.diff(value, axis=1)
        out[minutes, :, 1:] = marginal
        incremental = np.maximum(prices[None, None, :] - marginal[:, :, None], 0)
        value[:, 1:] += ((lam / 60)[:, None] *
                         (incremental * (rates * shares)[:, None, :]).sum(axis=2))
    return out


def evaluate(test, band, prices, cut):
    """Compute realized credit for every fitted policy on identical held-out menus."""
    dim = cut.shape[1]
    result = np.zeros((dim, len(QUOTAS)))
    sales = np.zeros_like(result)
    rows = np.arange(dim)[:, None]
    last = -1
    for hour, minute, y, credit, b in zip(test.hour, test.minute, test.booked, test.credit, band):
        if hour != last:
            capacity = np.tile(QUOTAS, (dim, 1))
            last = hour
        accept = (capacity > 0) & (prices[b] >= cut[60 - minute, rows, capacity])
        if y:
            result += accept * credit
            sales += accept
            capacity -= accept
    return result, sales


def run(path, out):
    db = duckdb.connect()
    menus = db.execute("SELECT * FROM read_parquet(?) ORDER BY event_time,srch_id",
                       [str(path)]).df()
    assert menus.srch_id.is_unique and menus.booked.isin([0, 1]).all()
    assert ((menus.booked == 0) == (menus.credit == 0)).all()
    first = menus.event_time.min().normalize()
    t = (menus.event_time - first).dt.total_seconds().to_numpy()
    menus['day'] = (t // 86400).astype(int)
    menus['hour'] = (t // 3600).astype(int)
    menus['minute'] = (t // 60 % 60).astype(int)
    menus['quarter'] = (t // 900).astype(int)
    summaries = []
    for fold, start in enumerate(range(56, int(menus.day.max()) + 2 - 13, 7)):
        history = menus[menus.day < start]
        audit = menus[menus.day.between(start, start + 6)]
        test = menus[menus.day.between(start + 7, start + 13)]
        assert len(audit) >= BUDGET and test.day.max() == start + 13
        edges = np.quantile(history.menu_price, [.25, .5, .75])
        def bands(df):
            return np.searchsorted(edges, df.menu_price.to_numpy(), side='right')
        h, a, b = bands(history), bands(audit), bands(test)
        counts = np.bincount(h, minlength=4)
        bookings = np.bincount(h, history.booked, minlength=4)
        rates = bookings / counts
        shares = counts / counts.sum()
        prices = np.bincount(h, history.credit, minlength=4) / bookings
        hist_lambda = len(history) / (24 * start)
        qcounts = np.bincount(audit.quarter - 96 * start, minlength=7 * 96)
        assert len(qcounts) == 672 and qcounts.sum() == len(audit)
        rng = np.random.default_rng(SEED + fold)
        sample = np.stack([rng.choice(len(audit), BUDGET, replace=False) for _ in range(REPS)])
        slots = np.stack([rng.choice(len(qcounts), BUDGET, replace=False) for _ in range(REPS)])
        configurations = [(0, -1, 1)]
        intensities = [np.array([hist_lambda])]
        probabilities = [rates[None, :]]
        for k in STRENGTHS:
            for n in (0, 12, 24):
                idx = sample[:, :n]
                masks = a[idx, None] == np.arange(4)[None, None, :]
                booked = (masks * audit.booked.to_numpy()[idx, None]).sum(axis=1)
                probabilities.append((k * rates + booked) / (k + masks.sum(axis=1)))
                nt = BUDGET - n
                intensities.append((k * hist_lambda + 4 * qcounts[slots[:, :nt]].sum(axis=1)) / (k + nt))
                configurations.append((k, n, REPS))
        cut = thresholds(np.concatenate(intensities), np.vstack(probabilities), shares, prices)
        earned, sold = evaluate(test, b, prices, cut)
        offset = 0
        # First come, first served uses no model or new records.
        fc_credit, fc_sold = evaluate(test, b, prices, np.zeros((61,1,QUOTAS.max()+1)))
        earned = np.vstack([earned,fc_credit])
        sold = np.vstack([sold,fc_sold])
        configurations.append((0,-2,1))
        offline = [test.groupby('hour').credit.apply(lambda v: v.nlargest(q).sum()).sum()
                   for q in QUOTAS]
        assert np.all(earned <= np.array(offline) + 1e-7)
        assert np.all(sold <= 168 * QUOTAS)
        for k, n, reps in configurations:
            for j, q in enumerate(QUOTAS):
                earned_rep = earned[offset:offset+reps, j]
                summaries.append(dict(fold=fold+1, test_start=(first+pd.Timedelta(days=start+7)).date(),
                    quota=q, prior_strength=k, shoppers=n, repetitions=reps, test_menus=len(test),
                    test_bookings=int(test.booked.sum()), audit_menus=len(audit), hours=168,
                    credit=earned_rep.mean(), sold=sold[offset:offset+reps,j].mean(),
                    offline_credit=offline[j], mc_sd=earned_rep.std()))
            offset += reps
        assert offset == earned.shape[0]
    pd.DataFrame(summaries).to_csv(out, index=False, float_format='%.10g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--menus', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.menus, args.out)
