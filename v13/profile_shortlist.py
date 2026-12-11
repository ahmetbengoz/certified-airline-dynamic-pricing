"""Reproduce the fare-grid profile and the minimum-improvement screen in Section 6.3."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median, quantiles


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def extract_features(cases):
    # The common-plan solver numbers grids after sorting their archive and key.
    ordered = sorted(cases, key=lambda row: (row["source"], row["key"]))
    assert len({(r["source"], r["key"]) for r in ordered}) == len(ordered)
    features = []
    for grid, row in enumerate(ordered, 1):
        prices = json.loads(row["grid"])
        span = (max(prices) - min(prices)) / float(row["anchor"])
        features.append(dict(grid=grid, source=row["source"], span=span, levels=len(set(prices))))
    return features


def profile(common, features):
    def key(row):
        return row["source"], int(row["grid"])
    inputs = {key(r): r for r in features}
    assert len(inputs) == len(features) == len(common) == len({key(r) for r in common}) == 284
    assert inputs.keys() == {key(r) for r in common}
    rows = []
    for r in common:
        margin = 100 * (float(r["equal_lower"]) - float(r["upper"]))
        passes = margin > 0.00001
        assert passes == bool(int(r["strict_union"]))
        rows.append(dict(source=r["source"], shortlisted=passes, margin=margin,
                         span=float(inputs[key(r)]["span"]), levels=int(inputs[key(r)]["levels"])))
    profiles, counts = [], []
    for source in ["Pooled", *sorted({r["source"] for r in rows})]:
        group = [r for r in rows if source == "Pooled" or r["source"] == source]
        for passes in (True, False):
            subset = [r for r in group if r["shortlisted"] == passes]
            spans = [r["span"] for r in subset]
            q1, _, q3 = quantiles(spans, n=4, method="inclusive")
            profiles.append(dict(source=source, shortlisted=int(passes), grids=len(subset),
                                 four_prices=sum(r["levels"] == 4 for r in subset),
                                 span_q1=q1, span_median=median(spans), span_q3=q3))
        for t in (0.00001, 0.01, 0.05, 0.10):
            counts.append(dict(source=source, threshold_pp=t, grids=len(group),
                               above=sum(r["margin"] > t for r in group)))
    return profiles, counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--common", type=Path, required=True)
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--cases", type=Path)
    inputs.add_argument("--features", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cases:
        features = extract_features(read(args.cases))
        write(args.out / "grid_features.csv", features)
    else:
        features = read(args.features)
    profiles, counts = profile(read(args.common), features)
    write(args.out / "shortlist_profile.csv", profiles)
    write(args.out / "minimum_gain.csv", counts)
