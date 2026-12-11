"""Reproduce the common-plan exhibits from anonymous, grid-level outputs."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median

def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def key(row):
    return row['source'], int(row['grid'])

def summarize(common, separate, scores):
    groups = {}
    for family in ('itinerary', 'login'):
        data = [r for r in separate if r['family'] == family]
        assert len(data) == len({key(r) for r in data}) == 284
        groups[family] = {key(r): r for r in data}
    all_keys = {key(r) for r in common}
    assert len(common) == len(all_keys) == 284
    assert all(keys.keys() == all_keys for keys in groups.values())
    overlap = {k for k in all_keys if all(int(g[k]['refined_even']) for g in groups.values())}
    class_overlap = {k for k in all_keys if all(int(g[k]['refined_class']) for g in groups.values())}
    even_upper = {(key(r), r['family']): float(r['even_upper']) for r in scores}
    witness = {key(r) for r in common if any(
        float(r[family + '_risk']) - even_upper[key(r), family] > 1e-7
        for family in groups)}
    for r in common:
        u, bound, even = (float(r[k]) for k in ('upper','equal_lower','equal_upper'))
        parts = [(float(r[k + '_risk']), float(r[k + '_equal_lower'])) for k in ('itinerary','login')]
        assert abs(u - max(a for a, _ in parts)) < 1e-8
        assert bound <= even + 1e-8 and u <= even + 1e-8
        assert (bound - u > 1e-7) == bool(int(r['strict_union']))
        assert all(b-a > 1e-7 for a,b in parts) == bool(int(r['strict_both']))
        assert int(r['strict_both']) <= int(r['strict_union'])
    rows = []
    for source in [*sorted({r['source'] for r in common}), 'Pooled']:
        data = [r for r in common if source == 'Pooled' or r['source'] == source]
        common_strict = [r for r in data if int(r['strict_union'])]
        persistent = {key(r) for r in data if int(r['strict_both'])}
        margins = [100 * (float(r['equal_lower']) - float(r['upper'])) for r in common_strict]
        group_keys = {key(r) for r in data}
        rows.append(dict(source=source, grids=len(data),
                         mean_shoppers=mean(int(r['shoppers']) for r in data),
                         upper_pct=100 * mean(float(r['upper']) for r in data),
                         equal_upper_pct=100 * mean(float(r['equal_upper']) for r in data),
                         strict_union=len(common_strict), strict_both=len(persistent),
                         separate_overlap=len(group_keys & overlap),
                         overlap_union=sum(key(r) in overlap for r in common_strict),
                         overlap_both=len(persistent & overlap),
                         overlap_class=len(group_keys & class_overlap),
                         witness=len(group_keys & witness),
                         union_witness=sum(key(r) in witness for r in common_strict),
                         median_strict_margin_pp=median(margins) if margins else ''))
    return rows

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--common', type=Path, required=True)
    parser.add_argument('--separate', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(read(args.common), read(args.separate), read(args.scores))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
