"""Reproduce the two comparator counts and the policy sensitivity in Section 6."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

METHODS = ('pricing', 'equal_spend', 'identification')
TOL = 1e-7  # Relative revenue units, equal to 0.00001 percentage points.

def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as source:
        return list(csv.DictReader(source))

def save(path, rows):
    with path.open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def extract(directory):
    def focal(row):
        return (row['cap'], row['T'], row['shopper_cost']) == ('2', '8', '1')
    frontiers = defaultdict(dict)
    for row in read_rows(directory / 'frontier.csv'):
        if focal(row):
            key = row['source'], row['context']
            frontiers[key][int(row['shopper'])] = row
    stress = {(r['source'], r['context'], r['method']): r
              for r in read_rows(directory / 'stress.csv')}
    selected = {(r['source'], r['context']): r
                for r in read_rows(directory / 'selected.csv') if focal(r)}
    assert len(frontiers) == len(selected) == 284 and len(stress) == 852
    records = []
    for index, key in enumerate(sorted(frontiers), 1):
        choices = frontiers[key]
        assert set(choices) == set(range(25))
        pick = min(choices, key=lambda n: (float(choices[n]['upper']), n))
        classify = min(choices, key=lambda n: (float(choices[n]['class_error']), n))
        reference = selected[key]
        assert pick == int(reference['shopper']) and classify == int(reference['id_shopper']) == 10
        for method, n in zip(METHODS, (pick, 12, classify)):
            rule = choices[n]
            frozen = stress[(*key, method)]
            upper = float(rule['upper'])
            assert abs(upper - float(frozen['fitted'])) < 1e-10
            assert float(rule['lower']) <= upper + 1e-8
            records.append(dict(archive=key[0], grid=index, method=method, shoppers=n,
                                lower=rule['lower'], fitted=rule['upper'],
                                stress=frozen['outside_worst']))
    return records

def crossing(left, right):
    inside_gain = right[0] - left[0]
    outside_loss = left[1] - right[1]
    assert inside_gain > 0 and outside_loss > 0
    return inside_gain / (inside_gain + outside_loss)

def summarize(rows, label):
    by_grid = defaultdict(dict)
    for r in rows:
        key = r['archive'], r['grid']
        assert r['method'] not in by_grid[key]
        by_grid[key][r['method']] = r
    assert all(set(g) == set(METHODS) for g in by_grid.values())
    endpoints = {m: tuple(mean(float(g[m][field]) for g in by_grid.values())
                          for field in ('fitted','stress')) for m in METHODS}
    pricing, equal, classification = (endpoints[m] for m in METHODS)
    left = crossing(pricing, equal)
    right = crossing(equal, classification)
    assert left < crossing(pricing, classification) < right
    def strict(method):
        return sum(float(g[method]['lower']) - float(g['pricing']['fitted']) > TOL
                   for g in by_grid.values())
    summary = dict(archive=label, grids=len(by_grid), strict_vs_class=strict('identification'),
                   strict_vs_equal=strict('equal_spend'), pricing_equal_cross=left,
                   equal_class_cross=right)
    return summary, endpoints

def figure(endpoints, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(6.3, 3.25), layout='constrained')
    xs = [x/100 for x in range(101)]
    base = endpoints['equal_spend']
    styles = [('pricing','Pricing-based allocation','#004c71','-'),
              ('equal_spend','Equal spending','#555555','--'),
              ('identification','Classification-based allocation','#a14318','-.')]
    for m,label,color,line in styles:
        y0, y1 = [100*(a-b) for a,b in zip(endpoints[m],base)]
        ax.plot(xs, [(1-x)*y0+x*y1 for x in xs], label=label, color=color, ls=line, lw=2)
    for w in [crossing(endpoints['pricing'],base),crossing(base,endpoints['identification'])]:
        ax.axvline(w, color='#999999', lw=.8, ls=':', zorder=0)
        ax.plot(w,0,'o',color='#333333',ms=4)
        ax.annotate(f'{w:.1%}',(w,0),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=8,
                    bbox=dict(fc='white',ec='none',pad=.3))
    ax.set_xlim(0,1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel('Weight assigned to the nine-model stress test')
    ax.set_ylabel('Loss above equal spending\n(percentage points)')
    ax.spines[['right','top']].set_visible(False)
    ax.legend(loc='upper left', frameon=False, fontsize=8)
    fig.savefig(out/'Figure_2.pdf', metadata={'Author':'','Creator':'Matplotlib'})
    fig.savefig(out/'Figure_2.png',dpi=420)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--expanded', type=Path, help='Directory containing frontier, selected and stress CSVs')
    source.add_argument('--scores', type=Path, help='Supplied anonymous decision_scores.csv')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plot', action='store_true', help='Also create Figure 2 (requires Matplotlib)')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = extract(args.expanded) if args.expanded else read_rows(args.scores)
    if args.expanded:
        save(args.out/'decision_scores.csv', rows)
    summaries = []
    for source_name in sorted({r['archive'] for r in rows}):
        summary, _ = summarize([r for r in rows if r['archive'] == source_name], source_name)
        summaries.append(summary)
    pooled, endpoints = summarize(rows, 'Pooled')
    save(args.out/'design_comparison.csv', [*summaries, pooled])
    if args.plot:
        figure(endpoints, args.out)

if __name__ == '__main__':
    main()
