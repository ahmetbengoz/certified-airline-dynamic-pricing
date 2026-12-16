# Buying new measurements or improving the current rule? Bounding the fee for a change in demand data

Version 0.17.0. All fee bounds refer to a single modeled two-departure selling episode. The hotel study measures errors on a selected log of recorded bookings. It has a separate objective and carries no airline fee interpretation.

## Use the calculator or regenerate the paper

From the repository or reviewer archive root with Python 3.12:

```sh
python -m pip install -r v14/requirements.txt
python v17/exhibits.py --out exhibits
python v17/contract.py --fee 0.10 --margin 1 --premium 0 --retune-cost 0 --out base.csv
python v17/contract.py --input v17/wide.csv.gz --fee 0.10 --out expanded.csv
```

margin is a uniform fraction of fare retained. premium is the signed label-minus-traffic marginal record cost. retune-cost is the incremental cost of improving the existing rule, in USD per episode. Leaving the rule unchanged is always available. Use --frozen only to disallow retuning. Outputs report fee bounds, the best feasible count, the retained alternative’s bounds, and an above/below/undecided decision at tolerance USD 0.00001. The 17-law results use additional refinement wherever needed for the primary ten-cent screen. Bounds remain valid at other fees and tariffs but can be loose there. Activities with nonlinear margins, inventory interference or cross-episode information sharing need a new model.

## Rebuild or export an operating plan

Use the input URLs, hashes and source-preparation commands in v16/README.md to create local_cases/study_cases.csv and eligible.parquet. The original source archives are subject to their providers’ access conditions. Use one BLAS thread per worker for the model solves. The v16 code and aggregate inputs are preserved so changes to the numerical bounds can be isolated.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python v17/refine_fees.py --cases local_cases/study_cases.csv --out narrow.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python v17/wide.py --cases local_cases/study_cases.csv --out wide.csv
OPENBLAS_NUM_THREADS=1 python v17/test_transfer.py --cases local_cases/study_cases.csv --out transfer.csv
OPENBLAS_NUM_THREADS=1 python v17/check.py --cases local_cases/study_cases.csv --out checks.csv
python v17/booking_windows.py --menus eligible.parquet --out scores.csv.gz
python v17/historical_choices.py --scores scores.csv.gz --out forecast
python v17/export_plan.py --cases local_cases/study_cases.csv --grid 52 --out plan.json
python v17/export_plan.py --wide --cases local_cases/study_cases.csv --grid 227 --out wide_plan.json
```

The latter pipeline stages default to the archived aggregate inputs under v16 and v17. To run with regenerated intermediate values in an isolated copy, replace v17/bounds.csv.gz with the compressed narrow.csv, v17/wide.csv.gz with compressed wide.csv, v17/transfer.csv with the new transfer.csv, and v17/hotel_scores.csv.gz with scores.csv.gz before generating exhibits. The archived CSV files contain only aggregate scores or policy evaluations. No raw traveler records or source-level fare traces are redistributed.

## Read the exported rule

For each policy draw a rule once using its mixture weight. For n labels and m traffic windows the observed count-pair index is label successes times (m+1) plus traffic successes. An entry specifies one pricing policy for all counts; entries selects a policy by count. For a first/after rule, first gives the action index by count. After observing the first period, after chooses the continuation policy by count and event (no sale, first departure sale, second departure sale). The chosen entry, remaining periods and stock state identify a price-vector index. The frozen policy uses 12/12 observations. The export validates modelwise gains by independent forward evaluation. Gross monetary gains are provided before unit-price differences or retuning costs.

## Archived checks

- bounds.csv.gz and wide.csv.gz each contain all 7,100 grid-allocation combinations; labels=12 is the incumbent design. The two endpoints need not share an optimizer.
- transfer.csv reports fitted and omitted-model minima for the 284 selected eight-law policies and implementable retuning alternatives. The stress probability in the contamination curve is a sensitivity parameter.
- checks.csv compares three nested interpolation meshes with unrestricted two-period games. Positive gains and exclusions use a tolerance larger than the restricted solver gaps.
- hotel_scores.csv.gz contains dated, draw-averaged candidate forecast scores. The decision experiment reconstructs selections strictly from weeks finished before the purchase date. The reported resampling ranges are descriptive across 16 shared target weeks.

For the matched budget sensitivity, run python v17/budget.py --cases local_cases/study_cases.csv --out budget.csv. The twelve grid ranks are fixed before comparison. The retained share is half the budget at each of 12, 24 and 48 records. Dollar margins in budget.csv refer to changed versus retained splits at that same total. This comparison does not value increasing the total record budget. The factorial inventory/horizon results cited in the appendix are reproducible using the v16 factorial pipeline.
