# What fee can a change in demand measurement justify?

Software for comparing a new measurement split to a fixed incumbent, a freely retuned incumbent, and a historical booking forecast. Currency values in the airline exercise are modeled gross fares per two-departure episode. Hotel forecast errors are in recorded gross booking USD per week. No supplier price or realized monetary return is observed.

## Reproduce the exhibits and evaluate a quote

Use Python 3.12. Install the pinned packages from the repository root. For the larger runs set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. The source-build and aggregate paths produce distinct outputs.

```sh
python -m pip install -r v14/requirements.txt
python v16/report.py --out exhibits
python v16/quote.py --fee 0.10 --label-premium 0 --out frozen.csv
python v16/quote.py --fee 0.10 --free-retuning --out retuned.csv
```

The calculator accepts any nonnegative fixed fee and a signed per-record premium, expressed in USD. For n labels its incremental bill is the fixed fee plus (n−12) times the premium. The output supplies the best feasible split, its lower endpoint, the joint upper envelope over all changed splits, a perfect-information ceiling, and the decision for each grid. The lower and upper maximizers can differ. The tolerance for strict comparisons is USD 0.00001. An unresolved grid can retain the incumbent. The retuning switch compares the two separately optimized modelwise guarantees measured from the same frozen policy.

## Recompute from the fare and hotel source archives

Obtain the Airfare Time Machine v3 archive (https://www.kaggle.com/datasets/pooyanayebi/airfare-time-machine-us-flight-prices), the Flight Prices archive (https://www.kaggle.com/datasets/dilwong/flightprices) and the original 2013 Expedia Personalized Sort training ZIP (https://www.kaggle.com/competitions/expedia-personalized-sort/data), subject to their access terms. The 2026 quote ZIP SHA-256 is d38ca0afcc33e224655abe27c805066425efcdfd4164ec37cbd93b130d79c543. The specific 2022 intermediate ZIP used here has SHA-256 a6670fc4b5bd941ec4566bba63daf4862899c962254c82fcca91cda19adb78be. Rebuilt export ZIP metadata may differ. The booking preparation script checks training ZIP SHA-256 5e897db57975c6da1f7c1c455b806e9b3a8349362556cd0aeb800b2d639e9efa. No source-level event file is included.

```sh
python v09/legacy/prepare_sources.py --archive /path/airfare_v3.zip --out local_cases
python v09/legacy/prepare_expedia.py /path/itineraries.csv --output local_export
python v09/legacy/expedia_cases.py --input local_export/EXPEDIA_RESULTS.zip --out local_cases/expedia
python v09/legacy/make_cases.py --out local_cases
python v16/fees.py --cases local_cases/study_cases.csv --study main --out main.csv
python v16/fees.py --cases local_cases/study_cases.csv --study factorial --out factorial.csv
python v16/fees.py --cases local_cases/study_cases.csv --study exact --out exact.csv
python v16/validate.py --cases local_cases/study_cases.csv --out outside.csv
python v16/expanded.py --cases local_cases/study_cases.csv --out expanded.csv
python v16/policy.py --cases local_cases/study_cases.csv --grid 52 --labels 24 --out policy52.json
python v16/prepare_logs.py --archive /path/train.zip --out eligible.parquet
python v16/booking.py --menus eligible.parquet --out booking_weeks.csv
```

Grid numbers index source and case key in sorted order. The requested case file contains source, key, anchor and a JSON fare grid in original dollars. The solver uses the original levels, including four where four distinct quantiles survive. For a structural demonstration using price index units, the archived v15 normalized case file can be used in fees.py. Those indexed outcomes require the original anchor to express in USD and are not the dollar inputs to validate.py, expanded.py or the reported fee table. The publicly archived replication outputs are aggregate model evaluations and forecast scores. The raw traces and contracted costs are not part of this archive.

## Contents and numerical interpretation

- main.csv.gz and factorial.csv.gz contain one row per fixed split and grid/configuration. Labels = 12 represents keeping the design. The value in feasible is the implementable lower fee bound in USD, ceiling is the unrestricted upper bound, and oracle_ceiling the simpler headroom check. library_gap measures only the restricted optimization residual.
- exact.csv gives both endpoints from the unrestricted two-period best-response check on eight grids. Rounding can produce differences below the declared tolerance.
- outside.csv evaluates the two frozen contingent plans in nine additional scenarios. expanded.csv.gz fits the observation-to-policy mapping again on all seventeen laws, retaining the same policy library and the original incumbent. The restricted library ceiling and unrestricted upper bound are separate columns.
- booking_weeks.csv.gz stores per-week forecast scores averaged over 256 audit draws. Dates determine which completed outcomes enter each procurement decision. A booked platform-order search with missing gross value is excluded. No customer-level data are redistributed.
- report.py regenerates figure and exhibit inputs, including fee coverage, per-grid intervals, the factorial and exact checks, weekly choices, and paired block-resampling summaries. policy.py exports count-indexed recommendations plus each entry’s state/time price actions, enabling inspection of the attainable policy.
