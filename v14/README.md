# Booking labels or traffic counts? Choosing measurements under capacity constraints

The model experiment directly optimizes the smallest assured improvement over equal spending across two benchmark groups. A separate rolling-origin hotel replay compares traffic windows with booking-linked labels on the same future menus. The repository holds software, normalized policy loss matrices and aggregate results. The historical Expedia competition ZIP and search-level records must be obtained from the original provider.

## Reproduce the paper

Use Python 3.12 with the versions in `v14/requirements.txt`. From the repository root:

```sh
python -m pip install -r v14/requirements.txt
mkdir -p check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python v14/assurance.py --workers 4 --out check/assurance_grids.csv
python v14/prepare_replay.py --archive /path/to/train.zip --out check/menus.parquet
python v14/booking_replay.py --menus check/menus.parquet --out check/replay_weeks.csv
python v14/report.py --out check/tables
```

The report command reads the frozen rows by default. To generate exhibits from a fresh run, append `--assurance check/assurance_grids.csv --replay check/replay_weeks.csv`. The table and figure command alone reproduces the manuscript exhibits without the original microdata. The paired-week interval seed is 815. Fold sampling uses 2173 plus the zero-based fold index. Archive eligibility and dates are defined in the extraction and replay scripts. Training contains only days before the current audit. Test weeks do not overlap.

- `policy_losses.npz` contains 284 × 8 × 94 model-normalized losses in the order of `v12/common_grids.csv`. The array contains no shopper records or raw quotes. Generate it again using `--cases results/controlled/study_cases.csv --save-arrays check/losses.npz` in the assurance command after following the v09 fare-grid workflow.
- `assurance_grids.csv` stores a feasible plan’s mean-over-signals risk by group, unconditional on the true group label. Group maxima and unrestricted equal-split lower bounds give the minimum of the two margins. `both` uses margin > 1e-7. Negative values denote unresolved comparisons. Raw margins are fractions (multiply by 100 for percentage points).
- `replay_weeks.csv` contains fold-level summaries, not customer records. Shoppers = 0, 12, 24 corresponds to the 24-record designs. Shoppers = −1 denotes an unupdated historical gate, and −2 denotes first come, first served. Prior strength is 4, 12 or 36. Reported credit is the displayed price of admitted recorded bookings, summed across 168 hours and averaged across audit draws. Offline credit sums the highest Q recorded booking prices in each hour with hindsight.
- The paired bootstrap reuses complete test weeks and describes variation for this archive. Benchmarks include the equal split and two policies needing no new measurements. Replay quotas are imposed. Shopper responses to changes in prices, actual inventory, and live investment returns are unobserved.
- Expedia Personalized Sort: https://www.kaggle.com/competitions/expedia-personalized-sort/data . SHA-256 for the original train.zip: 5e897db57975c6da1f7c1c455b806e9b3a8349362556cd0aeb800b2d639e9efa. Respect source access terms. The remaining calendar days after the last complete test week are excluded.

The two pooled benchmarks for the older objective and its family comparators are archived in `v12/common_grids.csv`. For the full derivation and raw-source reconstruction workflow see `v12/README.md`, `v11/README.md` and `v09/README.md`.
