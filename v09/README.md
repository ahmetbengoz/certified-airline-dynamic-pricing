# Allocating demand audits in inventory-constrained dynamic pricing

Reproduction software, 4 December 2026. Ahmet Bengöz. The code compares fixed pre-selling measurement allocations for small inventory problems under finite demand families. It also evaluates booking labels in a chronological hotel quota replay.

## Evidence

- Two airfare sources provide 142 price grids each. All 284 selected grids enter the budget experiment at four stock–horizon configurations and two cost ratios, giving 43,168 design evaluations. Booking, arrival and physical stock in these pricing experiments are modeled.
- The 2022 flight quote export also permits a paired-day audit of the reported seat-availability field. Increases and decreases in an offer's reported number cannot identify sales and cancellations separately.
- The 2013 hotel archive has 399,344 clicked impressions with recorded outcomes. Primary hotel tests use 114,011 eligible random-ranking impressions. Future test outcomes are held out during fitting and calibration. The one-room, one-night replay uses displayed prices and recorded bookings under an artificial quota. Both the quota and the independence of future menus from the gate are imposed.
- Pertinent limits include selected hotel searches, endogenous prices, designed demand responses to observed fares, sensitivity to omitted models and exponential inventory-state growth. No new field experiment is reported.

## Obtain the inputs

1. Download Airfare Time Machine, version 3, from https://www.kaggle.com/datasets/pooyanayebi/airfare-time-machine-us-flight-prices. The input archive used here has SHA-256 `d38ca0afcc33e224655abe27c805066425efcdfd4164ec37cbd93b130d79c543`.
2. Download Flight Prices from https://www.kaggle.com/datasets/dilwong/flightprices. With the original itineraries CSV or ZIP, run the command below. It writes the study export as `local_export/EXPEDIA_RESULTS.zip`. The specific previously prepared export used in the reported workflow has SHA-256 `a6670fc4b5bd941ec4566bba63daf4862899c962254c82fcca91cda19adb78be`. The regenerated ZIP may have different metadata. Extraction and row reconciliation are documented in the scripts. A fresh extraction of the upstream 82-million-row original was not part of this verification.
3. Download the original `train.zip` from the 2013 Expedia personalized-sort competition at https://www.kaggle.com/competitions/expedia-personalized-sort/data. Archive SHA-256 `5e897db57975c6da1f7c1c455b806e9b3a8349362556cd0aeb800b2d639e9efa`. The single `train.csv` contains 9,917,530 property rows. The later Expedia destinations/booking prediction competition is a different dataset. The providers' account and use conditions apply.

```bash
python -m pip install -r requirements.txt
python legacy/prepare_expedia.py /path/itineraries.csv --output local_export
python code/reproduce_all.py --atm-archive /path/airfare_v3.zip \
  --expedia-export local_export/EXPEDIA_RESULTS.zip \
  --hotel-archive /path/train.zip --out results
```

If the study export is already available, the second command can be skipped. Use an empty results directory and allow several GB for the extracted inputs and intermediate files. The executed environment used Python 3.12.16 and open-source HiGHS through SciPy. Timing will depend on hardware. The wrapper sets BLAS and OMP thread counts to one.

## File map

| Path | Purpose |
| --- | --- |
| `legacy/` | Complete two-source experiments, stock checks in the independent utility simulator, policy enumeration, model-separation checks, audit floors and supplemental figures |
| `code/prepare_hotel.py`, `fit_hotel.py` | Read the entire archive, preserve complete impressions and fit descriptive choice and booking models in chronological order |
| `code/replay.py` | Compute and evaluate booking-quota gates on the same recorded test searches |
| `code/audit_design.py`, `allocation.py` | Bound full-signal games with rectangle likelihood envelopes, compare frontier allocations, reevaluate fitted plans under other models |
| `code/verify_design.py` | Independent direct signal LPs, singleton checks and pointwise envelope checks |
| `code/seat_proxy.py` | Match adjacent search dates by route, carrier and schedule and tabulate offer-availability changes |
| `code/exhibits.py` | Main figures and tables of means |
| `aggregates/` | Published-source audits, aggregate reference results and run receipts |

The eleven-stage workflow regenerates the core experiments, the pooled frontier and its source-specific comparisons. Main Table 1 and Supplement Tables S7–S8 use `expanded/allocation_summary.csv` and `expanded/stress_summary.csv`. The updated main Figure 1 is in `expanded/Allocation.pdf`; Figure 2 and its intervals use the chronological hotel replay. The `figures/` directory retains the core benchmark graphics. `aggregates/allocation_means.csv` and `aggregates/outside_family.csv` refer only to the 12-grid benchmark. The nine-stage run receipt in `aggregates/run.json` documents the shared baseline stages. The expanded run is documented separately in `aggregates/expanded_checks.json`.

A strict improvement requires the classification design’s global lower bound to exceed the attainable pricing loss by more than 0.00001 percentage points. At equal unit costs, two seats and eight selling opportunities, this happens on 253 of 284 grids. At two seats, sixteen opportunities and double shopper cost, it happens on four. Under nine omitted models the mean ranking reverses in both archives. CSV regret values are fractions. Multiply by 100 for percentages.

For independent verification without raw files run:

```bash
python legacy/verify_math.py --out verify_math.json
python code/verify_design.py --out verify_design.json
```

The archive contains original code and aggregate statistics. Raw inputs, extracted physical or offer records, query-level predictions and provider-derived fare grids are excluded. Results are evaluated in double precision, without interval arithmetic. The repository has no journal acceptance or publication DOI associated with this manuscript.
