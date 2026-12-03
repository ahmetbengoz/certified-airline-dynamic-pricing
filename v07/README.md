# Demand audits in dynamic pricing within finite model families

Reproduction package v0.7.0 (3 December 2026), accompanying the research manuscript
“Demand audits in dynamic pricing: regret bounds within finite model families.” Author: Ahmet Bengöz. Target journal: European Journal of
Operational Research. No acceptance, publication or repository DOI is claimed.

## Evidence and scope

- 142 observed-price grids from Airfare Time Machine v3 (2026) and 142 independently
  selected grids from the supplied 2022 Expedia export, at three designed price
  sensitivities: 852 controlled pricing instances.
- Purchase incidence, arrivals, audit exposures and remaining inventory are
  controlled experimental inputs. They are **not observed airline bookings,
  nonpurchases or inventory paths**. The six-model family is a designed factorial
  family, not an empirically estimated identified set or confidence region.
- Global lower bounds cover every nonanticipative history-dependent selling
  policy in the specified finite problem. Library-restricted LP dual bounds are
  labeled separately. Feasible mixed-policy upper bounds are directly evaluated.
- The pre-selling audit does not use up selling seats, selling time or included
  revenue. Its benefit is gross information value; experiment costs are omitted.
- The code uses a small independent utility/Gumbel simulator, not the MIT PODS
  software. Full-network scalability and continuous adaptive minimax optimality
  are not established.

## Inputs

1. Airfare Time Machine, version 3:
   https://www.kaggle.com/datasets/pooyanayebi/airfare-time-machine-us-flight-prices
   Archive SHA-256:
   `d38ca0afcc33e224655abe27c805066425efcdfd4164ec37cbd93b130d79c543`.
   Source reuse terms apply; the released complete quote file is scanned.
2. `EXPEDIA_RESULTS.zip`, the deterministic export from the dilwong Flight Prices
   compilation: https://www.kaggle.com/datasets/dilwong/flightprices.
   Export SHA-256:
   `a6670fc4b5bd941ec4566bba63daf4862899c962254c82fcca91cda19adb78be`.
   If starting with the raw download, run `code/prepare_expedia.py` locally.
   The export and raw data are not included. The present clean workflow audits the
   export rather than rescanning the original 82-million-row compressed archive.

Raw third-party files, source-derived case price grids, individual numerical
case outputs, private policy records and the unpublished manuscript are excluded
from this public package. Aggregate results and extraction code are included.
Do not treat `seatsRemaining`, quote disappearance, passengers per seat or ticket
market shares as observed shopper conversion.

## Reproduce

Python 3.12 was used; exact executed versions are in `environment.json` and pinned
in `requirements.txt`. No paid solver is required.

```bash
python -m pip install -r requirements.txt
python code/verify_math.py
python code/reproduce.py --atm-archive /path/airfare_v3.zip \
  --expedia-export /path/EXPEDIA_RESULTS.zip --out /path/clean_results
```

The second command is self-contained and enumerates 729 complete history policies
in each of three examples, compares exact signal-plan LPs with column generation,
checks model-invariant/perfect signals, prefix monotonicity and support-aware
zero-regret counterexamples. The last command requires the two third-party inputs
and runs every stage from input audit through final figures. It stops on a failed
assertion. `clean_run.json` records the successful complete workflow.
`code_snapshot.json` records all analysis-source SHA-256 hashes, which must remain
unchanged throughout the complete invocation.

### Program map

| File | Purpose |
|---|---|
| `prepare_sources.py` | Complete 2026 quote-file audit and fixed-window price grids |
| `prepare_expedia.py`, `expedia_cases.py` | Raw-local extraction and independent export reconciliation |
| `make_cases.py` | Current deterministic two-source sample |
| `game_core.py` | Exact finite-model inventory DP, feasible libraries and prefix responses |
| `hybrid_core.py`, `support_zero.py` | Global residual bounds and support recursion |
| `incidence_audit.py` | Audit likelihoods, signal-plan game and finite-family screening adapter |
| `run_study.py` | Primary, adaptive and audit comparisons |
| `extended_checks.py` | Calibration, misspecification, scale and independent Gumbel replay |
| `verify_math.py` | Independent exhaustive policies, direct signal LPs and class-policy checks |
| `audit_sensitivity.py` | Close-model, known-arrival and uncertain-arrival audit experiments |
| `summarize.py`, `summarize_sensitivity.py` | Manuscript aggregates and five figures |
| `reproduce.py` | One-invocation complete workflow |

## Deterministic design

The 2026 grid uses only nonstop prices 35–90 days before July–September 2026
departures. Eligible flights have 35 dates and three distinct prices; one context
per route/month is selected before optimization. Maximum-overlap flight pairs and
nearest-observation 0.10/0.35/0.65/0.90 quantiles are used. Eight selected contexts
fail quantile-grid diversity and are excluded without replacement. The 2022
selection has different overlap/windows and is a source-sensitivity design, not a
prospective revenue backtest. Exact hashes and salts are in the code and audits.

Arrival probability is 0.8; initial seats are (2,2); horizon is eight opportunities.
Models are c in {0.2,0.7}, rho in {0,0.4,0.8}. Price sensitivity eta=b*anchor/100
is separately set to 0.5, 1.5 or 3.0. The adaptive and audit subsets each use 32
2026 contexts at eta=1.5, selected with different hash salts. Extended checks use
16 hash-ordered contexts; the simulator uses the first three of those. A separate
16-context sample, fixed with salt `sensitivity-v7`, is used for model separation
and arrival experiments. These subsets can overlap and are not disjoint samples.

The clean workflow regenerates `adaptive_policy_records.json` with root weights,
dual-derived priors and master weights, and `audit_policy_records.json` with all
active signal-to-policy maps, mixture weights and visited dual priors. These are
case-specific, so they are not redistributed here. A plan selects one initial
private component and then one fixed-library selling policy after its audit count
pair. Adaptive prefix columns are reconstructed from their saved generating prior
and the unchanged feasible leaf library. All regret columns are fractions unless
explicitly labeled percent or percentage points.

## Numerical and statistical interpretation

Oracle and policy returns are analytical expectations in double precision. HiGHS
primal/dual feasibility tolerances are 1e-10. Master weights are nonnegative,
normalized and re-evaluated. Audit column generation uses a 1e-9 restricted gap
target and at most 256 iterations. A small restricted gap is not a global gap.
Hardware timing and degenerately selected dual solutions may differ by environment.

The binomial screening adapter has simultaneous true-listed-model coverage at
least 95% under independent fixed-design Bernoulli exposure assumptions. It raises
an error on an empty set. Simulations record this alarm and assign no policy in
that repetition. This guarantee does not cover an omitted true model, unknown
price sensitivity, unmeasured arrivals or actual airline heterogeneity.

The expanded 20-model stress test deliberately evaluates outside the fitted family.
Its degradation is part of the reported result. No bound beyond the finite family
and finite price actions is claimed. Generative AI (OpenAI ChatGPT) assisted the
methodological/proof development, implementation, checks and writing; this does
not substitute for author responsibility or empirical verification.

## Additional audit-design experiments

The separation sample keeps eta=1.5, arrival=0.8, capacity=(2,2) and T=8. Three
separately optimized six-model families use: wide c={0.2,0.7}, rho={0,0.4,0.8};
close c={0.425,0.475} with the same rho; and close c with rho={0.35,0.4,0.45}.
Equal and split known-shopper audits use N=16,64,128. The reported class error
is optimal mean classification error under equal weights over distinct classes,
not estimated shopper frequencies. The worst-class error of a deterministic ML
rule and the product-affinity union bound are saved separately. A small pricing
regret is not evidence of successful model identification.

Known-arrival sensitivity retains the original incidence/dispersion family and
separately uses lambda=0.4,0.6,0.8,1.0, with 128 split observations. The nominal
central comparator uses that same known lambda.

A different six-model experiment uses c={0.2,0.7} x lambda={0.4,0.6,0.8}, with
rho fixed at 0.4. Incidence observations refer to known shoppers at equal anchor
fares; traffic observations are externally measured arrival indicators per selling
opportunity. Incidence-only uses 128/0 observations, traffic-only 0/128, and joint
64/64. These are different observation units, not equal collection costs. All
occur outside selling inventory/time and are designed observations. Class-revealing
signals bound the corresponding limiting class problem, with all selling policies
still evaluated under one fixed model per horizon.

`sensitivity_design.json`, `separation.csv`, `known_arrival.csv`,
`unknown_arrival.csv` and `sensitivity_policy_records.json` are regenerated by the
workflow. They preserve case definitions and implementable audit plans locally.
Only aggregate summaries are redistributed here. The finite-sample affinity
argument is a standard testing-to-decision bound; no new general learning rate
or empirically estimated uncertainty set is claimed.
