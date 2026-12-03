# Certified pricing under observationally equivalent demand models

Reproduction instructions v0.5 (2026-12-03; experiments v0.4). Target: European Journal of Operational Research. This public-code package contains scripts and aggregate results, not raw or case-level source-derived data. The manuscript is not included. Author: Ahmet Bengöz (Independent Researcher, Luxembourg).

## Evidence and scope
- `results_full/`: 2010 pilot and stated-choice results. `results_expedia/`: 2022 audit, selected pair cases, all experiment results, adaptive, scaling, exhaustive and stress-test subsets, three-flight extension, and figures.
- `prepare_expedia.py`: full-file desktop extractor for the original Expedia archive; no raw data included. `expedia_cases.py`: independent reconciliation of exported counts, re-selection from the eligible context index, and deterministic pair construction.
- `expedia_experiment.py`: batched six-model exact oracle DP, fixed-library minimax LP, all-model and pairwise lower bounds, central and rectangular residual comparators. `expedia_adaptive.py`, `expedia_scale.py`, `expedia_stress.py`, `test_exact_adaptive.py`, `multiproduct.py`, `expedia_triples.py`: separate validation and sensitivity experiments.

## Reproduction
Python 3 with numpy, pandas, scipy and matplotlib; `requirements.txt` lists dependencies. No paid solver is required. The exact raw archive is not available in the analysis environment; the desktop audit reports SHA-256 `e662b08ebe58ba8cd9fa25938e7cb6476997d071949cb629fa45588aaf8dedcf`. The exported result ZIP SHA-256 is `a6670fc4b5bd941ec4566bba63daf4862899c962254c82fcca91cda19adb78be`. The audit checks the supplied summaries and selected panel, not the original 82M-row file independently.

```bash
python -m pip install -r requirements.txt
python test_model.py
# Original survey and 2010 price files (see README_v01.md)
python run_all.py --survey /path/Organized_Survey_Data.csv --prices /path/msom.2013.0466-sm-data.zip
# The raw Expedia download is processed locally, with no raw upload:
python prepare_expedia.py /path/expedia.zip --output /path/expedia_output
python expedia_cases.py --input /path/expedia_output/EXPEDIA_RESULTS.zip --out results_expedia
python expedia_experiment.py --out results_expedia
python expedia_adaptive.py
python expedia_scale.py
python test_exact_adaptive.py
python expedia_triples.py --input /path/expedia_output/EXPEDIA_RESULTS.zip
python expedia_stress.py
python expedia_report.py
```

The full 2022 pair experiment uses all 6,183 qualifying pairs in the exported deterministic stratified sample. All sensitivity subsets are deterministic SHA-256 orderings of the context keys with stated salts; they are not outcome-selected. The 2022 pair grid requires seven common dates, compared with ten in the historical pilot, and uses maximum overlap rather than first eligible pair. These choices must be disclosed; the exercise is independent quote-context replication, not an identical sampling design or a predictive holdout. The scale experiment changes remaining capacity and horizon jointly; matched subsets must be used for comparisons. The fixed-library mixed policy is not the global optimum except where the bounds meet; all certificates apply to the specified finite model set, not actual revenue or all possible airline demand models (the continuous extension is specified below).

Do not publicly redistribute the raw or derived data until permissions have been reviewed. The project repository is https://github.com/ahmetbengoz/certified-airline-dynamic-pricing. The unpublished manuscript, source archives and case-level evidence are excluded from this public-code package. The prior README is retained as `README_v01.md` for source details, not as the current status record.

## v0.3 extension: certified adaptive pricing

The current manuscript supersedes the older research notes. The preceding v0.2 instructions reproduce the base experiments. From this directory, after those experiments, run:

```bash
python verify_legacy.py /path/msom.2013.0466-sm-data.zip
python belief_certificate.py --n 24 --depth 2 --tiny
python belief_certificate.py --n 24 --depth 3 --tiny
python belief_certificate.py --n 128 --depth 3
python hybrid_certificate.py
python posterior_benchmark.py
python block_benchmark.py
python support_certificate.py
python market_sensitivity.py --input /path/expedia_output/EXPEDIA_RESULTS.zip
python make_v03_report.py ../figures
```

Legacy verification needs LibreOffice on PATH. The final report uses the stated 128-context hash subset and 32-context sensitivity subset. The original source files are not included. `aggregate_results/` contains saved summaries for numerical comparison. `private_evidence/` is excluded from this public archive. The author-only case-level numerical outputs, selected case price grids and policy records must not be redistributed before permissions are verified. The scripts rebuild output directories from inputs as described. All regret columns are fractions unless explicitly labeled percent. The bound calculations use double precision and solver tolerances. The reproduction instructions have been assembled from the individual experimental runs; a clean, end-to-end rerun of the complete workflow has not been performed after packaging.

## v0.4 extensions and replay

The manuscript now includes a complete one-/two-step option-space benchmark and a continuous-family certificate for fixed mixtures. After the above commands:

```bash
python exact_block_benchmark.py --n 128
python continuous_certificate.py --n 16 --max-leaves 8192
```

The latter can take substantial computation. Restart an interrupted run with identical arguments and `--resume`. The continuous guarantee applies to the specific rectangle and fixed mixture in Section 5.4, not all continuous demand models or global continuous-minimax optimality. For the 16-context run, 14 cases exhausted the leaf budget; reported bounds remain valid at that stopping point (within numerical precision).

`aggregate_results/` contains the continuous and exact-block summaries and replay audits. The full modern main experiment (6,183 cases) was independently replayed and compared to the archived output; all matches are within 1e-15 in fractional units. The matched 128-context belief-prefix, hybrid and posterior outputs reproduced exactly, excluding runtime. The audit scripts `audit_replay.py` and `replay_full_modern.py` require the private archived evidence (not distributed here). For public reproduction, rebuild the experiments using the source archives and compare the resulting aggregates with `aggregate_results/`. No independent full raw-file rescan or one-shot clean run of every sensitivity stage was performed. `private_evidence/` must remain private pending source permissions. The manuscript supersedes all previous research notes.
