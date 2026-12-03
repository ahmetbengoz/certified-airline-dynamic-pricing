# Certified pricing under observationally equivalent demand models

**Research development package — v0.1, 2026-12-02. Not a submission-ready manuscript.**

Target: European Journal of Operational Research (EJOR). The package is a reproducible empirical/theoretical work product; it does not assert that the proposed method is unprecedented or that a real airline obtained the reported gains.

## Contents
- `research_note.md`: English working manuscript, definitions, proofs, numerical evidence, limitations and research gates.
- `pilot.py`: survey estimation, historical quote-panel extraction, exact finite-horizon oracle DPs, fixed-library minimax LP, revelation bounds, adaptive enrichment and envelope certificate.
- `read_legacy.py`: narrowly scoped BIFF5/compound-file reader for the supplied archive; not a general Excel parser.
- `sensitivity.py`: three mechanism ablations on all 244 contexts.
- `adaptive.py`: two-step dual-guided adaptive enrichment on all contexts; supports index ranges.
- `certificate.py`: common-kernel lower bound and common-optimal-policy test.
- `combine.py`: checks and assembles the individual results.
- `run_all.py`: end-to-end entry point, with bounded chunks.
- `test_model.py`: sanity checks on choice invariance, one-period exact oracle and bound consistency.
- `results_full/`: calculated results, scenario-level context metadata, ablations, certificates, aggregate summary and plots.

## Input sources (not redistributed)
1. Amenta, A. and Sanguinetti, A., Employee airline travel preferences survey data, UC Davis GreenFLY project (2019): https://zenodo.org/records/4968859 ; https://doi.org/10.25338/B81S5M . File `Organized_Survey_Data.csv`. SHA-256 `27769fc17c9c96fb611bfa0e40f2c655e3ed378c238721fb8a8cea52e98929e7`. MD5 matches Zenodo's posted hash `f15bb77c0b775ae6f6832bd2653ee1fc`.
2. Mumbower, S. and Garrow, L. A. (2014), Data Set—Online Pricing Data for Multiple U.S. Carriers, MSOM 16(2), 198–203. https://doi.org/10.1287/msom.2013.0466 . Supplement `msom.2013.0466-sm-data.zip`. SHA-256 `18787dc2b25a649f1718219c67931cbb893478e4b06370f4e42d782770dfab4c`. The supplied two price sheets each have 16,383 data rows and only 7/4 markets. The published full coverage (42 markets) is not asserted for the supplied data. The observed legacy row limit suggests truncation; source-level confirmation of why the archive is incomplete remains outstanding; independent XLS reading was verified in v0.4.

## Reproduction
Python 3 with numpy, pandas, scipy and matplotlib. No paid solver is required. Run from this directory:

```bash
python -m pip install -r requirements.txt
python test_model.py
python run_all.py --survey /path/Organized_Survey_Data.csv --prices /path/msom.2013.0466-sm-data.zip
```

All reported results use the uploaded exact files. Prices are quote-derived; demand conversion, arrivals, capacity, common offer-set reference, asymmetry and transfer across populations are scenario assumptions, not estimated airline transactions. Data are historical; no claim of present-day representativeness. Raw survey records and raw proprietary publisher supplement are excluded from this package. Check source licensing before public redistribution of any data-derived material. Historical note: no DOI had been created at v0.1. The repository now exists; see the current README.

## Interpretation
Regret is relative to each scenario's perfect-information oracle; means are across source/market/carrier/departure contexts, not independent population estimates. `mixture_upper` is exact for its fixed candidate library, not the global minimax optimum. `adaptive_upper` is a feasible upper bound for the full adaptive problem (randomized choice of library or rollout policies at the outset). `combined_lower` is the maximum of the common-kernel and revelation lower bounds. `combined_certificate_gap` is the upper-minus-lower difference. Tiny round-off below zero is numerical noise. All scenario families are discrete stress tests; no guarantee is claimed for a continuous ambiguity set or real operations. `common_optimal_policy` uses a 1e-10 normalized gap tolerance. See research_note.md for the proof, policy class and outstanding gates.
