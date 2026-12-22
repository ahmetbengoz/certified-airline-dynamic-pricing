# Bounding the value of perfect demand information from partially linked records in capacity allocation

## Reproduction archive — v0.22.1

Research software for identifying the value of perfect demand information under partially specified dependence in static, separable capacity allocation. This version develops an exact equal-value lower endpoint, a capped-state layered LP for sharp upper bounds, and a weighted contiguous-block extension. It is not a dynamic-pricing intervention or a claim that purchasing more records is profitable.

Packaging correction: v0.22.0 was tagged before the archive was committed. v0.22.1 includes the unchanged research archive; its original filename and internal version are intentionally retained. No scientific results or code have changed.

Download `replication-v0.22.0.zip` at the v0.22.1 release tag, extract it, and follow its `README.md`. The archive contains 53 files: proofs and research protocols, Python source, aggregate empirical results, validation and reproduction instructions.

Archive SHA-256: `025245a5d1b17b0d277145269f0976f885c4bafe4422fc43e1c54e85db6df9f3`.

The empirical analysis uses the supplied original Expedia ICDM 2013 archive (9,917,530 offer records, 399,344 unique click-positive queries and 276,593 booking queries) and an additional two-hotel reservation illustration. The full Expedia analysis evaluates 48 static quota scenarios and all 15 four-class linkage partitions (720 comparisons), plus 128 weighted contiguous-partition comparisons. The exact numerical implementation is checked against full Cartesian coupling LPs on 1,787 equal-value and 732 weighted small-instance partition cases. In a separate chronological policy replay, 5 of 48 richer-policy comparisons improve, 7 deteriorate and 36 tie. These do not support general acquisition profitability.

A retrospective minimum-linkage exercise resolves the oracle threshold using less than full linkage in 170 of 191 non-tied comparisons. It assumes the useful linkage pattern is known retrospectively, not that it can be selected before linked data are obtained. Perfect-information headroom is not the value of a particular imperfect acquisition. Empirical coupling intervals are exact for the specified finite distributions, not population confidence intervals. Physical inventory, actual fees and margins, causal price changes, and outcome timestamps are not observed. Gross booking weights are illustrative. No source-level Expedia records, private daily intermediates or third-party source archives are redistributed. Reproduction requires the original source under applicable access terms. The earlier hotel experiment is pinned at [commit 013c019](https://github.com/ahmetbengoz/certified-airline-dynamic-pricing/tree/013c019b62e5623598d1e4c4c24c31cf1f3abba6/research_v22).

## Prior pricing research — v0.21.0

[Previous release](https://github.com/ahmetbengoz/certified-airline-dynamic-pricing/releases/tag/v0.21.0). Previous versions remain unchanged and retain their original scope.

# Selecting a demand-measurement mix for capacity-constrained pricing: fee and allocation certificates

Research software and aggregate inputs for demand-record allocation in capacity-constrained service pricing. The framework compares alternative measurement mixes with a freely retuned incumbent and distinguishes fee coverage, exclusion, and unresolved decisions from certification of an optimal allocation.

## Reproduction archive — v0.21.0

Download `replication-v0.21.0.zip` at the corresponding release tag, extract it, and consult `v21/README.md`. From the extracted archive root:

```bash
python -m pip install -r v14/requirements.txt
python v21/menu_audit.py --out regenerated/v21
```

Archive SHA-256: `6a2f44fd7d8216566215ff1f342e39a9dde83174688e1c0857d8a2ed1f7e76f2`.

The archive contains 78 files, including the versioned baseline dependencies, archived score bounds, tariff-frontier calculations, optimal-allocation candidate sets, uniqueness tests, interval-box regret analysis, and reference outputs.

At equal record prices and a hypothetical ten-cent change fee per two-departure episode, 42 of 284 modeled fare grids cover the fee under eight demand laws, of which 32 certify a unique optimal changed allocation. Under seventeen laws, four grids cover the fee and none certifies a unique optimal changed allocation. Across the entire relative record-price band from minus to plus half a US cent, 170 and 206 grids, respectively, are certified for exclusion.

The audit checks 3,408 grid-tariff combinations and 1,000 seeded interval-box regret examples. These are computations from archived aggregate bounds, not new pricing optimizations or field data. Tariffs are illustrative; unequal tariffs include cost substitution. Candidate sets are outer sets of possible optima, and interval-box regret can be conservative when true scores are dependent. Original third-party source archives are not redistributed. The modeled receipts are not observed airline profits.

## Previous published release — v0.20.0

[Archived release and version DOI](https://doi.org/10.5281/zenodo.25322019)

## Reproduction archive — v0.20.0

Download `replication-v0.20.0.zip` from the repository root at the corresponding release tag, extract it, and start with `final/README.md`. The self-contained archive preserves the versioned dependencies and includes the staged-screen audit, a model-agnostic calculator, matched stock/horizon experiments, interval-width diagnostics, archived aggregate bounds, and chronological hotel forecast benchmark.

From the extracted archive root, run:

```bash
python -m pip install -r v14/requirements.txt
python v17/exhibits.py --out regenerated/v17
python v18/triage.py --summary --out regenerated/v18
python v19/interval_audit.py --out regenerated/v19
python final/staged_screen.py --out regenerated/final
python final/screen.py --check --out regenerated/general_screen_check.csv
```

Archive SHA-256: `67f4b3e9025cfc2f4a672018dbfc4cffdb2e4d11a8c98517edebcd6ea43349ee`.

At a hypothetical ten-cent fee per two-departure episode, 227 of 284 modeled fare grids exclude purchase, 42 cover the fee, and 15 remain open under eight demand laws and free retuning. Under 17 laws, the respective counts are 274, 4, and 6. A retrospective staged screen directs refinement to 93 of the 284 grids and reproduces all fully refined eight-law decisions. The generic calculator agrees with the specialized calculator in 13,632 grid-level comparisons.

The fare grids are observed, but demand, inventory depletion and receipts are modeled. The matched normalized-price experiments use illustrative units; the hotel benchmark is not direct evidence of airline fee value. The archive does not redistribute the original provider archives or establish realized profits, actual runtime savings, or field validation. Raw-source reconstruction requires the original inputs and their applicable access terms. See the included README files for the reproduction scope and commands.

## Earlier versions

[Version 0.17 calculator, software and replication](v17/README.md)

At a ten-cent change fee and free retuning, 42 of 284 modeled cases clear the threshold in an eight-law family. With seventeen laws, four clear it, 274 are excluded and six are open. A complementary chronological test allows the unpaid booking forecaster to tune its history window. Expected airline receipts are model outputs.

## Earlier break-even calculations

[Version 0.16 software, data access and reproduction](v16/README.md)

Compare a quoted change fee with a feasible policy and an unrestricted ceiling for a fixed or freely retuned incumbent. The 284 selected airline grids use modeled purchase outcomes. A separate chronological hotel forecast comparison uses observed booking amounts and permits a week without paid measurements.

## Previous two-group exclusion test

[Version 0.15 decision rule, inputs and reproduction commands](v15/README.md)

At a target of 0.05 percentage points in each benchmark group, the rule excludes all 25 fixed allocations on 120 of 284 grids and leaves 164 unresolved. A separate chronological comparison uses recorded gross booking amounts, including 5,376 bookings in the test weeks.

## Earlier decision-support experiment

[Version 0.14 study and reproduction instructions](v14/README.md)

The study compares buying traffic counts with linking searches to purchase outcomes before a capacity decision. Optimizing the worst margin separately across two demand groups certifies four of 284 airline fare grids, with a largest common margin of 0.0193 percentage points. A separate chronological hotel replay scores three equal-budget measurement allocations using 27,343 held-out searches and 5,376 recorded bookings under imposed hourly quotas. The archive contains executable code and aggregate outputs.

## Earlier airline experiments

Research software for comparing airline traffic counts and shopper purchase outcomes. The experiments combine observed fare grids, published airline search-conversion benchmarks and directional BTS T-100 capacity statistics with finite-family pricing models.

The [common-plan experiment](v12/README.md) compares one allocation under eight demand models with a 12/12 budget split. A common plan clears the equal-split lower bound on 27 of 284 grids when evaluated against the worst case across all eight models. The same plan clears both family-specific lower bounds on zero grids.

The [shortlist profile](v13/README.md) characterizes the 27 candidate grids and reports how many clear specified minimum improvements. Seven clear 0.05 percentage points of normalized worst-case loss.

See the [version 0.11.0 reproduction guide](v11/README.md) for the conversion and capacity comparisons, input definitions, settings and commands. The [v09 workflow](v09/README.md) constructs the original 284 grids and the [v10 guide](v10/README.md) reproduces the unresolved-case profile. Earlier versions are retained for reproducibility.
