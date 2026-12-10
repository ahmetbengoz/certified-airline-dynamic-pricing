# Airline demand measurement experiments

The decision is how to divide 24 records between shopper purchase outcomes and traffic observations before pricing two substitutable departures. The focal configuration has two remaining seats on each departure and eight selling opportunities. Grid identifiers are assigned after sorting by archive and case key. The 284 grids are not an independent sample from 284 airlines.

## Reproduction

Use the Python environment in ../v09/requirements.txt. Run the workflow in [v09](../v09/README.md) to create results/controlled/study_cases.csv and results/expanded/. From the repository root run:

~~~sh
python v11/compare_designs.py --expanded results/expanded --out check/budget --plot
OPENBLAS_NUM_THREADS=1 python v11/incidence.py --cases results/controlled/study_cases.csv --out check/incidence
OPENBLAS_NUM_THREADS=1 python v11/refine.py --cases results/controlled/study_cases.csv --out check/incidence
python v11/traffic_context.py --cases results/controlled/study_cases.csv --data check/downloads --out check/segments
~~~

For a short reproduction of the equal-spending comparison and figure from anonymous decision outputs, run:

~~~sh
python v11/compare_designs.py --scores v11/decision_scores.csv --out check/budget --plot
~~~

## Definitions and inputs

The original four models cross equal-price purchase probabilities .20 and .70 with arrival probabilities .40 and .80. Two additional four-model families replace the purchase probabilities with published proportions of airline website searches ending in purchase. Marsh, Scott, Van Kuiken and Williams (2025), Table 1, report .082 for round trips and .197 for their complement (one-way), and .048 for searches without login versus .196 for the complement. [Journal record](https://doi.org/10.1016/j.ecotra.2025.100425) · [Author manuscript and Table 1](https://alexmarsh.io/files/research/papers/ShouldIStayOrShouldIGo.pdf).

The transferred values are scenario anchors. They describe searches across menus and fares at another airline. The benchmark sets the two-equal-fare anchor to those values. Search incidence, recurring visits and purchase attribution depend on the sampling frame. Arrival probabilities and price response remain designed. Bound comparisons use a tolerance of 0.00001 percentage points. The refinement evaluates each comparator after one exact selling decision and retains any previously strict result. Lower bounds cover all admissible selling policies in the specified family. The finite feasible library determines the upper bound. Inconclusive comparisons permit either ordering.

BTS T-100 is an aggregate of operated non-stop segments. The script uses the frozen [AirportData mirror](https://github.com/garycl/AirportData/tree/6c3057a167b367b0d88ae68ea8cd44c06922272d/t100_seg) of the [BTS data](https://catalog.data.gov/dataset/t-100-domestic-market-and-segment-data), files t100_seg_2022.parquet, t100_seg_2025.parquet and t100_seg_2026.parquet. If downloading manually, save these as t100_2022.parquet, t100_2025.parquet and t100_2026.parquet inside --data. Filters select domestic region, US endpoints, scheduled passenger service class F, positive seats and positive performed departures. Carrier codes must match exactly. Multi-carrier labels are left unmatched. Published cell statistics combine aircraft types. A cell is the directional airport pair, reporting carrier, year and month. Pooled load is total passengers divided by total seats over unique matched cells. Empty seats per departure are (seats minus passengers) divided by departures performed. These aggregates describe the outcome at departure. They do not measure advance inventory, site traffic or shopper conversion. Quote carrier and operating carrier can differ.

The pinned 2026 mirror ends in June. The 2026 quote grids have no contemporaneous match in that snapshot. A separate 2025 same-calendar-month match supplies a historical comparison. No missing month is represented as a contemporaneous observation.

The CSVs contain anonymous case-level outputs and source summaries. Reported loss values are proportions of model-specific optimal revenue. Multiply by 100 for percentages. Third-party source files are not included.
