# One allocation before the demand family is known

Each of the 284 grids has its own measurement plan. Both purchase-rate pairs from Marsh et al. (2025, Table 1) enter a single finite game: itinerary (0.082, 0.197) and login (0.048, 0.196). Each rate is crossed with the two arrival probabilities (0.4, 0.8), yielding eight models. These are alternative search-rate benchmarks, not cross-tabulations of itinerary by loyalty. Capacity is two seats per departure, the horizon is eight opportunities, and the budget buys 24 independent unit-cost records. The family label is unavailable to the common plan and to the equal-split benchmark in the union comparison.

## Reproduce

Use the environment in v09/requirements.txt and recreate results/controlled/study_cases.csv using v09/README.md. From the repository root:

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python v12/common_plan.py --cases results/controlled/study_cases.csv --out check/common_grids.csv --workers 4
python v12/summarize.py --common check/common_grids.csv --separate v11/refined_grids.csv --scores v11/incidence_grids.csv --out check/common_summary.csv
~~~

For a short reproduction without raw archives, substitute v12/common_grids.csv for check/common_grids.csv in the second command. The per-grid output and the summary are frozen alongside the code.

## Interpretation and checks

All 25 allocations are solved over the same eight-model selling-policy library. A randomized plan maps observed counts to a policy and can condition subsequent prices on time and remaining inventory. The implementation verifies the model-wise risk of the common plan by evaluating the active signal-contingent policies. The direct signal LP checks the selected and the equal allocations on the first grid of each archive. The maximum absolute discrepancy is below 4e-9 in normalized regret. The maximum column-generation gap for the library across the 7,100 design evaluations is below 1.1e-8.

For the equal split the unrestricted lower bound takes the largest of a one-selling-step bound for the union (uniform weights and final dual weights), and global lower bounds for the two four-model subsets. Restricting the adversary to a subset gives a valid lower bound for the union. Each subset uses the one-step recursion at the distinct candidate weights returned for that subset plus the no-signal overlap bound. All regret fields in common_grids.csv are fractions of the model-specific oracle revenue. Strict separation requires a difference above 1e-7 (0.00001 percentage points).

- strict_union compares the common plan's worst loss across eight models with the equal split's global lower bound across the same eight models.
- strict_both evaluates the same chosen plan separately on each subset. Both subset-specific losses must clear their respective unrestricted equal-split lower bounds. The comparator in each of these tests is allowed to know the subset.
- witness in the summary counts grids on which an attainable subset-specific equal-split plan from v11 has strictly smaller worst loss than the chosen common plan on at least one subset. This concerns the evaluated common plan only.
- overlap_union and overlap_both track the same ten anonymous grids where family-specific plans separately cleared the equal-split bound in both four-model families. The ten grids were identified using the original outputs.
- upper_pct and equal_upper_pct are mean attainable upper bounds in percent. median_strict_margin_pp is the median of the positive, grid-specific differences between the equal-split lower bound and the selected plan's upper bound in percentage points. Neither quantity estimates realized revenue.
