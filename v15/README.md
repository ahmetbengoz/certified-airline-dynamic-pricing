# When can a change in measurement spending be ruled out?

Provide a minimum acceptable improvement in percentage points of normalized worst-case regret. Each fare grid receives one of three decisions: a feasible common plan clears the target in both groups, all 25 fixed allocations fall short, or neither conclusion is established. The hotel study compares measurement channels on observed next-week gross booking totals. Its loss is weekly absolute forecast error in USD.

From the repository root, install the Python 3.12 environment in v14/requirements.txt and create an output directory:

```sh
mkdir -p check
python v15/screen.py --threshold-pp 0.05 --out check/decisions.csv
python v15/report.py --out check/exhibits
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python v15/outer.py --cases v15/normalized_cases.csv --workers 4 --out check/design_bounds.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python v15/scale.py --workers 4 --out check/scale.csv
python v15/prepare_amounts.py --archive /path/to/train.zip --out check/eligible.parquet
python v15/value_forecast.py --menus check/eligible.parquet --out check/value_weeks.csv
python v15/report.py --weeks check/value_weeks.csv --designs check/design_bounds.csv --out check/fresh
```

**Pricing inputs.** normalized_cases.csv contains anonymous, dimensionless rescalings of the three derived grid prices (anchor set to 150), retaining the two archive labels and ordered case numbers. No raw search, route or date is included. Normalized regret and the model probabilities are invariant to a common rescaling of menu prices and the anchor. The reported outer bounds were also computed directly with original study-case prices. Absolute differences from the rescaled run on the 7,100 design rows are below 4e-9 in fractional-regret units. For the lower endpoint, v14/assurance.py runs on the archived losses and v12 comparator bounds. v12/common_plan.py can rebuild those comparators from normalized_cases.csv. The v09 workflow documents raw quote reconstruction. scale_results.csv uses 12 systematic instances, three joint capacity/horizon settings and a common conservative comparator calculation; elapsed seconds depend on hardware and number of workers.

**Hotel inputs.** Obtain the original 2013 Expedia Personalized Sort competition training ZIP via https://www.kaggle.com/competitions/expedia-personalized-sort/data . SHA-256: 5e897db57975c6da1f7c1c455b806e9b3a8349362556cd0aeb800b2d639e9efa. Gross outcomes use gross_bookings_usd on the booked property; nonbooking menus contribute zero. Two recorded zero-dollar bookings remain in the data. Weekly aggregates support verification of the exhibits without redistribution of customer rows. The prices and historical booking amounts used to fit a forecast are observed strictly before the audit week. The two benchmark histories and all counterfactual audit splits share the same held-out outcomes. Reported errors describe the selected competition log.

screen.py takes lower and upper evidence from the candidate and allocation bound tables. All input regrets are fractions. Its threshold argument and output endpoints use percentage points. The report retains cases within numerical tolerance as unresolved. Gross booking totals are distinct from supplier net revenue or contribution margin. A quota replay using displayed price in the earlier v14 archive addresses a separate hypothetical decision.
