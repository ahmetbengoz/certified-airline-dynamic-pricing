# Which departure pairs merit a local pilot?

From the repository root, reproduce the descriptive results in Section 6.3 and Supplement S21 with Python 3 (standard library).

~~~
python v13/profile_shortlist.py --common v12/common_grids.csv --features v13/grid_features.csv --out check
~~~

Alternatively, replace `--features v13/grid_features.csv` with `--cases results/controlled/study_cases.csv` to regenerate the anonymous features from the v09 study cases. Both paths use the v12 solver output. The features are the count of distinct fare levels and the difference between highest and lowest fares divided by the original grid anchor. The join uses archive and the same grid numbering as the solver. Quartiles use linear interpolation at ranks between the two adjacent observations.

The margin is 100 times the unrestricted equal-split lower bound minus 100 times the selected common-plan upper loss, in percentage points of normalized worst-case regret. Each threshold uses a strict inequality. The smallest threshold is the solver comparison tolerance. The higher thresholds are illustrative procurement requirements. The table counts only cases where existing bounds establish the margin. Selected grids are described retrospectively. Neither grid characteristics nor the 27/284 frequency estimate field performance. The second, within-family requirement is unchanged from v12.
