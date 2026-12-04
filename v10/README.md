# Allocating demand audits in inventory-constrained dynamic pricing

Reproduction of the v10 paper uses the [v09 package](../v09/README.md) for all pricing and hotel experiments. The additional diagnostic characterizes strict and unresolved comparisons at two seats per departure, eight selling opportunities and equal unit costs. Run the v09 workflow first. From this directory, supply its results directory:

```bash
python profile_bounds.py --run ../v09/results --out focal_diagnostics.csv
```

The two inputs are the selected price grids and the allocation files generated locally by v09. The script joins each grid to the upper loss of the feasible pricing policy and to both bounds of the ten-shopper classification design. The strict comparison requires the classification lower to exceed the pricing upper by more than 0.00001 percentage points. For each grid that margin equals the difference between the two upper bounds less the width of the classification interval. Group medians are taken after computing each quantity for each grid. Relative price span is the highest minus the lowest candidate price divided by the grid's price anchor. Counts are descriptive and the grouping is defined by the computed outcome.

The aggregate source splits and pooled medians appear in focal_diagnostics.csv. The reported summaries require no redistribution of raw menus.
