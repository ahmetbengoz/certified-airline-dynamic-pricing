# Booking labels or traffic counts? Choosing measurements under capacity constraints

[Current study and reproduction instructions](v14/README.md)

The study compares buying traffic counts with linking searches to purchase outcomes before a capacity decision. Optimizing the worst margin separately across two demand groups certifies four of 284 airline fare grids, with a largest common margin of 0.0193 percentage points. A separate chronological hotel replay scores three equal-budget measurement allocations using 27,343 held-out searches and 5,376 recorded bookings under imposed hourly quotas. The archive contains executable code and aggregate outputs.

## Earlier airline experiments

Research software for comparing airline traffic counts and shopper purchase outcomes. The experiments combine observed fare grids, published airline search-conversion benchmarks and directional BTS T-100 capacity statistics with finite-family pricing models.

The [common-plan experiment](v12/README.md) compares one allocation under eight demand models with a 12/12 budget split. A common plan clears the equal-split lower bound on 27 of 284 grids when evaluated against the worst case across all eight models. The same plan clears both family-specific lower bounds on zero grids.

The [shortlist profile](v13/README.md) characterizes the 27 candidate grids and reports how many clear specified minimum improvements. Seven clear 0.05 percentage points of normalized worst-case loss.

See the [version 0.11.0 reproduction guide](v11/README.md) for the conversion and capacity comparisons, input definitions, settings and commands. The [v09 workflow](v09/README.md) constructs the original 284 grids and the [v10 guide](v10/README.md) reproduces the unresolved-case profile. Earlier versions are retained for reproducibility.
