# Original Flow-Level Results

This folder contains the original flow-level comparison results used by the written report and presentation.

## What This Represents
- Decision unit: one TLS/flow row.
- Compared methods: `Approach1`, `Approach2`, `Approach3`, `Approach3_5`, and `Approach4`.
- Training sizes: 10, 100, 300, 500, 1000, and 2000.
- This is the result set where `Approach4` is generally the best flow-level method from training size 100 onward.

## Main File
- `train_size_summary.csv`: average test accuracy, precision, recall, and F1 by approach and training size.

## Report Usage
Used for:
- Original flow-level result table.
- Original F1 plot.
- Best flow-level F1 values in the flow-vs-profile comparison.

Key result:
- Best original flow-level F1 is about 69.59% at training size 500 with `Approach4`.
