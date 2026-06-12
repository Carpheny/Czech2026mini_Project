# Final Sample-Level Origin Results

This folder contains the cleaned final sample-level origin experiment outputs produced by `FinalSampleLevelExperiment.py`.

## What This Represents
- `10 samples` means 10 unique `meta.sample.id` values, not 10 individual flows.
- A2/A3/A3_5/A4 use exactly 10 target samples for adaptation or prototype construction.
- A1 remains the target-only baseline and uses the varying target training size.
- Thresholds are estimated from target support samples and non-target background samples.

## Files
- `all_trials.csv`: all threshold/scoring trials.
- `best_by_app_train_size.csv`: best selected row for each app and training size.
- `train_size_summary.csv`: averaged metrics by approach and training size.
- `best_method_by_train_size.csv`: best method per training size.
- `split_manifest.csv`: sample IDs and flow counts used in each split.

## Note
These files document the cleaned sample-level protocol and can be used to rerun or audit the final code. The current written report mainly uses `original_experiment/results/` for the displayed original flow-level numbers.
