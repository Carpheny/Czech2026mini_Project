# Final Sample-Level Profile Results

This folder contains the cleaned final sample-level profile experiment outputs produced by `FinalSampleLevelExperiment.py`.

## What This Represents
- `10 samples` means 10 unique `meta.sample.id` values, not 10 individual flows.
- Profile-level evaluation groups flow scores by `meta.sample.id`.
- A2/A3/A3_5/A4 profile variants use the same sample-level support/test split as the origin methods.
- Thresholds are estimated from target support samples and non-target background samples.

## Files
- `all_trials.csv`: all profile scoring, aggregation, and threshold trials.
- `best_by_app_train_size.csv`: best selected row for each app and training size.
- `train_size_summary.csv`: averaged metrics by profile method and training size.
- `best_method_by_train_size.csv`: best profile method per training size.
- `split_manifest.csv`: sample IDs and flow counts used in each split.

## Note
These files document the cleaned no-extra-target-calibration sample-level protocol. The current written report keeps the high-score profile result set in `profile_extension/results_full/` for the displayed profile tables.
