# Profile-Level Full Results

This folder contains the profile-level extension results used by the written report and presentation.

## What This Represents
- Decision unit: one profile/sample, grouped by `meta.sample.id`.
- Flow scores are computed first, then scores from the same `meta.sample.id` are aggregated.
- Compared methods include `Approach3_Profile`, `Approach3_5_Profile`, and `Approach4_Profile`.
- This is the high-performing profile result set used in the report tables.

## Main Files
- `train_size_summary.csv`: average test accuracy, precision, recall, and F1 by profile method and training size.
- `best_by_app_train_size.csv`: selected best trial for each app and training size.
- `all_trials.csv`: all tested profile aggregation / scoring trials.

## Report Usage
Used for:
- Profile-level result table.
- Profile F1 and precision/recall plots.
- Flow-vs-profile comparison.

Key results:
- `Approach4_Profile` reaches 91.63% F1 at training size 1000.
- `Approach3_5_Profile` reaches 92.69% F1 at training size 10.
- Profile-level aggregation is the main extension that improves precision and F1.
