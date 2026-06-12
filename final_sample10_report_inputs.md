# Final Sample-Level 10-Shot Results

## Protocol
- One sample = one unique `meta.sample.id`; all flows under the selected sample are used.
- A2, A3, A3_5, and A4 use exactly 10 target samples for adaptation/prototype construction.
- A1 remains the target-only baseline and uses the varying target training size.
- Test splits are held out by `meta.sample.id`, with no overlap with support.
- Threshold selection does not use extra target calibration data. It uses the 10 target support samples plus non-target background samples.
- Positive and negative test splits are shared across origin and profile evaluations.

## Result Folders
- Origin: `original_experiment/results_final_sample10/`
- Profile: `profile_extension/results_final_sample10/`

Each folder contains:
- `all_trials.csv`
- `best_by_app_train_size.csv`
- `train_size_summary.csv`
- `best_method_by_train_size.csv`
- `split_manifest.csv`

## Split Audit
- Audit passed.
- 30 target/train split groups were checked.
- Each target support split has exactly 10 unique `meta.sample.id` values.
- Target support and test sample IDs do not overlap.
- Each group uses 10 target support samples, 25 target test samples, 25 negative background samples, and 25 negative test samples.

## Best Method By Train Size

### Origin
| Train size | Best method | Precision | Recall | F1 |
|---:|---|---:|---:|---:|
| 10 | Approach3_5 | 52.18% | 96.22% | 67.56% |
| 100 | Approach3_5 | 55.84% | 99.79% | 71.44% |
| 300 | Approach1 | 51.31% | 93.80% | 66.18% |
| 500 | Approach1 | 52.66% | 97.39% | 68.28% |
| 1000 | Approach3 | 54.49% | 96.42% | 69.33% |
| 2000 | Approach1 | 54.44% | 97.68% | 69.73% |

### Profile
| Train size | Best method | Precision | Recall | F1 |
|---:|---|---:|---:|---:|
| 10 | Approach3_5_Profile | 76.07% | 87.20% | 80.79% |
| 100 | Approach3_5_Profile | 79.75% | 92.80% | 85.44% |
| 300 | Approach3_5_Profile | 67.63% | 74.40% | 70.32% |
| 500 | Approach3_5_Profile | 68.55% | 83.20% | 74.78% |
| 1000 | Approach3_5_Profile | 76.08% | 88.80% | 80.97% |
| 2000 | Approach3_5_Profile | 77.06% | 90.40% | 82.63% |

## Main Interpretation
- The corrected sample-level protocol fixes the earlier mistake of treating 10 flows as 10 samples.
- Origin flow-level methods still have very high recall but limited precision, so F1 stays around 67-71%.
- Profile-level aggregation is the strongest extension. It raises precision substantially without extra target calibration.
- Approach3_5_Profile is strongest overall, reaching up to 85.44% F1 under the final no-extra-calibration setting.
- Approach3_5_Profile is the strongest final method across all training sizes.
