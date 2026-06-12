# Profile-Level Extension

This folder contains the final clean extension experiments.

The original report remains flow-level. These scripts add profile-level score aggregation to reduce false positives caused by similar individual TLS flows.

## Methods

- `Approach3_Profile.py`: strict reconstruction-based profile extension. It follows Approach3 adaptation, uses raw MSE reconstruction scores per flow, then aggregates scores by `meta.sample.id`.
- `Approach4_Profile.py`: latent-prototype profile extension. It computes latent similarity/distance scores per flow, then aggregates scores by `meta.sample.id`.
- `CompareProfileExtensions.py`: runs both profile methods with the same profile-level splits.

## Run

```bash
python profile_extension/CompareProfileExtensions.py
```

The final result used in the report is:

```text
profile_extension/results/train_size_summary.csv
```

The report table with all three profile variants is:

```text
profile_extension/results/profile_summary_for_report.csv
```

If the comparison is re-run, detailed outputs are written to:

```text
profile_extension/results_full/
```
