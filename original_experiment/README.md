# Original Flow-Level Experiment

This folder contains the official original flow-level comparison.

## Methods

- `Approach1.py`: target-only autoencoder baseline
- `Approach2.py`: general AE + fixed encoder + decoder fine-tuning
- `Approach3.py`: Approach2 + tiny final encoder fine-tuning
- `Approach4.py`: latent prototype / prototypical-network-style method
- `CompareApproaches.py`: runs the full original comparison

`Approach3_5.py` is kept as the enhanced reconstruction variant used in the report tables.

## Final Result Used in Report

```text
original_experiment/results/train_size_summary.csv
```

If the comparison is re-run, detailed outputs are written to:

```text
original_experiment/results_full/
```
