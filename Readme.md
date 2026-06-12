# New_TsungLin Final Experiment Package

This folder contains only the final sample-level 10-shot experiment package.

## Contents
- `apps_dataset/`: parquet input dataset used by the final experiment.
- `autoencoder/`, `preprocessing/`: shared model/preprocessing dependencies.
- `original_experiment/Approach1.py` to `Approach4.py`, plus `Approach3_5.py`: standalone original approach implementations kept for reference.
- `original_experiment/FinalSampleLevelExperiment.py`: final sample-level experiment entry point.
- `original_experiment/CompareApproaches.py`: shared training, scoring, threshold, and output helpers required by the final script.
- `original_experiment/results_final_sample10/`: flow-level final results.
- `profile_extension/Approach3_Profile.py`, `Approach3_5_Profile.py`, and `Approach4_Profile.py`: standalone profile extension implementations kept for reference.
- `profile_extension/CompareProfileExtensions.py`: profile comparison entry point kept for reference.
- `profile_extension/ProfileUtils.py`: profile score aggregation helper.
- `profile_extension/results_final_sample10/`: profile-level final results.
- `final_sample10_report_inputs.md`: report-ready summary of protocol, audit, and key results.

## Main Protocol
- One sample is one unique `meta.sample.id`.
- A2/A3/A3_5/A4 use exactly 10 target samples for adaptation or prototype construction.
- A1 remains the target-only baseline with varying target training size.
- Test splits are separated by `meta.sample.id` to avoid leakage.
- Thresholds are selected without extra target calibration, using the 10 target support samples and non-target background data.

## Rerun
From this folder, run:

```bash
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate tf_env
python original_experiment/FinalSampleLevelExperiment.py
```

The existing CSV files are already the final results used for the report.
