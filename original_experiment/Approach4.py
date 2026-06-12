from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from CompareApproaches import (
    TARGET_APPS,
    TRAIN_SIZES,
    add_percent_columns,
    app_label,
    approach4_run,
    base_config_for_train_size,
    pct,
    sample_negative_df,
    split_target_df,
    train_shared_base,
)

SEED = 42


def print_summary(results):
    summary = (
        results.groupby("Train_Size", as_index=False)[["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]]
        .mean()
        .sort_values("Train_Size")
    )
    print("\nApproach4: general encoder + latent prototype similarity")
    print("Train | Acc     | Prec    | Rec     | F1")
    print("-" * 46)
    for _, row in summary.iterrows():
        print(
            f"{int(row['Train_Size']):>5} | {pct(row['Test_Acc']):>7} | "
            f"{pct(row['Test_Prec']):>7} | {pct(row['Test_Rec']):>7} | {pct(row['Test_F1']):>7}"
        )

    best = summary.sort_values(["Test_F1", "Test_Acc", "Test_Prec"], ascending=False).iloc[0]
    print(
        "\nBest train size: "
        f"{int(best['Train_Size'])} "
        f"(Acc={pct(best['Test_Acc'])}, F1={pct(best['Test_F1'])})"
    )
    return summary


def main():
    dataset_dir = Path("apps_dataset")
    out_dir = Path("outcome") / "approach4"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_dir.exists():
        raise FileNotFoundError("Expected apps_dataset directory. Run check_apps_number.py first if needed.")

    all_files = sorted(dataset_dir.glob("*.parquet"))
    target_files = [dataset_dir / name for name in TARGET_APPS]
    missing = [p.name for p in target_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing target app files: {missing}")

    rows = []
    for train_size in TRAIN_SIZES:
        print(f"\nRunning train size: {train_size}")
        base_config = base_config_for_train_size(train_size)
        print(f"  Training shared general AE: {base_config['name']}", flush=True)
        base = train_shared_base(all_files, base_config)
        for target_file in target_files:
            target_df = pd.read_parquet(target_file)
            split = split_target_df(target_df, train_size)
            if split is None:
                print(f"Skipping {target_file.name}: not enough target samples")
                continue
            _, _, _, n_each = split
            neg_raw = sample_negative_df(all_files, target_file.name, n_each, n_each, seed=SEED + train_size)
            app_rows = approach4_run(target_file.name, split, neg_raw, base, train_size)
            for row in app_rows:
                row["Train_Size"] = train_size
                row["Eval_Pos"] = n_each
                row["Eval_Neg"] = n_each
            rows.extend(app_rows)
            best_row = max(app_rows, key=lambda r: (r["Test_F1"], r["Test_Acc"], r["Test_Prec"]))
            print(f"  {app_label(target_file.name)}: Acc={pct(best_row['Test_Acc'])}, F1={pct(best_row['Test_F1'])}")

    results = pd.DataFrame(rows)
    summary = print_summary(results)
    metric_cols = ["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1", "Calib_Acc", "Calib_Prec", "Calib_Rec", "Calib_F1"]
    add_percent_columns(results, metric_cols).to_csv(out_dir / "approach4_all_trials.csv", index=False)
    add_percent_columns(summary, ["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]).to_csv(
        out_dir / "approach4_train_size_summary.csv",
        index=False,
    )

    labels = summary["Train_Size"].astype(str)
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - width, summary["Test_Prec"], width, label="Precision")
    ax.bar(x, summary["Test_F1"], width, label="F1")
    ax.bar(x + width, summary["Test_Rec"], width, label="Recall")
    ax.set_ylim(0, 1)
    ax.set_title("Approach4 Metrics by Training Size")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Target training samples")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "approach4_train_size_summary.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
