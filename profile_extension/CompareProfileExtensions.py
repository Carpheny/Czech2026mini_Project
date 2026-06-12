import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "original_experiment"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from Approach3_Profile import approach3_profile_run  # noqa: E402
from Approach3_5_Profile import approach35_profile_run  # noqa: E402
from Approach4_Profile import approach4_profile_run  # noqa: E402
from CompareApproaches import (  # noqa: E402
    NEG_BACKGROUND_SIZE,
    SEED,
    TARGET_APPS,
    TARGET_SUPPORT_SIZE,
    TRAIN_SIZES,
    app_label,
    base_config_for_train_size,
    pct,
    sample_negative_df,
    save_outputs,
    select_best_trials,
    split_target_df,
    train_shared_base,
)


def print_summary(best):
    summary = (
        best.groupby(["Approach", "Train_Size"], as_index=False)[["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]]
        .mean()
        .sort_values(["Approach", "Train_Size"])
    )
    print("\nFinal profile extension summary")
    print("Approach          | Train | Acc     | Prec    | Rec     | F1")
    print("-" * 68)
    for _, row in summary.iterrows():
        print(
            f"{row['Approach']:<17} | {int(row['Train_Size']):>5} | "
            f"{pct(row['Test_Acc']):>7} | {pct(row['Test_Prec']):>7} | "
            f"{pct(row['Test_Rec']):>7} | {pct(row['Test_F1']):>7}"
        )
    return summary


def main():
    dataset_dir = Path("apps_dataset")
    out_dir = Path(__file__).resolve().parent / "results_strict_fewshot_std_threshold"
    all_files = sorted(dataset_dir.glob("*.parquet"))
    target_files = [dataset_dir / name for name in TARGET_APPS]

    all_rows = []
    for train_size in TRAIN_SIZES:
        print(f"\nProfile extension train size: {train_size}", flush=True)
        base = train_shared_base(all_files, base_config_for_train_size(train_size))
        for target_file in target_files:
            target_name = target_file.name
            target_df = pd.read_parquet(target_file)
            split = split_target_df(target_df, train_size, support_size=TARGET_SUPPORT_SIZE, seed=SEED)
            if split is None:
                print(f"Skipping {target_name}: not enough flows")
                continue
            _, _, _, n_support_flows, n_test_flows = split
            neg_raw = sample_negative_df(
                all_files,
                target_name,
                NEG_BACKGROUND_SIZE,
                n_test_flows,
                seed=SEED + train_size,
            )
            print(
                f"  {app_label(target_name)}: pretrain_rows={train_size}, "
                f"target_support_flows={n_support_flows}, eval_flows={n_test_flows}/{n_test_flows}",
                flush=True,
            )

            method_rows = []
            method_rows.extend(approach3_profile_run(target_name, split, neg_raw, base, train_size))
            method_rows.extend(approach35_profile_run(target_name, split, neg_raw, base, train_size))
            method_rows.extend(approach4_profile_run(target_name, split, neg_raw, base, train_size))
            for row in method_rows:
                row["Train_Size"] = train_size
                row["Pretrain_Rows_Per_App"] = train_size
                row["Target_Support_Size"] = n_support_flows
                row["Test_Flows_Pos"] = n_test_flows
                row["Test_Flows_Neg"] = n_test_flows
            all_rows.extend(method_rows)

    trials = pd.DataFrame(all_rows)
    best_f1 = select_best_trials(trials, objective="calib_f1")
    summary_f1 = print_summary(best_f1)
    best_acc = select_best_trials(trials, objective="calib_acc")
    summary_acc = print_summary(best_acc)
    save_outputs(trials, best_f1, summary_f1, best_acc, summary_acc, out_dir)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
