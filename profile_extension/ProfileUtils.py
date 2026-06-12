import numpy as np
import pandas as pd


PROFILE_ID = "meta.sample.id"


def split_target_profiles(df, pretrain_size, support_profiles=10, test_profiles=20, seed=42):
    groups = list(df.groupby(PROFILE_ID))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)

    train_parts, test_parts = [], []
    idx = 0
    while idx < len(groups) and len(train_parts) < support_profiles:
        _, group = groups[idx]
        train_parts.append(group)
        idx += 1
    while idx < len(groups) and len(test_parts) < test_profiles:
        _, group = groups[idx]
        test_parts.append(group)
        idx += 1

    if len(train_parts) < support_profiles or len(test_parts) < 5:
        return None
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        len(train_parts),
        len(test_parts),
    )


def sample_negative_profiles(all_files, target_name, n_background_profiles, n_test_profiles, seed=42):
    groups = []
    for file_path in all_files:
        if file_path.name == target_name:
            continue
        df = pd.read_parquet(file_path)
        for _, group in df.groupby(PROFILE_ID):
            groups.append(group)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(groups), n_background_profiles + n_test_profiles, replace=False)
    selected = [groups[i] for i in idx]
    return (
        pd.concat(selected[:n_background_profiles], ignore_index=True),
        pd.concat(selected[n_background_profiles:], ignore_index=True),
    )


def aggregate_profile_scores(df, flow_scores):
    tmp = pd.DataFrame({PROFILE_ID: df[PROFILE_ID].reset_index(drop=True), "score": flow_scores})
    rows = []
    for profile_id, group in tmp.groupby(PROFILE_ID):
        values = group["score"].to_numpy()
        top_n = max(1, int(np.ceil(len(values) * 0.20)))
        rows.append(
            {
                PROFILE_ID: profile_id,
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "max": float(np.max(values)),
                "q90": float(np.quantile(values, 0.90)),
                "top20mean": float(np.mean(np.sort(values)[-top_n:])),
                "blend": float(0.50 * np.mean(values) + 0.25 * np.max(values) + 0.25 * np.quantile(values, 0.90)),
            }
        )
    return pd.DataFrame(rows)


def aggregate_and_evaluate(label, approach, base_config, mode, threshold_fn, evaluate_fn, pos_calib_df, neg_calib_df, pos_test_df, neg_test_df, pos_calib_scores, neg_calib_scores, pos_test_scores, neg_test_scores, detail):
    rows = []
    pos_calib_profiles = aggregate_profile_scores(pos_calib_df, pos_calib_scores)
    neg_calib_profiles = aggregate_profile_scores(neg_calib_df, neg_calib_scores)
    pos_test_profiles = aggregate_profile_scores(pos_test_df, pos_test_scores)
    neg_test_profiles = aggregate_profile_scores(neg_test_df, neg_test_scores)

    for agg_name in ["mean", "median", "max", "q90", "top20mean", "blend"]:
        for threshold_row in threshold_fn(pos_calib_profiles[agg_name], neg_calib_profiles[agg_name]):
            test_metrics = evaluate_fn(pos_test_profiles[agg_name], neg_test_profiles[agg_name], threshold_row["Threshold"])
            rows.append(
                {
                    "Approach": approach,
                    "App": label,
                    "Base_Config": base_config,
                    "Mode": f"{mode}_{agg_name}",
                    "Eval_Pos": len(pos_test_profiles),
                    "Eval_Neg": len(neg_test_profiles),
                    "Threshold_Objective": threshold_row["Threshold_Objective"],
                    "Threshold": threshold_row["Threshold"],
                    "HitPrecisionTarget": threshold_row["HitPrecisionTarget"],
                    "Test_Acc": test_metrics["Acc"],
                    "Test_Prec": test_metrics["Prec"],
                    "Test_Rec": test_metrics["Rec"],
                    "Test_F1": test_metrics["F1"],
                    "Calib_Acc": threshold_row["Acc"],
                    "Calib_Prec": threshold_row["Prec"],
                    "Calib_Rec": threshold_row["Rec"],
                    "Calib_F1": threshold_row["F1"],
                    "Detail_1": detail,
                    "Detail_2": f"Eval_Pos_Profiles={len(pos_test_profiles)}",
                    "Detail_3": f"Eval_Neg_Profiles={len(neg_test_profiles)}",
                }
            )
    return rows
