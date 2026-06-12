import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "profile_extension"))

from autoencoder.calibration import compute_reconstruction_error  # noqa: E402
from CompareApproaches import (  # noqa: E402
    SEED,
    TARGET_APPS,
    TARGET_PRECISION,
    TINY_ENCODER_EPOCHS,
    TINY_ENCODER_LR,
    TRAIN_SIZES,
    add_percent_columns,
    app_label,
    augment_few_shot,
    base_config_for_train_size,
    build_and_fit_preprocessor,
    build_score_modes,
    choose_thresholds_higher,
    choose_thresholds_lower,
    evaluate_higher,
    evaluate_lower,
    freeze_decoder_train_encoder,
    freeze_encoder_train_decoder,
    l2,
    make_features,
    metric_row,
    pct,
    reset_decoder_layers,
    select_best_trials,
    set_seed,
    train_autoencoder,
    train_shared_base,
)
from ProfileUtils import PROFILE_ID, aggregate_profile_scores  # noqa: E402


SUPPORT_SAMPLES = 10
CALIB_SAMPLES = 25
TEST_SAMPLES = 25
NEG_BACKGROUND_SAMPLES = 25
NEG_CALIB_SAMPLES = 25
NEG_TEST_SAMPLES = 25

ORIGIN_RESULTS_DIR = Path(__file__).resolve().parent / "results_final_sample10"
PROFILE_RESULTS_DIR = Path(__file__).resolve().parents[1] / "profile_extension" / "results_final_sample10"


def reset_all_seeds(seed):
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def concat_groups(groups):
    return pd.concat([group for _, group in groups], ignore_index=True)


def sample_flows(df, n, seed):
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def sample_count(df):
    return int(df[PROFILE_ID].nunique())


def augment_support_flows(x_support):
    flow_count = len(x_support)
    if flow_count >= 300:
        return np.asarray(x_support, dtype=np.float32), 1
    if flow_count >= 100:
        return augment_few_shot(x_support, 300)
    return augment_few_shot(x_support, 10)


def manifest_rows(target_name, train_size, split_name, source_name, df):
    rows = []
    for sample_id, group in df.groupby(PROFILE_ID):
        rows.append(
            {
                "Target_App": app_label(target_name),
                "Train_Size": train_size,
                "Split": split_name,
                "Source_App": app_label(source_name),
                PROFILE_ID: sample_id,
                "Flow_Count": len(group),
            }
        )
    return rows


def split_target_by_sample(target_df, target_name, train_size, seed=SEED):
    groups = list(target_df.groupby(PROFILE_ID, sort=False))
    rng = np.random.default_rng(seed + train_size)
    rng.shuffle(groups)
    needed = SUPPORT_SAMPLES + CALIB_SAMPLES + TEST_SAMPLES
    if len(groups) < needed:
        return None

    support_groups = groups[:SUPPORT_SAMPLES]
    calib_groups = groups[SUPPORT_SAMPLES : SUPPORT_SAMPLES + CALIB_SAMPLES]
    test_groups = groups[SUPPORT_SAMPLES + CALIB_SAMPLES : needed]
    extra_groups = groups[needed:]

    support_df = concat_groups(support_groups)
    calib_df = concat_groups(calib_groups)
    test_df = concat_groups(test_groups)
    a1_pool_df = concat_groups(support_groups + extra_groups)
    a1_train_df = sample_flows(a1_pool_df, train_size, seed + 17)

    manifest = []
    manifest.extend(manifest_rows(target_name, train_size, "target_support", target_name, support_df))
    manifest.extend(manifest_rows(target_name, train_size, "target_calib", target_name, calib_df))
    manifest.extend(manifest_rows(target_name, train_size, "target_test", target_name, test_df))
    manifest.extend(manifest_rows(target_name, train_size, "a1_target_train_pool", target_name, a1_pool_df))

    return {
        "support": support_df,
        "calib": calib_df,
        "test": test_df,
        "a1_train": a1_train_df,
        "manifest": manifest,
    }


def sample_negative_by_sample(all_files, target_name, train_size, seed=SEED):
    groups = []
    for file_path in all_files:
        if file_path.name == target_name:
            continue
        df = pd.read_parquet(file_path)
        for sample_id, group in df.groupby(PROFILE_ID, sort=False):
            groups.append((file_path.name, sample_id, group))

    rng = np.random.default_rng(seed + train_size)
    rng.shuffle(groups)
    needed = NEG_BACKGROUND_SAMPLES + NEG_CALIB_SAMPLES + NEG_TEST_SAMPLES
    if len(groups) < needed:
        raise ValueError(f"Not enough negative samples: need {needed}, got {len(groups)}")

    def merge(selected):
        return pd.concat([group for _, _, group in selected], ignore_index=True)

    background = groups[:NEG_BACKGROUND_SAMPLES]
    calib = groups[NEG_BACKGROUND_SAMPLES : NEG_BACKGROUND_SAMPLES + NEG_CALIB_SAMPLES]
    test = groups[NEG_BACKGROUND_SAMPLES + NEG_CALIB_SAMPLES : needed]
    dfs = {
        "background": merge(background),
        "calib": merge(calib),
        "test": merge(test),
    }
    manifest = []
    for split_name, selected in [
        ("negative_background", background),
        ("negative_calib", calib),
        ("negative_test", test),
    ]:
        for source_name, _, group in selected:
            manifest.extend(manifest_rows(target_name, train_size, split_name, source_name, group))
    return dfs, manifest


def assert_no_target_leak(split):
    sets = {
        name: set(df[PROFILE_ID].astype(str))
        for name, df in [("support", split["support"]), ("calib", split["calib"]), ("test", split["test"])]
    }
    for left in sets:
        for right in sets:
            if left < right and sets[left] & sets[right]:
                raise AssertionError(f"Target split leakage between {left} and {right}")
    if sample_count(split["support"]) != SUPPORT_SAMPLES:
        raise AssertionError("Target support is not exactly 10 samples")


def calibrated_threshold_rows(pos_values, neg_values, higher):
    y_true = np.r_[np.ones(len(pos_values)), np.zeros(len(neg_values))]
    values = np.r_[pos_values, neg_values]
    candidates = np.unique(np.quantile(values, np.linspace(0, 1, 1001)))
    best_f1, best_prec, best_acc = None, None, None
    for threshold in candidates:
        pred = (values >= threshold).astype(int) if higher else (values < threshold).astype(int)
        row = {"Threshold": float(threshold), **metric_row(y_true, pred)}
        if best_f1 is None or (row["F1"], row["Prec"], row["Rec"], row["Acc"]) > (
            best_f1["F1"],
            best_f1["Prec"],
            best_f1["Rec"],
            best_f1["Acc"],
        ):
            best_f1 = row
        if row["Prec"] >= TARGET_PRECISION:
            if best_prec is None or (row["F1"], row["Rec"], row["Acc"]) > (
                best_prec["F1"],
                best_prec["Rec"],
                best_prec["Acc"],
            ):
                best_prec = row
        if best_acc is None or (row["Acc"], row["F1"], row["Prec"], row["Rec"]) > (
            best_acc["Acc"],
            best_acc["F1"],
            best_acc["Prec"],
            best_acc["Rec"],
        ):
            best_acc = row

    rows = []
    for objective, source in [
        ("calibration_precision_first", best_prec if best_prec is not None else best_f1),
        ("calibration_f1_first", best_f1),
        ("calibration_accuracy_first", best_acc),
    ]:
        row = dict(source)
        row["Threshold_Objective"] = objective
        row["HitPrecisionTarget"] = source["Prec"] >= TARGET_PRECISION if source is not None else False
        row["Threshold_Method"] = "heldout_calibration_sweep"
        rows.append(row)
    return rows


def evaluate_scores(pos_scores, neg_scores, threshold, higher):
    return evaluate_higher(pos_scores, neg_scores, threshold) if higher else evaluate_lower(pos_scores, neg_scores, threshold)


def cosine_scores(z_eval, z_support):
    target_proto = l2(np.mean(z_support, axis=0, keepdims=True))[0]
    return l2(z_eval) @ target_proto


def row_common(record, threshold_row, test_metrics, split_meta, setting, eval_pos, eval_neg, profile=False):
    return {
        "Approach": record["approach"] + ("_Profile" if profile else ""),
        "App": record["label"],
        "Base_Config": record["base_config"],
        "Mode": record["mode"],
        "Eval_Pos": eval_pos,
        "Eval_Neg": eval_neg,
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
        "Threshold_Setting": setting,
        "Threshold_Method": threshold_row.get("Threshold_Method", ""),
        "N_Std": threshold_row.get("N_Std", np.nan),
        **split_meta,
        **record["details"],
    }


def rows_for_origin(record, split_meta, setting):
    if setting == "calibrated":
        threshold_rows = calibrated_threshold_rows(record["pos_calib"], record["neg_calib"], record["higher"])
        pos_select, neg_select = record["pos_calib"], record["neg_calib"]
    else:
        threshold_rows = (
            choose_thresholds_higher(record["pos_support"], record["neg_background"])
            if record["higher"]
            else choose_thresholds_lower(record["pos_support"], record["neg_background"])
        )
        pos_select, neg_select = record["pos_support"], record["neg_background"]

    rows = []
    for threshold_row in threshold_rows:
        test_metrics = evaluate_scores(record["pos_test"], record["neg_test"], threshold_row["Threshold"], record["higher"])
        calib_metrics = evaluate_scores(pos_select, neg_select, threshold_row["Threshold"], record["higher"])
        threshold_row = {**threshold_row, **calib_metrics}
        rows.append(
            row_common(
                record,
                threshold_row,
                test_metrics,
                split_meta,
                setting,
                len(record["pos_test"]),
                len(record["neg_test"]),
                profile=False,
            )
        )
    return rows


def rows_for_profile(record, split_meta, setting):
    if record["approach"] == "Approach1":
        return []

    pos_support = aggregate_profile_scores(record["support_df"], record["pos_support"])
    neg_background = aggregate_profile_scores(record["neg_background_df"], record["neg_background"])
    pos_calib = aggregate_profile_scores(record["calib_df"], record["pos_calib"])
    neg_calib = aggregate_profile_scores(record["neg_calib_df"], record["neg_calib"])
    pos_test = aggregate_profile_scores(record["test_df"], record["pos_test"])
    neg_test = aggregate_profile_scores(record["neg_test_df"], record["neg_test"])

    rows = []
    for agg_name in ["mean", "median", "max", "q90", "top20mean", "blend"]:
        if setting == "calibrated":
            threshold_rows = calibrated_threshold_rows(pos_calib[agg_name], neg_calib[agg_name], record["higher"])
            pos_select, neg_select = pos_calib[agg_name], neg_calib[agg_name]
        else:
            threshold_rows = (
                choose_thresholds_higher(pos_support[agg_name], neg_background[agg_name])
                if record["higher"]
                else choose_thresholds_lower(pos_support[agg_name], neg_background[agg_name])
            )
            pos_select, neg_select = pos_support[agg_name], neg_background[agg_name]

        profile_record = {**record, "mode": f"{record['mode']}_{agg_name}"}
        for threshold_row in threshold_rows:
            test_metrics = evaluate_scores(pos_test[agg_name], neg_test[agg_name], threshold_row["Threshold"], record["higher"])
            calib_metrics = evaluate_scores(pos_select, neg_select, threshold_row["Threshold"], record["higher"])
            threshold_row = {**threshold_row, **calib_metrics}
            rows.append(
                row_common(
                    profile_record,
                    threshold_row,
                    test_metrics,
                    split_meta,
                    setting,
                    len(pos_test),
                    len(neg_test),
                    profile=True,
                )
            )
    return rows


def split_meta(target_split, neg_split, train_size):
    return {
        "Train_Size": train_size,
        "Pretrain_Rows_Per_App": train_size,
        "Support_Samples": sample_count(target_split["support"]),
        "Support_Flows": len(target_split["support"]),
        "Calib_Pos_Samples": sample_count(target_split["support"]),
        "Calib_Neg_Samples": sample_count(neg_split["background"]),
        "Test_Pos_Samples": sample_count(target_split["test"]),
        "Test_Neg_Samples": sample_count(neg_split["test"]),
        "Test_Pos_Flows": len(target_split["test"]),
        "Test_Neg_Flows": len(neg_split["test"]),
    }


def data_bundle(record_base, pos_support, pos_calib, pos_test, neg_background, neg_calib, neg_test, higher, details):
    return {
        **record_base,
        "pos_support": pos_support,
        "pos_calib": pos_calib,
        "pos_test": pos_test,
        "neg_background": neg_background,
        "neg_calib": neg_calib,
        "neg_test": neg_test,
        "higher": higher,
        "details": details,
    }


def run_a1(target_name, target_split, neg_split, train_size):
    label = app_label(target_name)
    train_df = target_split["a1_train"]
    preprocessor = build_and_fit_preprocessor(make_features(train_df))
    x_train = preprocessor.fit_transform(make_features(train_df))
    config = {"name": "target_only_z8", "epochs": 30 if len(train_df) <= 100 else 20, "z": 8, "hidden": 64}
    set_seed(SEED + train_size)
    models = train_autoencoder(np.asarray(x_train), config, batch_size=min(32, max(4, len(x_train))))

    def errs(df):
        return compute_reconstruction_error(models.autoencoder, np.asarray(preprocessor.transform(make_features(df))), metric="mse")

    return [
        data_bundle(
            {
                "approach": "Approach1",
                "label": label,
                "base_config": config["name"],
                "mode": "target_only_autoencoder",
                "support_df": train_df,
                "calib_df": target_split["calib"],
                "test_df": target_split["test"],
                "neg_background_df": neg_split["background"],
                "neg_calib_df": neg_split["calib"],
                "neg_test_df": neg_split["test"],
            },
            errs(train_df),
            errs(target_split["calib"]),
            errs(target_split["test"]),
            errs(neg_split["background"]),
            errs(neg_split["calib"]),
            errs(neg_split["test"]),
            False,
            {
                "Detail_1": f"A1_Target_Train_Flows={len(train_df)}",
                "Detail_2": f"A1_Target_Train_Samples={sample_count(train_df)}",
            },
        )
    ]


def run_adapted_methods(target_name, target_split, neg_split, base):
    label = app_label(target_name)
    models = base["models"]
    preprocessor = base["preprocessor"]

    dfs = {
        "support": target_split["support"],
        "calib": target_split["calib"],
        "test": target_split["test"],
        "neg_background": neg_split["background"],
        "neg_calib": neg_split["calib"],
        "neg_test": neg_split["test"],
    }
    xs = {name: np.asarray(preprocessor.transform(make_features(df))) for name, df in dfs.items()}

    def mse_scores():
        return (
            compute_reconstruction_error(models.autoencoder, xs["support"], metric="mse"),
            compute_reconstruction_error(models.autoencoder, xs["calib"], metric="mse"),
            compute_reconstruction_error(models.autoencoder, xs["test"], metric="mse"),
            compute_reconstruction_error(models.autoencoder, xs["neg_background"], metric="mse"),
            compute_reconstruction_error(models.autoencoder, xs["neg_calib"], metric="mse"),
            compute_reconstruction_error(models.autoencoder, xs["neg_test"], metric="mse"),
        )

    common_record = {
        "label": label,
        "base_config": base["config_name"],
        "support_df": target_split["support"],
        "calib_df": target_split["calib"],
        "test_df": target_split["test"],
        "neg_background_df": neg_split["background"],
        "neg_calib_df": neg_split["calib"],
        "neg_test_df": neg_split["test"],
    }

    rows = []
    x_train_decoder, copies = augment_support_flows(xs["support"])

    models.autoencoder.set_weights(base["base_weights"])
    freeze_encoder_train_decoder(models)
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    models.autoencoder.fit(x_train_decoder, x_train_decoder, epochs=25, batch_size=16, verbose=0)
    rows.append(
        data_bundle(
            {**common_record, "approach": "Approach2", "mode": "decoder_finetune"},
            *mse_scores(),
            False,
            {"Detail_1": f"Augment_Copies={copies}", "Detail_2": "Adaptation=10_target_samples"},
        )
    )

    freeze_decoder_train_encoder(models)
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(TINY_ENCODER_LR), loss="mse")
    models.autoencoder.fit(x_train_decoder, x_train_decoder, epochs=TINY_ENCODER_EPOCHS, batch_size=16, verbose=0)
    rows.append(
        data_bundle(
            {**common_record, "approach": "Approach3", "mode": "decoder_finetune_tiny_encoder"},
            *mse_scores(),
            False,
            {
                "Detail_1": f"Augment_Copies={copies}",
                "Detail_2": f"Tiny_Encoder_LR={TINY_ENCODER_LR:.1e}",
                "Detail_3": f"Tiny_Encoder_Epochs={TINY_ENCODER_EPOCHS}",
            },
        )
    )

    models.autoencoder.set_weights(base["base_weights"])
    base_scores = mse_scores()
    models.autoencoder.set_weights(base["base_weights"])
    reset_decoder_layers(models.autoencoder)
    freeze_encoder_train_decoder(models)
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    models.autoencoder.fit(x_train_decoder, x_train_decoder, epochs=40, batch_size=16, verbose=0)
    target_scores = mse_scores()
    names = ["support", "calib", "test", "neg_background", "neg_calib", "neg_test"]
    for mode_name in build_score_modes(np.array([1.0]), np.array([1.0])).keys():
        mode_scores = {}
        for idx, name in enumerate(names):
            mode_scores[name] = build_score_modes(target_scores[idx], base_scores[idx])[mode_name]
        rows.append(
            data_bundle(
                {**common_record, "approach": "Approach3_5", "mode": mode_name},
                mode_scores["support"],
                mode_scores["calib"],
                mode_scores["test"],
                mode_scores["neg_background"],
                mode_scores["neg_calib"],
                mode_scores["neg_test"],
                True,
                {
                    "Detail_1": f"Augment_Copies={copies}",
                    "Detail_2": "Decoder_Reinitialized=True",
                    "Detail_3": "Score=normalized_mse_improvement_family",
                },
            )
        )

    models.autoencoder.set_weights(base["base_weights"])
    z_support = models.encoder.predict(xs["support"], verbose=0)
    rows.append(
        data_bundle(
            {**common_record, "approach": "Approach4", "mode": "cosine_to_target_prototype"},
            cosine_scores(z_support, z_support),
            cosine_scores(models.encoder.predict(xs["calib"], verbose=0), z_support),
            cosine_scores(models.encoder.predict(xs["test"], verbose=0), z_support),
            cosine_scores(models.encoder.predict(xs["neg_background"], verbose=0), z_support),
            cosine_scores(models.encoder.predict(xs["neg_calib"], verbose=0), z_support),
            cosine_scores(models.encoder.predict(xs["neg_test"], verbose=0), z_support),
            True,
            {"Detail_1": "Latent_Cosine_Target_Prototype", "Detail_2": "Prototype=10_target_samples"},
        )
    )
    return rows


def print_summary(summary, title):
    print(f"\n{title}")
    print("Approach          | Train | Acc     | Prec    | Rec     | F1")
    print("-" * 70)
    for _, row in summary.iterrows():
        print(
            f"{row['Approach']:<17} | {int(row['Train_Size']):>5} | "
            f"{pct(row['Test_Acc']):>7} | {pct(row['Test_Prec']):>7} | "
            f"{pct(row['Test_Rec']):>7} | {pct(row['Test_F1']):>7}"
        )


def save_result_set(rows, manifest, out_dir, title):
    out_dir.mkdir(parents=True, exist_ok=True)
    trials = pd.DataFrame(rows)
    metric_cols = ["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1", "Calib_Acc", "Calib_Prec", "Calib_Rec", "Calib_F1"]
    best_f1 = select_best_trials(trials, objective="calib_f1")
    summary = (
        best_f1.groupby(["Approach", "Train_Size"], as_index=False)[["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]]
        .mean()
        .sort_values(["Approach", "Train_Size"])
    )
    best_method = (
        summary.sort_values(["Train_Size", "Test_F1", "Test_Acc", "Test_Prec"], ascending=[True, False, False, False])
        .groupby("Train_Size", as_index=False)
        .first()
    )
    add_percent_columns(trials, metric_cols).to_csv(out_dir / "all_trials.csv", index=False)
    add_percent_columns(best_f1, metric_cols).to_csv(out_dir / "best_by_app_train_size.csv", index=False)
    add_percent_columns(summary, ["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]).to_csv(
        out_dir / "train_size_summary.csv", index=False
    )
    add_percent_columns(best_method, ["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]).to_csv(
        out_dir / "best_method_by_train_size.csv", index=False
    )
    keep_splits = {"target_support", "target_test", "negative_background", "negative_test", "a1_target_train_pool"}
    manifest_df = pd.DataFrame(manifest).drop_duplicates()
    manifest_df = manifest_df[manifest_df["Split"].isin(keep_splits)]
    manifest_df.to_csv(out_dir / "split_manifest.csv", index=False)
    print_summary(summary, title)


def main():
    dataset_dir = Path("apps_dataset")
    all_files = sorted(dataset_dir.glob("*.parquet"))
    target_files = [dataset_dir / name for name in TARGET_APPS]

    origin_rows = []
    profile_rows = []
    manifest = []

    for train_size in TRAIN_SIZES:
        print(f"\nFinal sample-level train size: {train_size}", flush=True)
        reset_all_seeds(SEED + train_size)
        base = train_shared_base(all_files, base_config_for_train_size(train_size))
        for target_file in target_files:
            target_name = target_file.name
            target_df = pd.read_parquet(target_file)
            target_split = split_target_by_sample(target_df, target_name, train_size)
            if target_split is None:
                print(f"Skipping {target_name}: not enough target samples", flush=True)
                continue
            assert_no_target_leak(target_split)
            neg_split, neg_manifest = sample_negative_by_sample(all_files, target_name, train_size)
            manifest.extend(target_split["manifest"])
            manifest.extend(neg_manifest)
            meta = split_meta(target_split, neg_split, train_size)
            print(
                f"  {app_label(target_name)}: support={meta['Support_Samples']} samples/{meta['Support_Flows']} flows, "
                f"calib={meta['Calib_Pos_Samples']}/{meta['Calib_Neg_Samples']} samples, "
                f"test={meta['Test_Pos_Samples']}/{meta['Test_Neg_Samples']} samples",
                flush=True,
            )

            records = []
            records.extend(run_a1(target_name, target_split, neg_split, train_size))
            records.extend(run_adapted_methods(target_name, target_split, neg_split, base))
            for record in records:
                origin_rows.extend(rows_for_origin(record, meta, "no_extra_calib"))
                profile_rows.extend(rows_for_profile(record, meta, "no_extra_calib"))

    save_result_set(origin_rows, manifest, ORIGIN_RESULTS_DIR, "Origin sample-level summary")
    save_result_set(profile_rows, manifest, PROFILE_RESULTS_DIR, "Profile sample-level summary")
    print("\nSaved final sample-level results.")


if __name__ == "__main__":
    main()
