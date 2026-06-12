import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoencoder.calibration import compute_reconstruction_error
from autoencoder.models import build_conv_dense_autoencoder
from preprocessing.build_and_fit_preprocessor import build_and_fit_preprocessor
from preprocessing.extract_features import extract_features_ext


SEED = 42
TARGET_PRECISION = 0.85
TRAIN_SIZES = [10, 100, 300, 500, 1000, 2000]
TARGET_SUPPORT_SIZE = 10
NEG_BACKGROUND_SIZE = 500
TEST_SIZE = 500
BASE_PRETRAIN_APP_LIMIT = 30
STD_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

TARGET_APPS = [
    "qBittorrent.qBittorrent.parquet",
    "Telegram.TelegramDesktop.parquet",
    "SlackTechnologies.Slack.parquet",
    "Spotify.Spotify.parquet",
    "Zoom.Zoom.parquet",
]

GENERAL_BASE_TEMPLATE = {
    "name": "general_z8",
    "val_rows": 80,
    "bg_rows": 160,
    "epochs": 10,
    "z": 8,
    "hidden": 64,
}
TINY_ENCODER_LR = 1e-5
TINY_ENCODER_EPOCHS = 3


def set_seed(seed=SEED):
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def app_label(path_or_name):
    return Path(path_or_name).name.replace(".parquet", "")


def base_config_for_train_size(train_size):
    config = dict(GENERAL_BASE_TEMPLATE)
    config["rows"] = train_size
    config["name"] = f"{config['name']}_rows{train_size}"
    return config


def make_features(df):
    return extract_features_ext(df.reset_index(drop=True), tls_rec_len=20)


def metric_row(y_true, y_pred):
    return {
        "Acc": accuracy_score(y_true, y_pred),
        "Prec": precision_score(y_true, y_pred, zero_division=0),
        "Rec": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def pct(value):
    return f"{value * 100:.2f}%"


def add_percent_columns(df, metric_cols):
    out = df.copy()
    for col in metric_cols:
        if col in out.columns:
            out[f"{col}_%"] = out[col].map(pct)
            out = out.drop(columns=[col])
    return order_report_columns(out)


def order_report_columns(df):
    front = [
        c
        for c in [
            "Approach",
            "Train_Size",
            "App",
            "Base_Config",
            "Mode",
            "Eval_Pos",
            "Eval_Neg",
            "Threshold_Objective",
        ]
        if c in df.columns
    ]
    metric_pct = [c for c in df.columns if c.endswith("_%")]
    detail_prefixes = ("Detail_",)
    detail_names = {
        "Threshold",
        "Threshold_mse",
        "Threshold_dist",
        "Best_k_mse",
        "Best_k_dist",
    }
    details = [c for c in df.columns if c.startswith(detail_prefixes) or c in detail_names]
    rest = [c for c in df.columns if c not in set(front + metric_pct + details)]
    return df[front + metric_pct + rest + details]


def augment_few_shot(x, train_size, noise=0.015, seed=SEED):
    copies = 25 if train_size <= 10 else 5 if train_size <= 100 else 2 if train_size <= 300 else 1
    x_arr = np.asarray(x, dtype=np.float32)
    if copies <= 1 or noise <= 0:
        return x_arr, copies
    rng = np.random.default_rng(seed)
    repeated = np.repeat(x_arr, copies, axis=0)
    noisy = repeated + rng.normal(0.0, noise, size=repeated.shape)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32), copies


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def proto(z):
    return l2(np.mean(z, axis=0, keepdims=True))[0]


def split_target_df(df, pretrain_size, support_size=TARGET_SUPPORT_SIZE, test_size=TEST_SIZE, seed=SEED):
    remaining = len(df) - support_size
    n_test = min(test_size, remaining)
    if support_size <= 0 or n_test <= 0:
        return None
    rng = np.random.default_rng(seed + pretrain_size)
    idx = rng.permutation(len(df))
    train_idx = idx[:support_size]
    test_idx = idx[support_size : support_size + n_test]
    return (
        df.iloc[train_idx].copy(),
        df.iloc[train_idx].copy(),
        df.iloc[test_idx].copy(),
        support_size,
        n_test,
    )


def sample_negative_df(all_files, target_name, n_background, n_test, seed=SEED):
    parts = []
    needed = n_background + n_test
    per_file = max(1, int(np.ceil(needed / max(1, len(all_files) - 1))))
    for file_path in all_files:
        if file_path.name == target_name:
            continue
        df = pd.read_parquet(file_path)
        parts.append(df.sample(n=min(len(df), per_file), random_state=seed))
    neg = pd.concat(parts, ignore_index=True)
    if len(neg) < needed:
        raise ValueError(f"Not enough negative samples for {target_name}: need {needed}, got {len(neg)}")
    neg = neg.sample(n=needed, random_state=seed).reset_index(drop=True)
    return neg.iloc[:n_background].copy(), neg.iloc[n_background:].copy()


def sample_negative_x(x_val, n_calib, n_test, seed=SEED):
    needed = n_calib + n_test
    if len(x_val) < needed:
        raise ValueError(f"Not enough base validation negatives: need {needed}, got {len(x_val)}")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x_val), needed, replace=False)
    return np.asarray(x_val.iloc[idx[:n_calib]]), np.asarray(x_val.iloc[idx[n_calib:]])


def _best_threshold_rows(y_true, values, predict_fn, target_precision=TARGET_PRECISION):
    candidates = np.unique(np.quantile(values, np.linspace(0, 1, 1001)))
    best_f1, best_prec, best_acc = None, None, None
    for threshold in candidates:
        row = {"Threshold": float(threshold), **metric_row(y_true, predict_fn(values, threshold))}
        if best_f1 is None or (row["F1"], row["Prec"], row["Rec"], row["Acc"]) > (
            best_f1["F1"],
            best_f1["Prec"],
            best_f1["Rec"],
            best_f1["Acc"],
        ):
            best_f1 = row
        if row["Prec"] >= target_precision:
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

    precision_row = dict(best_prec if best_prec is not None else best_f1)
    precision_row["HitPrecisionTarget"] = best_prec is not None
    precision_row["Threshold_Objective"] = "precision_first"

    f1_row = dict(best_f1)
    f1_row["HitPrecisionTarget"] = f1_row["Prec"] >= target_precision
    f1_row["Threshold_Objective"] = "f1_first"

    acc_row = dict(best_acc)
    acc_row["HitPrecisionTarget"] = acc_row["Prec"] >= target_precision
    acc_row["Threshold_Objective"] = "accuracy_first"
    return [precision_row, f1_row, acc_row]


def choose_thresholds_lower(pos_values, neg_values):
    y_true = np.r_[np.ones(len(pos_values)), np.zeros(len(neg_values))]
    values = np.r_[pos_values, neg_values]
    mean = float(np.mean(pos_values))
    std = float(np.std(pos_values))
    rows = []
    for n_std in STD_GRID:
        threshold = mean + n_std * std
        row = {"Threshold": float(threshold), **metric_row(y_true, (values < threshold).astype(int))}
        row["Threshold_Objective"] = f"support_mean_plus_{n_std:g}std"
        row["HitPrecisionTarget"] = row["Prec"] >= TARGET_PRECISION
        row["Threshold_Method"] = "support_mean_plus_nstd"
        row["N_Std"] = float(n_std)
        rows.append(row)
    return rows


def choose_thresholds_higher(pos_scores, neg_scores):
    y_true = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    scores = np.r_[pos_scores, neg_scores]
    mean = float(np.mean(pos_scores))
    std = float(np.std(pos_scores))
    rows = []
    for n_std in STD_GRID:
        threshold = mean - n_std * std
        row = {"Threshold": float(threshold), **metric_row(y_true, (scores >= threshold).astype(int))}
        row["Threshold_Objective"] = f"support_mean_minus_{n_std:g}std"
        row["HitPrecisionTarget"] = row["Prec"] >= TARGET_PRECISION
        row["Threshold_Method"] = "support_mean_minus_nstd"
        row["N_Std"] = float(n_std)
        rows.append(row)
    return rows


def evaluate_lower(pos_values, neg_values, threshold):
    y_true = np.r_[np.ones(len(pos_values)), np.zeros(len(neg_values))]
    values = np.r_[pos_values, neg_values]
    return metric_row(y_true, (values < threshold).astype(int))


def evaluate_higher(pos_scores, neg_scores, threshold):
    y_true = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    scores = np.r_[pos_scores, neg_scores]
    return metric_row(y_true, (scores >= threshold).astype(int))


def reset_decoder_layers(autoencoder):
    for layer_name in ["dec_hidden", "recon"]:
        layer = autoencoder.get_layer(layer_name)
        for attr in ["kernel", "bias"]:
            var = getattr(layer, attr, None)
            initializer = getattr(layer, f"{attr}_initializer", None)
            if var is not None and initializer is not None:
                var.assign(initializer(var.shape, var.dtype))


def freeze_encoder_train_decoder(models):
    for layer in models.encoder.layers:
        layer.trainable = False
    for layer_name in ["dec_hidden", "recon"]:
        models.autoencoder.get_layer(layer_name).trainable = True


def freeze_decoder_train_encoder(models):
    for layer in models.encoder.layers:
        layer.trainable = True
    for layer_name in ["dec_hidden", "recon"]:
        models.autoencoder.get_layer(layer_name).trainable = False


def build_score_modes(target_errors, base_errors):
    eps = 1e-8
    ratio = target_errors / (base_errors + eps)
    improvement = base_errors - target_errors
    log_improvement = np.log(base_errors + eps) - np.log(target_errors + eps)
    return {
        "raw_mse": -target_errors,
        "mse_ratio": -ratio,
        "mse_improvement": improvement,
        "log_mse_improvement": log_improvement,
    }


def latent_score_modes(z_eval, z_support, bg_protos):
    p_raw = np.mean(z_support, axis=0)
    p_norm = proto(z_support)
    z_eval_norm = l2(z_eval)
    z_support_norm = l2(z_support)
    target_dist = np.linalg.norm(z_eval - p_raw, axis=1)
    target_dist_norm = np.linalg.norm(z_eval_norm - p_norm, axis=1)
    nearest_support_dist_norm = np.min(np.linalg.norm(z_eval_norm[:, None, :] - z_support_norm[None, :, :], axis=2), axis=1)
    support_cos = np.max(z_eval_norm @ z_support_norm.T, axis=1)
    target_cos = z_eval_norm @ p_norm
    bg_cos = np.max(z_eval_norm @ bg_protos.T, axis=1)
    bg_dist = np.min(np.linalg.norm(z_eval_norm[:, None, :] - bg_protos[None, :, :], axis=2), axis=1)
    return {
        "neg_euclidean": -target_dist,
        "neg_norm_euclidean": -target_dist_norm,
        "neg_nearest_support_norm": -nearest_support_dist_norm,
        "support_cosine": support_cos,
        "cosine": target_cos,
        "cosine_margin": target_cos - bg_cos,
        "support_cosine_margin": support_cos - bg_cos,
        "distance_margin": bg_dist - target_dist_norm,
        "nearest_distance_margin": bg_dist - nearest_support_dist_norm,
    }


def sweep_ensemble_thresholds(calib_mse, calib_dist, y_true, support_mse, support_dist, target_precision=TARGET_PRECISION):
    mse_mean = float(np.mean(support_mse))
    mse_std = float(np.std(support_mse))
    dist_mean = float(np.mean(support_dist))
    dist_std = float(np.std(support_dist))
    best_f1, best_prec, best_acc = None, None, None
    for k_mse in np.arange(0.0, 3.01, 0.25):
        threshold_mse = mse_mean + k_mse * mse_std
        for k_dist in np.arange(0.0, 3.01, 0.25):
            threshold_dist = dist_mean + k_dist * dist_std
            y_pred = ((calib_mse < threshold_mse) & (calib_dist < threshold_dist)).astype(int)
            row = {
                **metric_row(y_true, y_pred),
                "Best_k_mse": float(k_mse),
                "Best_k_dist": float(k_dist),
                "Threshold_mse": float(threshold_mse),
                "Threshold_dist": float(threshold_dist),
            }
            if best_f1 is None or (row["F1"], row["Prec"], row["Rec"], row["Acc"]) > (
                best_f1["F1"],
                best_f1["Prec"],
                best_f1["Rec"],
                best_f1["Acc"],
            ):
                best_f1 = row
            if row["Prec"] >= target_precision:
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

    precision_row = dict(best_prec if best_prec is not None else best_f1)
    precision_row["HitPrecisionTarget"] = best_prec is not None
    precision_row["Threshold_Objective"] = "precision_first"

    f1_row = dict(best_f1)
    f1_row["HitPrecisionTarget"] = f1_row["Prec"] >= target_precision
    f1_row["Threshold_Objective"] = "f1_first"

    acc_row = dict(best_acc)
    acc_row["HitPrecisionTarget"] = acc_row["Prec"] >= target_precision
    acc_row["Threshold_Objective"] = "accuracy_first"
    return [precision_row, f1_row, acc_row]


def train_autoencoder(x_train, config, batch_size=32):
    x_tr, x_val = train_test_split(x_train, test_size=0.2, random_state=SEED)
    models = build_conv_dense_autoencoder(
        input_dim=x_train.shape[1],
        encoding_dim=config["z"],
        conv_input_size=20,
        intermediate_dim=config["hidden"],
    )
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    models.autoencoder.fit(
        x_tr,
        x_tr,
        validation_data=(x_val, x_val),
        epochs=config["epochs"],
        batch_size=batch_size,
        callbacks=[EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
        verbose=0,
    )
    return models


def train_shared_base(all_files, config):
    set_seed(SEED)
    target_set = set(TARGET_APPS)
    pretrain_files = [p for p in all_files if p.name not in target_set][:BASE_PRETRAIN_APP_LIMIT]
    if not pretrain_files:
        raise ValueError("No non-target files available for shared base training.")

    train_parts, val_parts, bg_parts = [], [], []
    for p in pretrain_files:
        df = pd.read_parquet(p)
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(len(df))
        n_train = min(len(idx), config["rows"])
        n_val = min(len(idx) - n_train, config["val_rows"])
        n_bg = min(len(idx) - n_train - n_val, config["bg_rows"])
        train_parts.append(df.iloc[idx[:n_train]].copy())
        if n_val > 0:
            val_parts.append(df.iloc[idx[n_train : n_train + n_val]].copy())
        if n_bg > 0:
            bg_parts.append(df.iloc[idx[n_train + n_val : n_train + n_val + n_bg]].copy())

    base_features = make_features(pd.concat(train_parts, ignore_index=True))
    preprocessor = build_and_fit_preprocessor(base_features)
    x_base = preprocessor.fit_transform(base_features)
    x_val = preprocessor.transform(make_features(pd.concat(val_parts, ignore_index=True)))
    models = train_autoencoder(np.asarray(x_base), config)
    base_weights = models.autoencoder.get_weights()

    bg_protos = []
    for df_bg in bg_parts:
        x_bg = preprocessor.transform(make_features(df_bg))
        bg_protos.append(proto(models.encoder.predict(x_bg, verbose=0)))

    return {
        "models": models,
        "preprocessor": preprocessor,
        "x_val": x_val,
        "base_weights": base_weights,
        "bg_protos": np.vstack(bg_protos),
        "config_name": config["name"],
        "pretrain_files": [p.name for p in pretrain_files],
    }


def approach1_run(target_name, split, neg_raw):
    train_df, pos_support_df, pos_test_df, n_support, n_test = split
    neg_bg_df, neg_test_df = neg_raw
    label = app_label(target_name)
    features_train = make_features(train_df)
    preprocessor = build_and_fit_preprocessor(features_train)
    x_train = preprocessor.fit_transform(features_train)

    config = {
        "name": "target_only_z8",
        "epochs": 30 if len(train_df) <= 10 else 20,
        "z": 8,
        "hidden": 64,
    }
    set_seed(SEED)
    models = train_autoencoder(np.asarray(x_train), config, batch_size=min(32, max(4, len(x_train))))

    x_pos_calib = preprocessor.transform(make_features(pos_support_df))
    x_pos_test = preprocessor.transform(make_features(pos_test_df))
    x_neg_calib = preprocessor.transform(make_features(neg_bg_df))
    x_neg_test = preprocessor.transform(make_features(neg_test_df))

    pos_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
    neg_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_neg_calib), metric="mse")
    pos_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
    neg_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_neg_test), metric="mse")
    rows = []
    for threshold_row in choose_thresholds_lower(pos_calib, neg_calib):
        test_metrics = evaluate_lower(pos_test, neg_test, threshold_row["Threshold"])
        rows.append(
            {
                "Approach": "Approach1",
                "App": label,
                "Base_Config": config["name"],
                "Mode": "target_only_autoencoder",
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
                "Target_Support_Size": n_support,
                "Detail_1": f"Pos_MSE={np.mean(pos_test):.6f}",
                "Detail_2": f"Neg_MSE={np.mean(neg_test):.6f}",
                "Detail_3": "Threshold_Method=support_mean_plus_nstd",
            }
        )
    return rows


def approach2_run(target_name, split, neg_raw, base, train_size):
    train_df, pos_support_df, pos_test_df, n_support, n_test = split
    neg_bg_df, neg_test_df = neg_raw
    label = app_label(target_name)
    models = base["models"]
    preprocessor = base["preprocessor"]
    x_support = preprocessor.transform(make_features(train_df))
    x_pos_calib = preprocessor.transform(make_features(pos_support_df))
    x_pos_test = preprocessor.transform(make_features(pos_test_df))
    x_neg_calib = preprocessor.transform(make_features(neg_bg_df))
    x_neg_test = preprocessor.transform(make_features(neg_test_df))

    rows = []
    for decoder_name in ["decoder_finetune"]:
        models.autoencoder.set_weights(base["base_weights"])
        freeze_encoder_train_decoder(models)
        x_train_decoder, copies = augment_few_shot(x_support, n_support)
        models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
        models.autoencoder.fit(x_train_decoder, x_train_decoder, epochs=25, batch_size=16, verbose=0)

        pos_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
        neg_calib = compute_reconstruction_error(models.autoencoder, x_neg_calib, metric="mse")
        pos_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
        neg_test = compute_reconstruction_error(models.autoencoder, x_neg_test, metric="mse")
        for threshold_row in choose_thresholds_lower(pos_calib, neg_calib):
            test_metrics = evaluate_lower(pos_test, neg_test, threshold_row["Threshold"])
            rows.append(
                {
                    "Approach": "Approach2",
                    "App": label,
                    "Base_Config": base["config_name"],
                    "Mode": decoder_name,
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
                    "Target_Support_Size": n_support,
                    "Detail_1": f"Augment_Copies={copies}",
                    "Detail_2": f"MSE_Gap={np.mean(neg_test) - np.mean(pos_test):.6f}",
                    "Detail_3": "Threshold_Method=support_mean_plus_nstd",
                }
            )
    return rows


def approach3_run(target_name, split, neg_raw, base, train_size):
    train_df, pos_support_df, pos_test_df, n_support, n_test = split
    neg_bg_df, neg_test_df = neg_raw
    label = app_label(target_name)
    models = base["models"]
    preprocessor = base["preprocessor"]
    x_support = preprocessor.transform(make_features(train_df))
    x_pos_calib = preprocessor.transform(make_features(pos_support_df))
    x_pos_test = preprocessor.transform(make_features(pos_test_df))
    x_neg_calib = preprocessor.transform(make_features(neg_bg_df))
    x_neg_test = preprocessor.transform(make_features(neg_test_df))

    models.autoencoder.set_weights(base["base_weights"])
    freeze_encoder_train_decoder(models)
    x_train_decoder, copies = augment_few_shot(x_support, n_support)
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    models.autoencoder.fit(x_train_decoder, x_train_decoder, epochs=25, batch_size=16, verbose=0)

    freeze_decoder_train_encoder(models)
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(TINY_ENCODER_LR), loss="mse")
    models.autoencoder.fit(x_train_decoder, x_train_decoder, epochs=TINY_ENCODER_EPOCHS, batch_size=16, verbose=0)

    pos_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
    neg_calib = compute_reconstruction_error(models.autoencoder, x_neg_calib, metric="mse")
    pos_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
    neg_test = compute_reconstruction_error(models.autoencoder, x_neg_test, metric="mse")

    rows = []
    for threshold_row in choose_thresholds_lower(pos_calib, neg_calib):
        test_metrics = evaluate_lower(pos_test, neg_test, threshold_row["Threshold"])
        rows.append(
            {
                "Approach": "Approach3",
                "App": label,
                "Base_Config": base["config_name"],
                "Mode": "decoder_finetune_tiny_encoder",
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
                "Target_Support_Size": n_support,
                "Detail_1": f"Augment_Copies={copies}",
                "Detail_2": f"MSE_Gap={np.mean(neg_test) - np.mean(pos_test):.6f}",
                "Detail_3": f"Tiny_Encoder_LR={TINY_ENCODER_LR:.1e}",
                "Detail_4": f"Tiny_Encoder_Epochs={TINY_ENCODER_EPOCHS}",
                "Detail_5": "Threshold_Method=support_mean_plus_nstd",
            }
        )
    return rows


def approach35_run(target_name, split, neg_raw, base, train_size):
    train_df, pos_support_df, pos_test_df, n_support, n_test = split
    neg_bg_df, neg_test_df = neg_raw
    label = app_label(target_name)
    models = base["models"]
    preprocessor = base["preprocessor"]
    x_support = preprocessor.transform(make_features(train_df))
    x_pos_calib = preprocessor.transform(make_features(pos_support_df))
    x_pos_test = preprocessor.transform(make_features(pos_test_df))
    x_neg_calib = preprocessor.transform(make_features(neg_bg_df))
    x_neg_test = preprocessor.transform(make_features(neg_test_df))

    models.autoencoder.set_weights(base["base_weights"])
    base_pos_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
    base_neg_calib = compute_reconstruction_error(models.autoencoder, x_neg_calib, metric="mse")
    base_pos_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
    base_neg_test = compute_reconstruction_error(models.autoencoder, x_neg_test, metric="mse")

    models.autoencoder.set_weights(base["base_weights"])
    reset_decoder_layers(models.autoencoder)
    freeze_encoder_train_decoder(models)
    x_train_decoder, copies = augment_few_shot(x_support, n_support)
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    models.autoencoder.fit(x_train_decoder, x_train_decoder, epochs=40, batch_size=16, verbose=0)

    target_pos_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
    target_neg_calib = compute_reconstruction_error(models.autoencoder, x_neg_calib, metric="mse")
    target_pos_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
    target_neg_test = compute_reconstruction_error(models.autoencoder, x_neg_test, metric="mse")

    calib_modes = build_score_modes(
        np.r_[target_pos_calib, target_neg_calib],
        np.r_[base_pos_calib, base_neg_calib],
    )
    test_modes = build_score_modes(
        np.r_[target_pos_test, target_neg_test],
        np.r_[base_pos_test, base_neg_test],
    )
    rows = []
    n_pos_support = len(target_pos_calib)
    n_pos_test = len(target_pos_test)
    for mode_name in calib_modes:
        calib_scores = calib_modes[mode_name]
        test_scores = test_modes[mode_name]
        for threshold_row in choose_thresholds_higher(calib_scores[:n_pos_support], calib_scores[n_pos_support:]):
            test_metrics = evaluate_higher(test_scores[:n_pos_test], test_scores[n_pos_test:], threshold_row["Threshold"])
            rows.append(
                {
                    "Approach": "Approach3_5",
                    "App": label,
                    "Base_Config": base["config_name"],
                    "Mode": mode_name,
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
                    "Target_Support_Size": n_support,
                    "Detail_1": f"Augment_Copies={copies}",
                    "Detail_2": f"Target_MSE_Gap={np.mean(target_neg_test) - np.mean(target_pos_test):.6f}",
                    "Detail_3": f"Base_Pos_MSE={np.mean(base_pos_test):.6f}",
                    "Detail_4": f"Base_Neg_MSE={np.mean(base_neg_test):.6f}",
                    "Detail_5": "Threshold_Method=support_mean_minus_nstd",
                }
            )
    return rows


def approach4_run(target_name, split, neg_raw, base, train_size):
    train_df, pos_support_df, pos_test_df, n_support, n_test = split
    neg_bg_df, neg_test_df = neg_raw
    label = app_label(target_name)
    models = base["models"]
    models.autoencoder.set_weights(base["base_weights"])
    preprocessor = base["preprocessor"]
    bg_protos = base["bg_protos"]

    x_support = preprocessor.transform(make_features(train_df))
    x_pos_calib = preprocessor.transform(make_features(pos_support_df))
    x_pos_test = preprocessor.transform(make_features(pos_test_df))
    x_neg_calib = preprocessor.transform(make_features(neg_bg_df))
    x_neg_test = preprocessor.transform(make_features(neg_test_df))

    x_calib = np.vstack([np.asarray(x_pos_calib), x_neg_calib])
    x_test = np.vstack([np.asarray(x_pos_test), x_neg_test])
    y_calib = np.r_[np.ones(n_support), np.zeros(len(x_neg_calib))]

    z_support = models.encoder.predict(np.asarray(x_support), verbose=0)
    z_calib = models.encoder.predict(x_calib, verbose=0)
    z_test = models.encoder.predict(x_test, verbose=0)

    rows = []
    for mode_name, calib_scores in latent_score_modes(z_calib, z_support, bg_protos).items():
        test_scores = latent_score_modes(z_test, z_support, bg_protos)[mode_name]
        for threshold_row in choose_thresholds_higher(calib_scores[:n_support], calib_scores[n_support:]):
            test_metrics = evaluate_higher(test_scores[:n_test], test_scores[n_test:], threshold_row["Threshold"])
            rows.append(
                {
                    "Approach": "Approach4",
                    "App": label,
                    "Base_Config": base["config_name"],
                    "Mode": mode_name,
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
                    "Target_Support_Size": n_support,
                    "Detail_1": "latent_score",
                    "Detail_2": "Threshold_Method=support_mean_minus_nstd",
                }
            )

    target_proto = np.mean(z_support, axis=0)
    calib_mse = compute_reconstruction_error(models.autoencoder, x_calib, metric="mse")
    test_mse = compute_reconstruction_error(models.autoencoder, x_test, metric="mse")
    support_mse = compute_reconstruction_error(models.autoencoder, np.asarray(x_support), metric="mse")
    calib_dist = np.linalg.norm(z_calib - target_proto, axis=1)
    test_dist = np.linalg.norm(z_test - target_proto, axis=1)
    support_dist = np.linalg.norm(z_support - target_proto, axis=1)
    for ensemble_row in sweep_ensemble_thresholds(calib_mse, calib_dist, y_calib, support_mse, support_dist):
        y_test_pred = ((test_mse < ensemble_row["Threshold_mse"]) & (test_dist < ensemble_row["Threshold_dist"])).astype(int)
        test_metrics = metric_row(np.r_[np.ones(n_test), np.zeros(len(x_neg_test))], y_test_pred)
        rows.append(
            {
                "Approach": "Approach4",
                "App": label,
                "Base_Config": base["config_name"],
                "Mode": "mse_and_distance_ensemble",
                "Threshold_Objective": ensemble_row["Threshold_Objective"],
                "Threshold": np.nan,
                "HitPrecisionTarget": ensemble_row["HitPrecisionTarget"],
                "Test_Acc": test_metrics["Acc"],
                "Test_Prec": test_metrics["Prec"],
                "Test_Rec": test_metrics["Rec"],
                "Test_F1": test_metrics["F1"],
                "Calib_Acc": ensemble_row["Acc"],
                "Calib_Prec": ensemble_row["Prec"],
                "Calib_Rec": ensemble_row["Rec"],
                "Calib_F1": ensemble_row["F1"],
                "Target_Support_Size": n_support,
                "Detail_1": f"k_mse={ensemble_row['Best_k_mse']:.2f}",
                "Detail_2": f"k_dist={ensemble_row['Best_k_dist']:.2f}",
                "Detail_3": f"Threshold_mse={ensemble_row['Threshold_mse']:.6f}",
                "Detail_4": f"Threshold_dist={ensemble_row['Threshold_dist']:.6f}",
                "Detail_5": "Threshold_Method=support_vs_negative_background",
            }
        )
    return rows


def select_best_trials(trials, objective="calib_f1"):
    key_cols = ["Approach", "Train_Size", "App"]
    sort_map = {
        "calib_f1": ["Calib_F1", "Calib_Acc", "Calib_Prec", "Calib_Rec"],
        "calib_acc": ["Calib_Acc", "Calib_F1", "Calib_Prec", "Calib_Rec"],
    }
    sort_cols = sort_map[objective]
    best_rows = []
    for _, group in trials.groupby(key_cols):
        best_rows.append(group.sort_values(sort_cols, ascending=False).iloc[0])
    return pd.DataFrame(best_rows).sort_values(key_cols)


def print_summary(best):
    summary = (
        best.groupby(["Approach", "Train_Size"], as_index=False)[["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]]
        .mean()
        .sort_values(["Approach", "Train_Size"])
    )
    print("\nTraining size vs mean metrics")
    print("Approach    | Train | Acc     | Prec    | Rec     | F1")
    print("-" * 62)
    for _, row in summary.iterrows():
        print(
            f"{row['Approach']:<11} | {int(row['Train_Size']):>5} | "
            f"{pct(row['Test_Acc']):>7} | {pct(row['Test_Prec']):>7} | "
            f"{pct(row['Test_Rec']):>7} | {pct(row['Test_F1']):>7}"
        )

    print("\nBest condition per approach by mean F1")
    print("Approach    | Train | Acc     | Prec    | Rec     | F1")
    print("-" * 62)
    for approach, group in summary.groupby("Approach"):
        row = group.sort_values(["Test_F1", "Test_Acc", "Test_Prec"], ascending=False).iloc[0]
        print(
            f"{approach:<11} | {int(row['Train_Size']):>5} | "
            f"{pct(row['Test_Acc']):>7} | {pct(row['Test_Prec']):>7} | "
            f"{pct(row['Test_Rec']):>7} | {pct(row['Test_F1']):>7}"
        )

    print("\nDetails: best mode per app/train size")
    print("Approach    | Train | App                         | Base Config        | Mode                         | Objective       | Acc     | F1")
    print("-" * 145)
    for _, row in best.sort_values(["Approach", "Train_Size", "App"]).iterrows():
        print(
            f"{row['Approach']:<11} | {int(row['Train_Size']):>5} | {row['App']:<27} | "
            f"{row.get('Base_Config', ''):<18} | {row['Mode']:<28} | {row['Threshold_Objective']:<15} | "
            f"{pct(row['Test_Acc']):>7} | {pct(row['Test_F1']):>7}"
        )
    return summary


def save_outputs(trials, best_f1, summary_f1, best_acc, summary_acc, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_cols = [
        "Test_Acc",
        "Test_Prec",
        "Test_Rec",
        "Test_F1",
        "Calib_Acc",
        "Calib_Prec",
        "Calib_Rec",
        "Calib_F1",
    ]
    add_percent_columns(trials, metric_cols).to_csv(out_dir / "all_trials.csv", index=False)
    add_percent_columns(best_f1, metric_cols).to_csv(out_dir / "best_by_app_train_size.csv", index=False)
    add_percent_columns(summary_f1, ["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]).to_csv(
        out_dir / "train_size_summary.csv",
        index=False,
    )
    add_percent_columns(best_acc, metric_cols).to_csv(out_dir / "best_by_app_train_size_accuracy_selected.csv", index=False)
    add_percent_columns(summary_acc, ["Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]).to_csv(
        out_dir / "train_size_summary_accuracy_selected.csv",
        index=False,
    )


def main():
    dataset_dir = Path("apps_dataset")
    out_dir = Path(__file__).resolve().parent / "results_strict_fewshot_std_threshold"
    if not dataset_dir.exists():
        raise FileNotFoundError("Expected apps_dataset directory. Run check_apps_number.py first if needed.")

    all_files = sorted(dataset_dir.glob("*.parquet"))
    target_files = [dataset_dir / name for name in TARGET_APPS]
    missing = [p.name for p in target_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing target app files: {missing}")

    all_rows = []
    for train_size in TRAIN_SIZES:
        print(f"\nRunning train size: {train_size}")
        base_config = base_config_for_train_size(train_size)
        print(f"  Training shared general AE: {base_config['name']}", flush=True)
        base = train_shared_base(all_files, base_config)
        for target_file in target_files:
            target_name = target_file.name
            target_df = pd.read_parquet(target_file)
            split = split_target_df(target_df, train_size)
            if split is None:
                print(f"Skipping {target_name} at train size {train_size}: not enough target samples")
                continue

            _, _, _, n_support, n_test = split
            neg_raw = sample_negative_df(all_files, target_name, NEG_BACKGROUND_SIZE, n_test, seed=SEED + train_size)
            print(
                f"  {app_label(target_name)}: pretrain_rows={train_size}, "
                f"target_support={n_support}, test pos-neg={n_test}/{n_test}",
                flush=True,
            )

            method_rows = []
            method_rows.extend(approach1_run(target_name, split, neg_raw))
            method_rows.extend(approach2_run(target_name, split, neg_raw, base, train_size))
            method_rows.extend(approach3_run(target_name, split, neg_raw, base, train_size))
            method_rows.extend(approach35_run(target_name, split, neg_raw, base, train_size))
            method_rows.extend(approach4_run(target_name, split, neg_raw, base, train_size))
            for row in method_rows:
                row["Train_Size"] = train_size
                row["Pretrain_Rows_Per_App"] = train_size
                row.setdefault("Target_Support_Size", n_support)
                row.setdefault("Eval_Pos", n_test)
                row.setdefault("Eval_Neg", n_test)
            all_rows.extend(method_rows)

    trials = pd.DataFrame(all_rows)
    best_f1 = select_best_trials(trials, objective="calib_f1")
    print("\n=== Selected by calibration F1 ===")
    summary_f1 = print_summary(best_f1)

    best_acc = select_best_trials(trials, objective="calib_acc")
    print("\n=== Selected by calibration accuracy ===")
    summary_acc = print_summary(best_acc)

    save_outputs(trials, best_f1, summary_f1, best_acc, summary_acc, out_dir)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
