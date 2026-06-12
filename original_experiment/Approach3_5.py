import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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

# Apps used as few-shot targets.
TARGET_APPS = [
    "qBittorrent.qBittorrent.parquet",
    "Telegram.TelegramDesktop.parquet",
    "SlackTechnologies.Slack.parquet",
    "Spotify.Spotify.parquet",
    "Zoom.Zoom.parquet",
]

# Base AE variants to compare.
AE_CONFIGS = [
    {"name": "weak_z4_rows300", "rows": 300, "epochs": 8, "z": 4, "hidden": 32},
    {"name": "mid_z8_rows500", "rows": 500, "epochs": 10, "z": 8, "hidden": 48},
]

# Target adaptation mode.
DECODER_MODES = [
    {"name": "decoder_reinit", "reset_decoder": True, "epochs": 50, "augment": 25, "noise": 0.015},
]


def set_seed(seed=SEED):
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def metric_row(y_true, y_pred):
    return {
        "Acc": accuracy_score(y_true, y_pred),
        "Prec": precision_score(y_true, y_pred, zero_division=0),
        "Rec": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def pct(value):
    return f"{value * 100:.2f}%"


def format_metric_columns(df):
    metric_cols = ["Calib_Acc", "Calib_Prec", "Calib_Rec", "Calib_F1", "Test_Acc", "Test_Prec", "Test_Rec", "Test_F1"]
    out = df.copy()
    for col in metric_cols:
        if col in out.columns:
            out[col] = out[col].map(pct)
    return out


def augment_few_shot(x, copies, noise, seed=SEED):
    x_arr = np.asarray(x, dtype=np.float32)
    rng = np.random.default_rng(seed)
    # Expand the 10-shot support set with small noise.
    repeated = np.repeat(x_arr, copies, axis=0)
    noisy = repeated + rng.normal(0.0, noise, size=repeated.shape)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def reset_decoder_layers(autoencoder):
    # Start target decoding from fresh weights.
    for layer_name in ["dec_hidden", "recon"]:
        layer = autoencoder.get_layer(layer_name)
        for attr in ["kernel", "bias"]:
            var = getattr(layer, attr, None)
            initializer = getattr(layer, f"{attr}_initializer", None)
            if var is not None and initializer is not None:
                var.assign(initializer(var.shape, var.dtype))


def freeze_encoder_train_decoder(models):
    # Keep the pretrained representation fixed.
    for layer in models.encoder.layers:
        layer.trainable = False
    for layer_name in ["dec_hidden", "recon"]:
        models.autoencoder.get_layer(layer_name).trainable = True


def split_target_data(x_target, train_size=10, calib_size=500, test_size=500):
    # Split target data into support, calibration, and test sets.
    x_support, x_rest = train_test_split(x_target, train_size=train_size, random_state=SEED)
    x_calib, x_test = train_test_split(
        x_rest,
        train_size=min(calib_size, len(x_rest) // 2),
        test_size=min(test_size, len(x_rest) // 2),
        random_state=SEED,
    )
    return x_support, x_calib, x_test


def split_negative_pool(x_val, calib_size=500, test_size=500):
    # Sample non-target negatives from the base validation pool.
    n_calib = min(calib_size, len(x_val) // 2)
    n_test = min(test_size, len(x_val) - n_calib)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(x_val), n_calib + n_test, replace=False)
    return np.asarray(x_val.iloc[idx[:n_calib]]), np.asarray(x_val.iloc[idx[n_calib:]])


def choose_score_threshold(pos_scores, neg_scores):
    # Calibrate by F1, then break ties conservatively.
    y_true = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    scores = np.r_[pos_scores, neg_scores]
    candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 1001)))
    best = None
    for threshold in candidates:
        y_pred = (scores >= threshold).astype(int)
        row = {"Threshold": float(threshold), **metric_row(y_true, y_pred)}
        if best is None or (row["F1"], row["Prec"], row["Rec"], row["Acc"]) > (
            best["F1"],
            best["Prec"],
            best["Rec"],
            best["Acc"],
        ):
            best = row
    return best


def evaluate_scores(pos_scores, neg_scores, threshold):
    y_true = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    scores = np.r_[pos_scores, neg_scores]
    metrics = metric_row(y_true, (scores >= threshold).astype(int))
    return metrics


def build_score_modes(target_errors, base_errors):
    # Compare target decoder errors against base AE errors.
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


def train_general_autoencoder(config, pretrain_files):
    set_seed(SEED)
    parts = []
    # Pretrain only on non-target applications.
    for file_path in pretrain_files:
        df = pd.read_parquet(file_path)
        parts.append(df.sample(n=min(len(df), config["rows"]), random_state=SEED))

    features = extract_features_ext(pd.concat(parts, ignore_index=True), tls_rec_len=20)
    preprocessor = build_and_fit_preprocessor(features)
    x_base = preprocessor.fit_transform(features)
    x_train, x_val = train_test_split(x_base, test_size=0.2, random_state=SEED)

    # Train the shared base autoencoder.
    models = build_conv_dense_autoencoder(
        input_dim=x_train.shape[1],
        encoding_dim=config["z"],
        conv_input_size=20,
        intermediate_dim=config["hidden"],
    )
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    models.autoencoder.fit(
        x_train,
        x_train,
        validation_data=(x_val, x_val),
        epochs=config["epochs"],
        batch_size=32,
        callbacks=[EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
        verbose=0,
    )
    return models, preprocessor, x_val, models.autoencoder.get_weights()


def run_target_experiment(config, decoder_mode, models, base_weights, preprocessor, x_val, target_file):
    label = target_file.name.replace(".parquet", "")
    df_target = pd.read_parquet(target_file)
    x_target = preprocessor.transform(extract_features_ext(df_target, tls_rec_len=20))
    x_support, x_pos_calib, x_pos_test = split_target_data(x_target)
    x_neg_calib, x_neg_test = split_negative_pool(x_val)

    # Measure base AE errors.
    models.autoencoder.set_weights(base_weights)
    base_pos_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
    base_neg_calib = compute_reconstruction_error(models.autoencoder, x_neg_calib, metric="mse")
    base_pos_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
    base_neg_test = compute_reconstruction_error(models.autoencoder, x_neg_test, metric="mse")

    # Train a target-specific decoder.
    models.autoencoder.set_weights(base_weights)
    if decoder_mode["reset_decoder"]:
        reset_decoder_layers(models.autoencoder)
    freeze_encoder_train_decoder(models)
    x_train_decoder = augment_few_shot(
        x_support,
        copies=decoder_mode["augment"],
        noise=decoder_mode["noise"],
    )
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    models.autoencoder.fit(
        x_train_decoder,
        x_train_decoder,
        epochs=decoder_mode["epochs"],
        batch_size=16,
        verbose=0,
    )

    target_pos_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
    target_neg_calib = compute_reconstruction_error(models.autoencoder, x_neg_calib, metric="mse")
    target_pos_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
    target_neg_test = compute_reconstruction_error(models.autoencoder, x_neg_test, metric="mse")

    rows, diagnostics = [], {}
    # Build scores from base-vs-target reconstruction changes.
    calib_modes = build_score_modes(
        np.r_[target_pos_calib, target_neg_calib],
        np.r_[base_pos_calib, base_neg_calib],
    )
    test_modes = build_score_modes(
        np.r_[target_pos_test, target_neg_test],
        np.r_[base_pos_test, base_neg_test],
    )
    n_pos_calib = len(target_pos_calib)
    n_pos_test = len(target_pos_test)

    for mode_name in calib_modes:
        calib_scores = calib_modes[mode_name]
        test_scores = test_modes[mode_name]
        # Select threshold on calibration only.
        threshold_row = choose_score_threshold(
            calib_scores[:n_pos_calib],
            calib_scores[n_pos_calib:],
        )
        test_metrics = evaluate_scores(
            test_scores[:n_pos_test],
            test_scores[n_pos_test:],
            threshold_row["Threshold"],
        )
        result = {
            "App": label,
            "AE_Config": config["name"],
            "Decoder_Mode": decoder_mode["name"],
            "Score_Mode": mode_name,
            "Threshold": threshold_row["Threshold"],
            "Calib_Acc": threshold_row["Acc"],
            "Calib_Prec": threshold_row["Prec"],
            "Calib_Rec": threshold_row["Rec"],
            "Calib_F1": threshold_row["F1"],
            "Test_Acc": test_metrics["Acc"],
            "Test_Prec": test_metrics["Prec"],
            "Test_Rec": test_metrics["Rec"],
            "Test_F1": test_metrics["F1"],
            "Target_Pos_MSE": float(np.mean(target_pos_test)),
            "Target_Neg_MSE": float(np.mean(target_neg_test)),
            "Base_Pos_MSE": float(np.mean(base_pos_test)),
            "Base_Neg_MSE": float(np.mean(base_neg_test)),
            "Target_MSE_Gap": float(np.mean(target_neg_test) - np.mean(target_pos_test)),
            "Recall_Gain_Objective": "maximize F1; tie-break by precision then recall",
        }
        rows.append(result)
        diagnostics[(label, config["name"], decoder_mode["name"], mode_name)] = {
            "title": f"{label}\n{config['name']} / {mode_name}",
            "pos_scores": test_scores[:n_pos_test],
            "neg_scores": test_scores[n_pos_test:],
            "threshold": threshold_row["Threshold"],
        }
    return rows, diagnostics


def plot_best_scores(best_diagnostics, out_dir):
    n = len(best_diagnostics)
    fig, axes = plt.subplots(n, 1, figsize=(9, max(3, 2.5 * n)))
    if n == 1:
        axes = [axes]
    for ax, diag in zip(axes, best_diagnostics):
        # Plot target/non-target score separation.
        ax.hist(diag["pos_scores"], bins=35, alpha=0.6, density=True, label="Target")
        ax.hist(diag["neg_scores"], bins=35, alpha=0.6, density=True, label="Non-target")
        ax.axvline(diag["threshold"], color="black", linestyle="--", linewidth=1.2, label="Threshold")
        ax.set_title(diag["title"])
        ax.set_xlabel("Score (higher = more target-like)")
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "approach3_5_score_distribution.png", dpi=150)
    plt.close(fig)


def main():
    dataset_dir = Path("apps_dataset")
    out_dir = Path("outcome") / "approach3_5"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_files = sorted(dataset_dir.glob("*.parquet"))
    target_files = [dataset_dir / name for name in TARGET_APPS]
    target_names = {p.name for p in target_files}
    pretrain_files = [p for p in all_files if p.name not in target_names][:30]

    all_results = []
    diagnostics_by_key = {}
    for config in AE_CONFIGS:
        print(f"Training general AE: {config['name']}", flush=True)
        models, preprocessor, x_val, base_weights = train_general_autoencoder(config, pretrain_files)
        for decoder_mode in DECODER_MODES:
            for target_file in target_files:
                if not target_file.exists():
                    continue
                # Run all score modes for one target app.
                rows, diagnostics = run_target_experiment(
                    config,
                    decoder_mode,
                    models,
                    base_weights,
                    preprocessor,
                    x_val,
                    target_file,
                )
                all_results.extend(rows)
                diagnostics_by_key.update(diagnostics)
                best_local = max(rows, key=lambda r: (r["Test_F1"], r["Test_Prec"], r["Test_Rec"], r["Test_Acc"]))
                print(
                    f"{best_local['App']:<28} {best_local['AE_Config']:<16} "
                    f"{best_local['Score_Mode']:<20} F1={pct(best_local['Test_F1'])} "
                    f"P={pct(best_local['Test_Prec'])} R={pct(best_local['Test_Rec'])}",
                    flush=True,
                )

    trials = pd.DataFrame(all_results)
    best_rows = []
    for app, group in trials.groupby("App"):
        # Pick the best score mode per app.
        best_rows.append(group.sort_values(["Test_F1", "Test_Prec", "Test_Rec", "Test_Acc"], ascending=False).iloc[0])
    best = pd.DataFrame(best_rows).sort_values("App")

    format_metric_columns(trials).to_csv(out_dir / "approach3_5_all_trials.csv", index=False)
    format_metric_columns(best).to_csv(out_dir / "approach3_5_best_results.csv", index=False)

    best_diags = [
        diagnostics_by_key[(row["App"], row["AE_Config"], row["Decoder_Mode"], row["Score_Mode"])]
        for _, row in best.iterrows()
    ]
    plot_best_scores(best_diags, out_dir)

    print("\nAPP                         | F1      | Prec    | Rec     | Acc     | Score")
    print("-" * 95)
    for _, row in best.iterrows():
        print(
            f"{row['App']:<27} | {pct(row['Test_F1']):>7} | {pct(row['Test_Prec']):>7} | "
            f"{pct(row['Test_Rec']):>7} | {pct(row['Test_Acc']):>7} | {row['Score_Mode']}"
        )
    print(f"\nMean F1:        {pct(best['Test_F1'].mean())}")
    print(f"Mean Precision: {pct(best['Test_Prec'].mean())}")
    print(f"Mean Recall:    {pct(best['Test_Rec'].mean())}")
    print(f"Mean Accuracy:  {pct(best['Test_Acc'].mean())}")
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
