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
TARGET_PRECISION = 0.85
TINY_ENCODER_LR = 1e-5
TINY_ENCODER_EPOCHS = 3
TARGET_APPS = [
    "qBittorrent.qBittorrent.parquet",
    "Telegram.TelegramDesktop.parquet",
    "SlackTechnologies.Slack.parquet",
    "Spotify.Spotify.parquet",
    "Zoom.Zoom.parquet",
]
TRAIN_SIZE = 10

AE_CONFIGS = [
    {"name": f"general_z8_rows{TRAIN_SIZE}", "rows": TRAIN_SIZE, "epochs": 10, "z": 8, "hidden": 64},
]

DECODER_MODES = [
    {"name": "decoder_finetune_tiny_encoder", "reset_decoder": False, "epochs": 30, "augment": 15, "noise": 0.01},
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
    if copies <= 1 or noise <= 0:
        return x_arr
    rng = np.random.default_rng(seed)
    repeated = np.repeat(x_arr, copies, axis=0)
    noisy = repeated + rng.normal(0.0, noise, size=repeated.shape)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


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


def split_target_data(x_target, train_size=TRAIN_SIZE, calib_size=500, test_size=500):
    x_support, x_rest = train_test_split(x_target, train_size=train_size, random_state=SEED)
    x_calib, x_test = train_test_split(
        x_rest,
        train_size=min(calib_size, len(x_rest) // 2),
        test_size=min(test_size, len(x_rest) // 2),
        random_state=SEED,
    )
    return x_support, x_calib, x_test


def split_negative_pool(x_val, calib_size=500, test_size=500):
    n_calib = min(calib_size, len(x_val) // 2)
    n_test = min(test_size, len(x_val) - n_calib)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(x_val), n_calib + n_test, replace=False)
    x_neg_calib = np.asarray(x_val.iloc[idx[:n_calib]])
    x_neg_test = np.asarray(x_val.iloc[idx[n_calib:]])
    return x_neg_calib, x_neg_test





def evaluate_with_threshold(pos_errors, neg_errors, threshold):
    y_true = np.r_[np.ones(len(pos_errors)), np.zeros(len(neg_errors))]
    errors = np.r_[pos_errors, neg_errors]
    y_pred = (errors < threshold).astype(int)
    return metric_row(y_true, y_pred)


def train_general_autoencoder(config, pretrain_files):
    set_seed(SEED)
    parts = []
    for file_path in pretrain_files:
        df = pd.read_parquet(file_path)
        parts.append(df.sample(n=min(len(df), config["rows"]), random_state=SEED))

    features = extract_features_ext(pd.concat(parts, ignore_index=True), tls_rec_len=20)
    preprocessor = build_and_fit_preprocessor(features)
    x_base = preprocessor.fit_transform(features)
    x_train, x_val = train_test_split(x_base, test_size=0.2, random_state=SEED)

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
    models.autoencoder.set_weights(base_weights)
    if decoder_mode["reset_decoder"]:
        reset_decoder_layers(models.autoencoder)
    freeze_encoder_train_decoder(models)

    df_target = pd.read_parquet(target_file)
    x_target = preprocessor.transform(extract_features_ext(df_target, tls_rec_len=20))
    x_support, x_pos_calib, x_pos_test = split_target_data(x_target)
    x_neg_calib, x_neg_test = split_negative_pool(x_val)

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

    freeze_decoder_train_encoder(models)
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(TINY_ENCODER_LR), loss="mse")
    models.autoencoder.fit(
        x_train_decoder,
        x_train_decoder,
        epochs=TINY_ENCODER_EPOCHS,
        batch_size=16,
        verbose=0,
    )

    pos_calib_errors = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
    neg_calib_errors = compute_reconstruction_error(models.autoencoder, x_neg_calib, metric="mse")
    threshold_row = choose_threshold(pos_calib_errors, neg_calib_errors)

    pos_test_errors = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
    neg_test_errors = compute_reconstruction_error(models.autoencoder, x_neg_test, metric="mse")
    test_metrics = evaluate_with_threshold(pos_test_errors, neg_test_errors, threshold_row["Threshold"])

    result = {
        "App": label,
        "AE_Config": config["name"],
        "Decoder_Mode": decoder_mode["name"],
        "Threshold": threshold_row["Threshold"],
        "Calib_Acc": threshold_row["Acc"],
        "Calib_Prec": threshold_row["Prec"],
        "Calib_Rec": threshold_row["Rec"],
        "Calib_F1": threshold_row["F1"],
        "Test_Acc": test_metrics["Acc"],
        "Test_Prec": test_metrics["Prec"],
        "Test_Rec": test_metrics["Rec"],
        "Test_F1": test_metrics["F1"],
        "HitPrecisionTarget": threshold_row["HitPrecisionTarget"],
        "BestBy": threshold_row["BestBy"],
        "Pos_Error_Mean": float(np.mean(pos_test_errors)),
        "Neg_Error_Mean": float(np.mean(neg_test_errors)),
        "Error_Gap_NegMinusPos": float(np.mean(neg_test_errors) - np.mean(pos_test_errors)),
        "Tiny_Encoder_LR": TINY_ENCODER_LR,
        "Tiny_Encoder_Epochs": TINY_ENCODER_EPOCHS,
    }
    diagnostics = {
        "app": label,
        "pos_errors": pos_test_errors,
        "neg_errors": neg_test_errors,
        "threshold": threshold_row["Threshold"],
        "title": f"{label}\n{config['name']} / {decoder_mode['name']}",
    }
    return result, diagnostics


def plot_best_distributions(best_diagnostics, out_dir):
    n = len(best_diagnostics)
    fig, axes = plt.subplots(n, 1, figsize=(9, max(3, 2.5 * n)))
    if n == 1:
        axes = [axes]
    for ax, diag in zip(axes, best_diagnostics):
        ax.hist(diag["pos_errors"], bins=35, alpha=0.6, density=True, label="Target")
        ax.hist(diag["neg_errors"], bins=35, alpha=0.6, density=True, label="Non-target")
        ax.axvline(diag["threshold"], color="black", linestyle="--", linewidth=1.2, label="Threshold")
        ax.set_title(diag["title"])
        ax.set_xlabel("MSE reconstruction error")
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "approach3_mse_distribution.png", dpi=150)
    plt.close(fig)


def main():
    dataset_dir = Path("apps_dataset")
    out_dir = Path("outcome") / "approach3"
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
                result, diagnostics = run_target_experiment(
                    config,
                    decoder_mode,
                    models,
                    base_weights,
                    preprocessor,
                    x_val,
                    target_file,
                )
                all_results.append(result)
                diagnostics_by_key[(result["App"], result["AE_Config"], result["Decoder_Mode"])] = diagnostics
                print(
                    f"{result['App']:<28} {result['AE_Config']:<16} {result['Decoder_Mode']:<16} "
                    f"F1={pct(result['Test_F1'])} P={pct(result['Test_Prec'])} "
                    f"R={pct(result['Test_Rec'])} Gap={result['Error_Gap_NegMinusPos']:.6f}",
                    flush=True,
                )

    trials = pd.DataFrame(all_results)
    best_rows = []
    for app, group in trials.groupby("App"):
        hit = group[group["HitPrecisionTarget"]]
        pool = hit if not hit.empty else group
        best_rows.append(pool.sort_values(["Test_F1", "Test_Prec", "Test_Rec"], ascending=False).iloc[0])
    best = pd.DataFrame(best_rows).sort_values("App")

    format_metric_columns(trials).to_csv(out_dir / "approach3_all_trials.csv", index=False)
    format_metric_columns(best).to_csv(out_dir / "approach3_best_results.csv", index=False)

    best_diags = [
        diagnostics_by_key[(row["App"], row["AE_Config"], row["Decoder_Mode"])]
        for _, row in best.iterrows()
    ]
    plot_best_distributions(best_diags, out_dir)

    print("\nAPP                         | F1      | Prec    | Rec     | Acc     | Gap      | Config / Decoder")
    print("-" * 110)
    for _, row in best.iterrows():
        print(
            f"{row['App']:<27} | {pct(row['Test_F1']):>7} | {pct(row['Test_Prec']):>7} | "
            f"{pct(row['Test_Rec']):>7} | {pct(row['Test_Acc']):>7} | {row['Error_Gap_NegMinusPos']:+.6f} | "
            f"{row['AE_Config']} / {row['Decoder_Mode']}"
        )
    print(f"\nMean F1:        {pct(best['Test_F1'].mean())}")
    print(f"Mean Precision: {pct(best['Test_Prec'].mean())}")
    print(f"Mean Recall:    {pct(best['Test_Rec'].mean())}")
    print(f"Mean Accuracy:  {pct(best['Test_Acc'].mean())}")
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
