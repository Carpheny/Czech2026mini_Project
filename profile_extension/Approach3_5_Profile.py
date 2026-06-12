import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "original_experiment"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from autoencoder.calibration import compute_reconstruction_error  # noqa: E402
from CompareApproaches import (  # noqa: E402
    app_label,
    augment_few_shot,
    build_score_modes,
    choose_thresholds_higher,
    evaluate_higher,
    freeze_encoder_train_decoder,
    make_features,
    reset_decoder_layers,
)
from ProfileUtils import aggregate_and_evaluate  # noqa: E402


def approach35_profile_run(target_name, split, neg_raw, base, train_size):
    train_df, pos_calib_df, pos_test_df, n_support_flows, n_test_flows = split
    neg_calib_df, neg_test_df = neg_raw
    label = app_label(target_name)
    models = base["models"]
    preprocessor = base["preprocessor"]

    x_support = preprocessor.transform(make_features(train_df))
    x_pos_calib = preprocessor.transform(make_features(pos_calib_df))
    x_pos_test = preprocessor.transform(make_features(pos_test_df))
    x_neg_calib = preprocessor.transform(make_features(neg_calib_df))
    x_neg_test = preprocessor.transform(make_features(neg_test_df))

    models.autoencoder.set_weights(base["base_weights"])
    base_pos_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
    base_neg_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_neg_calib), metric="mse")
    base_pos_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
    base_neg_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_neg_test), metric="mse")

    models.autoencoder.set_weights(base["base_weights"])
    reset_decoder_layers(models.autoencoder)
    freeze_encoder_train_decoder(models)
    x_train_decoder, copies = augment_few_shot(x_support, len(train_df))
    models.autoencoder.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    models.autoencoder.fit(x_train_decoder, x_train_decoder, epochs=40, batch_size=16, verbose=0)

    target_pos_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_calib), metric="mse")
    target_neg_calib = compute_reconstruction_error(models.autoencoder, np.asarray(x_neg_calib), metric="mse")
    target_pos_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_pos_test), metric="mse")
    target_neg_test = compute_reconstruction_error(models.autoencoder, np.asarray(x_neg_test), metric="mse")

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

    rows = []
    for score_name in calib_modes:
        rows.extend(
            aggregate_and_evaluate(
                label=label,
                approach="Approach3_5_Profile",
                base_config=base["config_name"],
                mode=score_name,
                threshold_fn=choose_thresholds_higher,
                evaluate_fn=evaluate_higher,
                pos_calib_df=pos_calib_df,
                neg_calib_df=neg_calib_df,
                pos_test_df=pos_test_df,
                neg_test_df=neg_test_df,
                pos_calib_scores=calib_modes[score_name][:n_pos_calib],
                neg_calib_scores=calib_modes[score_name][n_pos_calib:],
                pos_test_scores=test_modes[score_name][:n_pos_test],
                neg_test_scores=test_modes[score_name][n_pos_test:],
                detail=(
                    f"Decoder=Reinit_Finetune; Epochs=40; Augment_Copies={copies}; "
                    f"Target_Support_Flows={n_support_flows}; Eval_Flows={n_test_flows}; "
                    "Threshold_Method=support_mean_minus_nstd_after_profile_aggregation"
                ),
            )
        )
    return rows
