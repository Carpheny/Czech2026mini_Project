import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "original_experiment"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from CompareApproaches import (  # noqa: E402
    app_label,
    choose_thresholds_higher,
    evaluate_higher,
    latent_score_modes,
    make_features,
)
from ProfileUtils import aggregate_and_evaluate  # noqa: E402


def approach4_profile_run(target_name, split, neg_raw, base, train_size):
    train_df, pos_calib_df, pos_test_df, n_support_flows, n_test_flows = split
    neg_calib_df, neg_test_df = neg_raw
    label = app_label(target_name)

    models = base["models"]
    models.autoencoder.set_weights(base["base_weights"])
    preprocessor = base["preprocessor"]
    bg_protos = base["bg_protos"]

    x_support = preprocessor.transform(make_features(train_df))
    x_pos_calib = preprocessor.transform(make_features(pos_calib_df))
    x_pos_test = preprocessor.transform(make_features(pos_test_df))
    x_neg_calib = preprocessor.transform(make_features(neg_calib_df))
    x_neg_test = preprocessor.transform(make_features(neg_test_df))

    z_support = models.encoder.predict(np.asarray(x_support), verbose=0)
    z_pos_calib = models.encoder.predict(np.asarray(x_pos_calib), verbose=0)
    z_pos_test = models.encoder.predict(np.asarray(x_pos_test), verbose=0)
    z_neg_calib = models.encoder.predict(np.asarray(x_neg_calib), verbose=0)
    z_neg_test = models.encoder.predict(np.asarray(x_neg_test), verbose=0)

    rows = []
    mode_names = latent_score_modes(np.vstack([z_pos_calib, z_neg_calib]), z_support, bg_protos).keys()
    for mode_name in mode_names:
        pos_calib_scores = latent_score_modes(z_pos_calib, z_support, bg_protos)[mode_name]
        neg_calib_scores = latent_score_modes(z_neg_calib, z_support, bg_protos)[mode_name]
        pos_test_scores = latent_score_modes(z_pos_test, z_support, bg_protos)[mode_name]
        neg_test_scores = latent_score_modes(z_neg_test, z_support, bg_protos)[mode_name]
        rows.extend(
            aggregate_and_evaluate(
                label=label,
                approach="Approach4_Profile",
                base_config=base["config_name"],
                mode=mode_name,
                threshold_fn=choose_thresholds_higher,
                evaluate_fn=evaluate_higher,
                pos_calib_df=pos_calib_df,
                neg_calib_df=neg_calib_df,
                pos_test_df=pos_test_df,
                neg_test_df=neg_test_df,
                pos_calib_scores=pos_calib_scores,
                neg_calib_scores=neg_calib_scores,
                pos_test_scores=pos_test_scores,
                neg_test_scores=neg_test_scores,
                detail=(
                    f"Latent_Prototype; Target_Support_Flows={n_support_flows}; "
                    f"Train_Rows={len(train_df)}; Eval_Flows={n_test_flows}; "
                    "Threshold_Method=support_mean_minus_nstd_after_profile_aggregation"
                ),
            )
        )
    return rows
