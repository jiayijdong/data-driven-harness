import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

from harness.descriptors import CATEGORICAL, EXPERT_DESCRIPTORS
from harness.prediction import (
    FEATURE_OWNERS,
    ModelSpec,
    classification_models,
    descriptor_importance,
    make_preprocessor,
    nested_cross_validation,
    regression_models,
    run_prediction,
)
from harness.schema import NULL

from .fakes import example_record

FOREST = ModelSpec("Random Forest", lambda seed: RandomForestRegressor(n_estimators=30, random_state=seed),
                   {"max_depth": [3, None]})
KNN = ModelSpec("k-NN", lambda seed: KNeighborsRegressor(), {"n_neighbors": [3, 7]}, scale=True)
FOREST_CLASSIFIER = ModelSpec("Random Forest",
                              lambda seed: RandomForestClassifier(n_estimators=30, random_state=seed),
                              {"max_depth": [3, None]})


def synthetic_records(count=150, seed=0):
    """SnO2/Spiro-OMeTAD records whose PCE rises with the bandgap, plus devices that must be filtered out."""
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(count):
        bandgap = rng.uniform(1.5, 1.7)
        pce = 18 + 20 * (bandgap - 1.5) + rng.normal(0, 0.3)
        rows.append(
            {
                **example_record(),
                "Perovskite_bandgap": NULL if index % 10 == 0 else f"{bandgap:.3f} eV",
                "Perovskite_thickness": NULL if index % 3 else f"{rng.integers(300, 800)} nm",
                "Cell_area_measured": f"{rng.choice([0.04, 0.09, 1.0])} cm2",
                "Perovskite_additive_compound": rng.choice(["MACl", NULL]),
                "Cell_stack_sequence": rng.choice(["FTO/SnO2/Perovskite/Spiro-OMeTAD/Au", "ITO/SnO2/Perovskite/Spiro-OMeTAD/Au"]),
                "JV_measured_reverse_scan_PCE": f"{pce:.2f} %",
            }
        )
    rows.append({**example_record(), "ETL_stack_sequence": "TiO2"})
    rows.append({**example_record(), "JV_measured_reverse_scan_PCE": NULL})
    rows.append({**example_record(), "JV_measured_reverse_scan_PCE": "35.2 %", "JV_measured_light_spectra": "White LED"})
    return pd.DataFrame(rows)


def test_the_protocol_names_eight_regressors_and_six_classifiers():
    assert [spec.name for spec in regression_models()] == [
        "Gradient Boosting", "XGBoost", "LightGBM", "Random Forest", "Extra Trees", "Decision Tree", "AdaBoost", "k-NN"]
    assert [spec.name for spec in classification_models()] == [
        "Random Forest", "LightGBM", "XGBoost", "Gradient Boosting", "Extra Trees", "Decision Tree"]


def test_every_default_model_fits_the_preprocessed_descriptors():
    from harness.prediction import prepare_subset
    from sklearn.pipeline import Pipeline

    X, y, _ = prepare_subset(synthetic_records(60))
    for spec in regression_models():
        Pipeline([("preprocess", make_preprocessor(spec.scale)), ("model", spec.make(0))]).fit(X, y)
    for spec in classification_models():
        model = Pipeline([("preprocess", make_preprocessor(spec.scale)), ("model", spec.make(0))]).fit(X, y > 20)
        importance = descriptor_importance(model.named_steps["model"])
        assert importance.shape == (18,) and importance.sum() == pytest.approx(1.0)


def test_preprocessing_keeps_one_column_per_descriptor_level():
    from harness.prediction import prepare_subset

    X, _, _ = prepare_subset(synthetic_records(40))
    matrix = make_preprocessor(scale=True).fit_transform(X)
    assert matrix.shape == (40, len(FEATURE_OWNERS))
    assert len(FEATURE_OWNERS) == 15 + sum(len(levels) for levels in CATEGORICAL.values())
    assert not np.isnan(matrix).any()
    assert matrix[:, 0].mean() == pytest.approx(0.0, abs=1e-9)  # the bandgap is standardized


def test_indoor_light_efficiencies_are_not_modelled():
    from harness.prediction import prepare_subset

    records = synthetic_records(20)
    _, y, summary = prepare_subset(records)
    assert len(y) == 20 and y.max() <= 27
    _, y_all, _ = prepare_subset(records, max_pce=float("inf"))
    assert len(y_all) == 21 and y_all.max() == 35.2
    assert summary["devices_with_reported_pce"] == 21 and summary["devices_modelled"] == 20


def test_nested_cross_validation_tests_every_device_once():
    from harness.prediction import prepare_subset

    X, y, _ = prepare_subset(synthetic_records(100))
    folds = nested_cross_validation(FOREST, X, y, classification=False, outer_folds=5, inner_folds=3)
    assert len(folds) == 5
    assert sorted(np.concatenate([fold.test_index for fold in folds])) == list(range(100))
    assert all(set(fold.best_params) == {"max_depth"} for fold in folds)


def test_run_prediction_recovers_the_planted_relation(tmp_path):
    summary = run_prediction(
        synthetic_records(),
        tmp_path,
        regressors=[FOREST, KNN],
        classifiers=[FOREST_CLASSIFIER],
        inner_folds=3,
    )
    assert summary["sno2_spiro_devices"] == 152
    assert summary["devices_with_reported_pce"] == 151
    assert summary["devices_modelled"] == 150  # the indoor-light device above 27 % is left out

    metrics = pd.read_csv(tmp_path / "regression_metrics.csv").set_index("model")
    assert metrics.loc["Random Forest", "r2_mean"] > 0.6
    assert metrics.loc["Random Forest", "rmse_mean"] >= metrics.loc["Random Forest", "mae_mean"] > 0

    predictions = pd.read_csv(tmp_path / "regression_predictions.csv")
    assert len(predictions) == 150 and predictions[["Random Forest", "k-NN"]].notna().all().all()
    assert sorted(predictions["fold"].unique()) == [0, 1, 2, 3, 4]

    importance = pd.read_csv(tmp_path / "regression_feature_importance.csv")
    assert set(importance["model"]) == {"Random Forest"}  # k-NN has no feature importance
    ranked = importance.sort_values("importance_mean", ascending=False)
    assert list(importance["descriptor"]) == EXPERT_DESCRIPTORS
    assert ranked.iloc[0]["descriptor"] == "bandgap_eV"
    assert importance["importance_mean"].sum() == pytest.approx(1.0)

    classification = pd.read_csv(tmp_path / "classification_metrics.csv").set_index("model")
    assert classification.loc["Random Forest", "auc_mean"] > 0.8
    roc = pd.read_csv(tmp_path / "classification_roc.csv")
    assert len(roc) == 101
    assert roc["true_positive_rate_mean"].iloc[0] == 0 and roc["true_positive_rate_mean"].iloc[-1] == 1
    assert roc["true_positive_rate_mean"].is_monotonic_increasing

    best = json.loads((tmp_path / "regression_best_params.json").read_text())
    assert len(best["k-NN"]) == 5
