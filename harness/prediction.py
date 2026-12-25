"""PCE prediction and feature importance on the SnO2 / Spiro-OMeTAD subset.

Protocol:

- 18 expert descriptors (``descriptors.py``) predict the reported PCE
  (regression) and whether it exceeds 20 % (binary classification).
- Preprocessing: one-hot encoding of categorical descriptors, median
  imputation of continuous and most-frequent imputation of binary descriptors,
  and standardization of continuous descriptors for the distance-based model.
  All preprocessing is fitted on training folds only.
- Devices with a reported PCE above 27 % (measured under indoor illumination)
  are not modelled.
- Evaluation: five-fold cross-validation. Inside every training fold the
  hyperparameters are selected by grid search with an inner cross-validation.
- Regression is scored by R2, MAE and RMSE; classification by the ROC curve
  and its area (AUC).
- Feature importance is gain-based for boosted models and impurity-based for
  bagging ensembles and single trees, summed over the one-hot columns of a
  descriptor and averaged over the outer folds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .dataset import select_sno2_spiro, write_json
from .descriptors import BINARY, CATEGORICAL, CONTINUOUS, EXPERT_DESCRIPTORS, PCE_THRESHOLD, build_descriptors, pce_target

# Descriptor that owns each column of the preprocessed design matrix.
FEATURE_OWNERS = [*CONTINUOUS, *BINARY, *(name for name, levels in CATEGORICAL.items() for _ in levels)]

ROC_GRID = np.linspace(0.0, 1.0, 101)

# Highest single-junction PSC efficiency under one-sun illumination (27 % in 2025).
MAX_PCE = 27.0


@dataclass(frozen=True)
class ModelSpec:
    name: str
    make: Callable[[int], Any]
    grid: dict[str, list[Any]]
    scale: bool = False


def make_preprocessor(scale: bool) -> ColumnTransformer:
    continuous_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        continuous_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("continuous", Pipeline(continuous_steps), CONTINUOUS),
            ("binary", SimpleImputer(strategy="most_frequent", keep_empty_features=True), BINARY),
            (
                "categorical",
                OneHotEncoder(categories=list(CATEGORICAL.values()), handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL),
            ),
        ]
    )


_BOOSTING_GRID = {"n_estimators": [200, 400], "learning_rate": [0.03, 0.1]}
_FOREST_GRID = {"max_depth": [None, 10], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 1.0]}
_TREE_GRID = {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 20]}


def regression_models() -> list[ModelSpec]:
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    return [
        ModelSpec("Gradient Boosting",
                  lambda seed: GradientBoostingRegressor(subsample=0.8, random_state=seed),
                  {**_BOOSTING_GRID, "max_depth": [2, 3]}),
        ModelSpec("XGBoost",
                  lambda seed: XGBRegressor(subsample=0.8, colsample_bytree=0.8, importance_type="gain",
                                            random_state=seed, n_jobs=1),
                  {**_BOOSTING_GRID, "max_depth": [3, 5]}),
        ModelSpec("LightGBM",
                  lambda seed: LGBMRegressor(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                             importance_type="gain", random_state=seed, n_jobs=1, verbose=-1),
                  {**_BOOSTING_GRID, "num_leaves": [15, 31]}),
        ModelSpec("Random Forest",
                  lambda seed: RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1),
                  _FOREST_GRID),
        ModelSpec("Extra Trees",
                  lambda seed: ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=1),
                  _FOREST_GRID),
        ModelSpec("Decision Tree",
                  lambda seed: DecisionTreeRegressor(random_state=seed),
                  _TREE_GRID),
        ModelSpec("AdaBoost",
                  lambda seed: AdaBoostRegressor(random_state=seed),
                  {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 1.0]}),
        ModelSpec("k-NN",
                  lambda seed: KNeighborsRegressor(),
                  {"n_neighbors": [5, 10, 20, 40], "weights": ["uniform", "distance"]},
                  scale=True),
    ]


def classification_models() -> list[ModelSpec]:
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return [
        ModelSpec("Random Forest",
                  lambda seed: RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
                  _FOREST_GRID),
        ModelSpec("LightGBM",
                  lambda seed: LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                              importance_type="gain", random_state=seed, n_jobs=1, verbose=-1),
                  {**_BOOSTING_GRID, "num_leaves": [15, 31]}),
        ModelSpec("XGBoost",
                  lambda seed: XGBClassifier(subsample=0.8, colsample_bytree=0.8, importance_type="gain",
                                             random_state=seed, n_jobs=1),
                  {**_BOOSTING_GRID, "max_depth": [3, 5]}),
        ModelSpec("Gradient Boosting",
                  lambda seed: GradientBoostingClassifier(subsample=0.8, random_state=seed),
                  {**_BOOSTING_GRID, "max_depth": [2, 3]}),
        ModelSpec("Extra Trees",
                  lambda seed: ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=1),
                  _FOREST_GRID),
        ModelSpec("Decision Tree",
                  lambda seed: DecisionTreeClassifier(random_state=seed),
                  _TREE_GRID),
    ]


def descriptor_importance(model: Any) -> np.ndarray | None:
    """Importance of each expert descriptor, normalized to sum to one; None if the model has none."""
    raw = getattr(model, "feature_importances_", None)
    if raw is None:
        return None
    raw = np.asarray(raw, dtype=float)
    total = raw.sum()
    if total > 0:
        raw = raw / total
    return pd.Series(raw).groupby(FEATURE_OWNERS, sort=False).sum().reindex(EXPERT_DESCRIPTORS).to_numpy()


@dataclass
class FoldResult:
    test_index: np.ndarray
    prediction: np.ndarray
    best_params: dict[str, Any]
    importance: np.ndarray | None


def nested_cross_validation(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    classification: bool,
    outer_folds: int = 5,
    inner_folds: int = 5,
    seed: int = 0,
    n_jobs: int = 1,
) -> list[FoldResult]:
    """Outer cross-validation with a grid search on every training fold.

    ``prediction`` holds the predicted PCE of the held-out fold, or the
    predicted probability of the positive class for a classifier.
    """
    splitter_type = StratifiedKFold if classification else KFold
    outer = splitter_type(n_splits=outer_folds, shuffle=True, random_state=seed)
    inner = splitter_type(n_splits=inner_folds, shuffle=True, random_state=seed)
    scoring = "roc_auc" if classification else "neg_root_mean_squared_error"
    grid = {f"model__{name}": values for name, values in spec.grid.items()}

    results: list[FoldResult] = []
    for train, test in outer.split(X, y):
        pipeline = Pipeline([("preprocess", make_preprocessor(spec.scale)), ("model", spec.make(seed))])
        search = GridSearchCV(pipeline, grid, scoring=scoring, cv=inner, n_jobs=n_jobs, refit=True)
        search.fit(X.iloc[train], y.iloc[train])
        best = search.best_estimator_
        if classification:
            prediction = best.predict_proba(X.iloc[test])[:, 1]
        else:
            prediction = best.predict(X.iloc[test])
        results.append(
            FoldResult(
                test_index=test,
                prediction=np.asarray(prediction, dtype=float),
                best_params={name.removeprefix("model__"): value for name, value in search.best_params_.items()},
                importance=descriptor_importance(best.named_steps["model"]),
            )
        )
    return results


def _importance_rows(name: str, folds: Sequence[FoldResult]) -> list[dict[str, Any]]:
    stacked = [fold.importance for fold in folds if fold.importance is not None]
    if not stacked:
        return []
    values = np.vstack(stacked)
    return [
        {"model": name, "descriptor": descriptor, "importance_mean": mean, "importance_std": std}
        for descriptor, mean, std in zip(EXPERT_DESCRIPTORS, values.mean(axis=0), values.std(axis=0))
    ]


@dataclass
class PredictionResults:
    metrics: pd.DataFrame
    importance: pd.DataFrame
    best_params: dict[str, list[dict[str, Any]]]
    predictions: pd.DataFrame | None = None
    roc: pd.DataFrame | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def run_regression(
    X: pd.DataFrame, y: pd.Series, models: Sequence[ModelSpec] | None = None, **cv: Any
) -> PredictionResults:
    """Cross-validated regression of PCE. Metrics are the mean and standard deviation over outer folds."""
    models = regression_models() if models is None else models
    predictions = pd.DataFrame({"reported_PCE": y.to_numpy(), "fold": -1}, index=y.index)
    metric_rows, importance_rows, best_params = [], [], {}
    for spec in models:
        folds = nested_cross_validation(spec, X, y, classification=False, **cv)
        out_of_fold = np.full(len(y), np.nan)
        scores = {"r2": [], "mae": [], "rmse": []}
        for number, fold in enumerate(folds):
            truth = y.to_numpy()[fold.test_index]
            out_of_fold[fold.test_index] = fold.prediction
            predictions.iloc[fold.test_index, predictions.columns.get_loc("fold")] = number
            scores["r2"].append(r2_score(truth, fold.prediction))
            scores["mae"].append(mean_absolute_error(truth, fold.prediction))
            scores["rmse"].append(float(np.sqrt(mean_squared_error(truth, fold.prediction))))
        predictions[spec.name] = out_of_fold
        row: dict[str, Any] = {"model": spec.name}
        for metric, values in scores.items():
            row[f"{metric}_mean"], row[f"{metric}_std"] = float(np.mean(values)), float(np.std(values))
        metric_rows.append(row)
        importance_rows.extend(_importance_rows(spec.name, folds))
        best_params[spec.name] = [fold.best_params for fold in folds]
    return PredictionResults(
        metrics=pd.DataFrame(metric_rows),
        importance=pd.DataFrame(importance_rows),
        best_params=best_params,
        predictions=predictions,
    )


def run_classification(
    X: pd.DataFrame, y: pd.Series, models: Sequence[ModelSpec] | None = None, **cv: Any
) -> PredictionResults:
    """Cross-validated classification of ``y`` (1 if PCE exceeds the threshold).

    The ROC curve of each outer fold is interpolated on a common grid of false
    positive rates; the table reports its mean and standard deviation over folds.
    """
    models = classification_models() if models is None else models
    metric_rows, importance_rows, roc_rows, best_params = [], [], [], {}
    for spec in models:
        folds = nested_cross_validation(spec, X, y, classification=True, **cv)
        aucs, curves = [], []
        for fold in folds:
            truth = y.to_numpy()[fold.test_index]
            aucs.append(roc_auc_score(truth, fold.prediction))
            fpr, tpr, _ = roc_curve(truth, fold.prediction)
            curve = np.interp(ROC_GRID, fpr, tpr)
            curve[0] = 0.0
            curves.append(curve)
        metric_rows.append({"model": spec.name, "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs))})
        mean_curve, std_curve = np.mean(curves, axis=0), np.std(curves, axis=0)
        roc_rows.extend(
            {"model": spec.name, "false_positive_rate": fpr, "true_positive_rate_mean": mean, "true_positive_rate_std": std}
            for fpr, mean, std in zip(ROC_GRID, mean_curve, std_curve)
        )
        importance_rows.extend(_importance_rows(spec.name, folds))
        best_params[spec.name] = [fold.best_params for fold in folds]
    return PredictionResults(
        metrics=pd.DataFrame(metric_rows),
        importance=pd.DataFrame(importance_rows),
        best_params=best_params,
        roc=pd.DataFrame(roc_rows),
    )


def prepare_subset(records: pd.DataFrame, max_pce: float = MAX_PCE) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Descriptors and PCE of the SnO2 / Spiro-OMeTAD devices that enter the models.

    A device is modelled if it reports a PCE of at most ``max_pce`` percent.
    Higher values are measured under indoor illumination and are not
    comparable with one-sun efficiencies.
    """
    subset = select_sno2_spiro(records)
    target = pce_target(subset)
    modelled = target.notna() & (target <= max_pce)
    X = build_descriptors(subset[modelled])
    y = target[modelled]
    summary = {
        "records": int(len(records)),
        "sno2_spiro_devices": int(len(subset)),
        "devices_with_reported_pce": int(target.notna().sum()),
        "max_pce_percent": max_pce,
        "devices_modelled": int(modelled.sum()),
        "pce_threshold_percent": PCE_THRESHOLD,
        "fraction_above_threshold": float((y > PCE_THRESHOLD).mean()),
    }
    return X, y, summary


def run_prediction(
    records: pd.DataFrame,
    out_dir: Path | str,
    *,
    regressors: Sequence[ModelSpec] | None = None,
    classifiers: Sequence[ModelSpec] | None = None,
    max_pce: float = MAX_PCE,
    outer_folds: int = 5,
    inner_folds: int = 5,
    seed: int = 0,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Run the full prediction protocol and write its result tables to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv = {"outer_folds": outer_folds, "inner_folds": inner_folds, "seed": seed, "n_jobs": n_jobs}
    X, y, summary = prepare_subset(records, max_pce)
    summary["cross_validation"] = cv

    regression = run_regression(X, y, regressors, **cv)
    regression.metrics.to_csv(out_dir / "regression_metrics.csv", index=False)
    regression.importance.to_csv(out_dir / "regression_feature_importance.csv", index=False)
    regression.predictions.to_csv(out_dir / "regression_predictions.csv", index_label="record")
    write_json(out_dir / "regression_best_params.json", regression.best_params)

    labels = (y > PCE_THRESHOLD).astype(int)
    classification = run_classification(X, labels, classifiers, **cv)
    classification.metrics.to_csv(out_dir / "classification_metrics.csv", index=False)
    classification.importance.to_csv(out_dir / "classification_feature_importance.csv", index=False)
    classification.roc.to_csv(out_dir / "classification_roc.csv", index=False)
    write_json(out_dir / "classification_best_params.json", classification.best_params)

    write_json(out_dir / "summary.json", summary)
    summary["regression_metrics"] = regression.metrics
    summary["classification_metrics"] = classification.metrics
    return summary
