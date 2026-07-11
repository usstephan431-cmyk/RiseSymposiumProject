"""
Pre-event forecast for TD Garden surge size and clearance time.

This script is intentionally different from the post-peak nowcast models. It
only uses factors that are available before the surge reaches North Station.
It predicts two operational quantities:

1. peak_excess_entries: expected maximum entries above baseline.
2. return_to_normal_min: expected minutes from observed station peak until the
   event surge returns near baseline.

Current pre-event factors are limited because events.csv does not yet include
verified scheduled start times or actual game end times. The script uses the
available event metadata plus derived calendar / assumed-end-time features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "model_outputs"

EVENT_CLEARANCE_CSV = OUTPUT_DIR / "event_clearance_metrics.csv"
DATASET_CSV = OUTPUT_DIR / "pre_event_forecast_dataset.csv"
PREDICTIONS_CSV = OUTPUT_DIR / "pre_event_forecast_predictions.csv"
RESULTS_CSV = OUTPUT_DIR / "pre_event_forecast_results.csv"
FEATURE_IMPORTANCE_CSV = OUTPUT_DIR / "pre_event_forecast_feature_importance.csv"
PLOT_PNG = OUTPUT_DIR / "pre_event_forecast_predicted_vs_actual.png"

TARGETS = ["peak_excess_entries", "return_to_normal_min"]
CATEGORICAL_FEATURES = ["sport", "season_type", "event_day_bucket", "opponent"]
NUMERIC_FEATURES = [
    "attendance",
    "event_month",
    "event_day_of_month",
    "event_day_of_week",
    "event_week_of_year",
    "is_weekend",
    "estimated_end_hour",
    "estimated_end_minute",
    "is_playoff",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TRAIN_FRACTION = 0.80
RANDOM_SEED = 42


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def load_dataset(path: Path = EVENT_CLEARANCE_CSV) -> pd.DataFrame:
    data = pd.read_csv(
        path,
        parse_dates=["event_date", "estimated_event_end_datetime"],
    )

    required_columns = set(
        [
            "event_id",
            "event_date",
            "sport",
            "season",
            "season_type",
            "opponent",
            "event_day_bucket",
            "attendance",
            "estimated_event_end_datetime",
        ]
        + TARGETS
    )
    missing = sorted(required_columns - set(data.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")

    data = data.sort_values(["event_date", "event_id"]).reset_index(drop=True)
    data["event_month"] = data["event_date"].dt.month
    data["event_day_of_month"] = data["event_date"].dt.day
    data["event_day_of_week"] = data["event_date"].dt.dayofweek
    data["event_week_of_year"] = data["event_date"].dt.isocalendar().week.astype(int)
    data["is_weekend"] = data["event_day_of_week"].isin([5, 6]).astype(int)
    data["estimated_end_hour"] = data["estimated_event_end_datetime"].dt.hour
    data["estimated_end_minute"] = data["estimated_event_end_datetime"].dt.minute
    data["is_playoff"] = data["season_type"].astype(str).str.lower().eq("playoff").astype(int)

    return data.dropna(subset=FEATURES + TARGETS).reset_index(drop=True)


def split_chronologically(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(data) * TRAIN_FRACTION)
    if split_index <= 0 or split_index >= len(data):
        raise ValueError("Chronological split produced an empty training or holdout set.")
    return data.iloc[:split_index].copy(), data.iloc[split_index:].copy()


def build_ridge_model() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", make_one_hot_encoder(), CATEGORICAL_FEATURES),
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0, 1000.0])),
        ]
    )


def build_random_forest_model() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", make_one_hot_encoder(), CATEGORICAL_FEATURES),
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=500,
                    max_depth=4,
                    min_samples_leaf=5,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def profile_median_predictions(
    training_rows: pd.DataFrame, holdout_rows: pd.DataFrame, target: str
) -> np.ndarray:
    global_median = float(training_rows[target].median())
    by_full_profile = training_rows.groupby(
        ["sport", "event_day_bucket", "season_type"]
    )[target].median()
    by_sport_day = training_rows.groupby(["sport", "event_day_bucket"])[target].median()
    by_sport = training_rows.groupby("sport")[target].median()

    predictions = []
    for row in holdout_rows.itertuples(index=False):
        full_key = (row.sport, row.event_day_bucket, row.season_type)
        sport_day_key = (row.sport, row.event_day_bucket)
        if full_key in by_full_profile.index:
            predictions.append(float(by_full_profile.loc[full_key]))
        elif sport_day_key in by_sport_day.index:
            predictions.append(float(by_sport_day.loc[sport_day_key]))
        elif row.sport in by_sport.index:
            predictions.append(float(by_sport.loc[row.sport]))
        else:
            predictions.append(global_median)

    return np.asarray(predictions, dtype=float)


def rmse(actual: pd.Series, predicted: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def evaluate(
    target: str,
    model_name: str,
    actual: pd.Series,
    predicted: np.ndarray,
    median_baseline_mae: float,
) -> dict[str, float | str]:
    if target == "return_to_normal_min":
        predicted = np.clip(predicted, a_min=0, a_max=None)

    mae = float(mean_absolute_error(actual, predicted))
    improvement = median_baseline_mae - mae
    error = predicted - actual.to_numpy(dtype=float)
    return {
        "target": target,
        "model_name": model_name,
        "mae": mae,
        "rmse": rmse(actual, predicted),
        "r2": float(r2_score(actual, predicted)),
        "mean_error": float(np.mean(error)),
        "median_error": float(np.median(error)),
        "improvement_vs_train_median_baseline": float(improvement),
        "improvement_vs_train_median_baseline_pct": float(
            improvement / median_baseline_mae if median_baseline_mae else np.nan
        ),
    }


def build_predictions_and_results(
    training_rows: pd.DataFrame, holdout_rows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], Pipeline]]:
    prediction_rows = holdout_rows[
        [
            "event_id",
            "event_date",
            "sport",
            "season_type",
            "event_day_bucket",
            "opponent",
            "attendance",
            "estimated_event_end_datetime",
        ]
        + TARGETS
    ].copy()

    result_rows = []
    fitted_models: dict[tuple[str, str], Pipeline] = {}

    for target in TARGETS:
        actual = holdout_rows[target]
        train_median_prediction = np.full(len(holdout_rows), float(training_rows[target].median()))
        train_median_mae = float(mean_absolute_error(actual, train_median_prediction))
        profile_prediction = profile_median_predictions(training_rows, holdout_rows, target)

        baselines = {
            "train_median_baseline": train_median_prediction,
            "event_profile_median_baseline": profile_prediction,
        }
        models = {
            "ridge_regression": build_ridge_model(),
            "random_forest": build_random_forest_model(),
        }

        for model_name, predictions in baselines.items():
            if target == "return_to_normal_min":
                predictions = np.clip(predictions, a_min=0, a_max=None)
            prediction_rows[f"{target}__{model_name}_prediction"] = predictions
            prediction_rows[f"{target}__{model_name}_abs_error"] = (
                prediction_rows[f"{target}__{model_name}_prediction"] - prediction_rows[target]
            ).abs()
            result_rows.append(
                evaluate(target, model_name, actual, predictions, train_median_mae)
            )

        for model_name, model in models.items():
            model.fit(training_rows[FEATURES], training_rows[target])
            predictions = model.predict(holdout_rows[FEATURES])
            if target == "return_to_normal_min":
                predictions = np.clip(predictions, a_min=0, a_max=None)
            prediction_rows[f"{target}__{model_name}_prediction"] = predictions
            prediction_rows[f"{target}__{model_name}_abs_error"] = (
                prediction_rows[f"{target}__{model_name}_prediction"] - prediction_rows[target]
            ).abs()
            result_rows.append(
                evaluate(target, model_name, actual, predictions, train_median_mae)
            )
            fitted_models[(target, model_name)] = model

    results = pd.DataFrame(result_rows)
    results["training_rows"] = len(training_rows)
    results["holdout_rows"] = len(holdout_rows)
    results["train_start_date"] = training_rows["event_date"].min().date()
    results["train_end_date"] = training_rows["event_date"].max().date()
    results["holdout_start_date"] = holdout_rows["event_date"].min().date()
    results["holdout_end_date"] = holdout_rows["event_date"].max().date()
    results["evaluation_split"] = "chronological_80_20_pre_event"
    results = results.sort_values(["target", "mae"]).reset_index(drop=True)

    return prediction_rows, results, fitted_models


def build_feature_importance(
    holdout_rows: pd.DataFrame,
    results: pd.DataFrame,
    fitted_models: dict[tuple[str, str], Pipeline],
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        trainable_results = results[
            (results["target"] == target)
            & (results["model_name"].isin(["ridge_regression", "random_forest"]))
        ]
        best_model_name = str(trainable_results.sort_values("mae").iloc[0]["model_name"])
        model = fitted_models[(target, best_model_name)]
        importance = permutation_importance(
            model,
            holdout_rows[FEATURES],
            holdout_rows[target],
            scoring="neg_mean_absolute_error",
            n_repeats=50,
            random_state=RANDOM_SEED,
        )
        target_rows = []
        for feature, mean_value, std_value in zip(
            FEATURES,
            importance.importances_mean,
            importance.importances_std,
            strict=True,
        ):
            target_rows.append(
                {
                    "target": target,
                    "model_name": best_model_name,
                    "feature": feature,
                    "mae_increase": float(mean_value),
                    "mae_increase_std": float(std_value),
                }
            )
        ranked = pd.DataFrame(target_rows).sort_values("mae_increase", ascending=False)
        ranked["rank"] = range(1, len(ranked) + 1)
        rows.append(ranked)
    return pd.concat(rows, ignore_index=True)


def save_plot(predictions: pd.DataFrame, results: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    target_labels = {
        "peak_excess_entries": "Peak excess entries",
        "return_to_normal_min": "Clearance minutes",
    }

    for ax, target in zip(axes, TARGETS, strict=True):
        best_row = results[results["target"] == target].sort_values("mae").iloc[0]
        best_model_name = str(best_row["model_name"])
        pred_col = f"{target}__{best_model_name}_prediction"
        actual = predictions[target]
        predicted = predictions[pred_col]
        axis_min = float(min(actual.min(), predicted.min()))
        axis_max = float(max(actual.max(), predicted.max()))
        padding = max((axis_max - axis_min) * 0.08, 1.0)
        axis_min -= padding
        axis_max += padding
        if target == "return_to_normal_min":
            axis_min = max(0, axis_min)

        ax.plot([axis_min, axis_max], [axis_min, axis_max], color="#222222", linestyle="--", linewidth=1.1)
        ax.scatter(actual, predicted, color="#1f77b4", alpha=0.78, s=46)
        ax.set_title(f"{target_labels[target]}: {best_model_name} MAE {best_row['mae']:.1f}")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.grid(alpha=0.25)

    fig.suptitle("Pre-Event Forecast: Surge Size and Clearance Time", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOT_PNG, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    dataset = load_dataset()
    training_rows, holdout_rows = split_chronologically(dataset)
    predictions, results, fitted_models = build_predictions_and_results(
        training_rows, holdout_rows
    )
    feature_importance = build_feature_importance(holdout_rows, results, fitted_models)

    dataset.to_csv(DATASET_CSV, index=False)
    predictions.to_csv(PREDICTIONS_CSV, index=False)
    results.to_csv(RESULTS_CSV, index=False)
    feature_importance.to_csv(FEATURE_IMPORTANCE_CSV, index=False)
    save_plot(predictions, results)

    print("Saved:")
    print(f"- {DATASET_CSV}")
    print(f"- {PREDICTIONS_CSV}")
    print(f"- {RESULTS_CSV}")
    print(f"- {FEATURE_IMPORTANCE_CSV}")
    print(f"- {PLOT_PNG}")
    print()
    print(
        "Pre-event evaluation uses only factors known before the surge: "
        f"{len(training_rows)} train / {len(holdout_rows)} holdout."
    )
    print()
    print("Pre-event model comparison:")
    print(
        results[
            [
                "target",
                "model_name",
                "mae",
                "rmse",
                "r2",
                "improvement_vs_train_median_baseline",
                "improvement_vs_train_median_baseline_pct",
            ]
        ].to_string(index=False)
    )
    print()
    print("Best trainable-model permutation importances:")
    print(feature_importance.groupby("target", group_keys=False).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
