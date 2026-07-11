"""
V1 post-peak clearance nowcast for TD Garden event crowds.

This model answers the operational question:

    Given an observed North Station surge after a TD Garden event, how many
    minutes until entries return to normal?

It intentionally uses only the current factors already produced by the project:

- event_day_bucket
- sport
- season_type
- peak_excess_entries
- minutes_from_estimated_end_to_peak
- observed_half_life_min
- attendance

The target is return_to_normal_min from event_clearance_metrics.csv. The V1
evaluation uses a chronological 80/20 holdout so later events are tested on
models trained only on earlier events.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "model_outputs"

EVENT_CLEARANCE_CSV = OUTPUT_DIR / "event_clearance_metrics.csv"
PREDICTIONS_CSV = OUTPUT_DIR / "clearance_nowcast_predictions.csv"
RESULTS_CSV = OUTPUT_DIR / "clearance_nowcast_results.csv"
FEATURE_IMPORTANCE_CSV = OUTPUT_DIR / "clearance_nowcast_feature_importance.csv"
PREDICTED_VS_ACTUAL_PNG = OUTPUT_DIR / "predicted_vs_actual_clearance.png"

TARGET = "return_to_normal_min"
CATEGORICAL_FEATURES = ["event_day_bucket", "sport", "season_type"]
NUMERIC_FEATURES = [
    "peak_excess_entries",
    "minutes_from_estimated_end_to_peak",
    "observed_half_life_min",
    "attendance",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TRAIN_FRACTION = 0.80
RANDOM_SEED = 42


def make_one_hot_encoder() -> OneHotEncoder:
    """Handle the sklearn sparse/sparse_output rename across versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def load_nowcast_dataset(path: Path = EVENT_CLEARANCE_CSV) -> pd.DataFrame:
    metrics = pd.read_csv(path, parse_dates=["event_date"])

    required_columns = set(FEATURES + [TARGET, "event_id", "has_clear_surge", "returned_to_normal_within_window"])
    missing = sorted(required_columns - set(metrics.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")

    nowcast_rows = metrics[
        metrics["has_clear_surge"] & metrics["returned_to_normal_within_window"]
    ].copy()
    nowcast_rows = nowcast_rows.dropna(subset=FEATURES + [TARGET])
    nowcast_rows = nowcast_rows.sort_values(["event_date", "event_id"]).reset_index(drop=True)

    if len(nowcast_rows) < 30:
        raise ValueError(
            "Need at least 30 clear-surge events with complete factors for a useful holdout test."
        )

    return nowcast_rows


def split_chronologically(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(data) * TRAIN_FRACTION)
    if split_index <= 0 or split_index >= len(data):
        raise ValueError("Chronological split produced an empty training or holdout set.")

    training_rows = data.iloc[:split_index].copy()
    holdout_rows = data.iloc[split_index:].copy()
    return training_rows, holdout_rows


def build_linear_model() -> Pipeline:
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
            ("model", LinearRegression()),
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


def rmse_minutes(actual: pd.Series, predicted: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def evaluate_predictions(
    model_name: str,
    actual: pd.Series,
    predicted: np.ndarray,
    median_baseline_mae: float,
) -> dict[str, float | str]:
    mae = float(mean_absolute_error(actual, predicted))
    rmse = rmse_minutes(actual, predicted)
    improvement_min = median_baseline_mae - mae
    improvement_pct = improvement_min / median_baseline_mae if median_baseline_mae else np.nan

    return {
        "model_name": model_name,
        "mae_min": mae,
        "rmse_min": rmse,
        "r2": float(r2_score(actual, predicted)),
        "mean_error_min": float(np.mean(predicted - actual.to_numpy(dtype=float))),
        "median_error_min": float(np.median(predicted - actual.to_numpy(dtype=float))),
        "improvement_vs_median_baseline_min": float(improvement_min),
        "improvement_vs_median_baseline_pct": float(improvement_pct),
    }


def build_predictions_and_results(
    training_rows: pd.DataFrame, holdout_rows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Pipeline]]:
    y_train = training_rows[TARGET]
    y_holdout = holdout_rows[TARGET]
    train_median = float(y_train.median())
    median_predictions = np.full(len(holdout_rows), train_median)
    median_mae = float(mean_absolute_error(y_holdout, median_predictions))

    models = {
        "linear_regression": build_linear_model(),
        "random_forest": build_random_forest_model(),
    }

    prediction_rows = holdout_rows[
        [
            "event_id",
            "event_date",
            "sport",
            "season_type",
            "event_day_bucket",
            "attendance",
            "peak_excess_entries",
            "minutes_from_estimated_end_to_peak",
            "observed_half_life_min",
            TARGET,
        ]
    ].copy()
    prediction_rows = prediction_rows.rename(columns={TARGET: "actual_return_to_normal_min"})
    prediction_rows["train_median_prediction_min"] = median_predictions
    prediction_rows["train_median_abs_error_min"] = (
        prediction_rows["train_median_prediction_min"]
        - prediction_rows["actual_return_to_normal_min"]
    ).abs()

    result_rows = [
        {
            "model_name": "train_median_baseline",
            "mae_min": median_mae,
            "rmse_min": rmse_minutes(y_holdout, median_predictions),
            "r2": float(r2_score(y_holdout, median_predictions)),
            "mean_error_min": float(np.mean(median_predictions - y_holdout.to_numpy(dtype=float))),
            "median_error_min": float(np.median(median_predictions - y_holdout.to_numpy(dtype=float))),
            "improvement_vs_median_baseline_min": 0.0,
            "improvement_vs_median_baseline_pct": 0.0,
        }
    ]

    for model_name, model in models.items():
        model.fit(training_rows[FEATURES], y_train)
        predictions = np.clip(model.predict(holdout_rows[FEATURES]), a_min=0, a_max=None)
        prediction_rows[f"{model_name}_prediction_min"] = predictions
        prediction_rows[f"{model_name}_abs_error_min"] = (
            prediction_rows[f"{model_name}_prediction_min"]
            - prediction_rows["actual_return_to_normal_min"]
        ).abs()
        result_rows.append(
            evaluate_predictions(model_name, y_holdout, predictions, median_mae)
        )

    results = pd.DataFrame(result_rows)
    results["training_rows"] = len(training_rows)
    results["holdout_rows"] = len(holdout_rows)
    results["train_start_date"] = training_rows["event_date"].min().date()
    results["train_end_date"] = training_rows["event_date"].max().date()
    results["holdout_start_date"] = holdout_rows["event_date"].min().date()
    results["holdout_end_date"] = holdout_rows["event_date"].max().date()
    results["target"] = TARGET
    results["evaluation_split"] = "chronological_80_20_clear_surge_events"
    results = results.sort_values("mae_min").reset_index(drop=True)

    return prediction_rows, results, models


def build_feature_importance(
    models: dict[str, Pipeline],
    holdout_rows: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    x_holdout = holdout_rows[FEATURES]
    y_holdout = holdout_rows[TARGET]

    for model_name, model in models.items():
        importance = permutation_importance(
            model,
            x_holdout,
            y_holdout,
            scoring="neg_mean_absolute_error",
            n_repeats=50,
            random_state=RANDOM_SEED,
        )
        model_rows = []
        for feature, mean_value, std_value in zip(
            FEATURES,
            importance.importances_mean,
            importance.importances_std,
            strict=True,
        ):
            model_rows.append(
                {
                    "model_name": model_name,
                    "feature": feature,
                    "mae_increase_min": float(mean_value),
                    "mae_increase_std_min": float(std_value),
                }
            )

        ranked = pd.DataFrame(model_rows).sort_values("mae_increase_min", ascending=False)
        ranked["rank"] = range(1, len(ranked) + 1)
        rows.append(ranked)

    return pd.concat(rows, ignore_index=True)


def save_predicted_vs_actual_plot(predictions: pd.DataFrame, results: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    model_columns = [
        ("train_median_baseline", "train_median_prediction_min", "#777777"),
        ("linear_regression", "linear_regression_prediction_min", "#1f77b4"),
        ("random_forest", "random_forest_prediction_min", "#2ca02c"),
    ]

    actual = predictions["actual_return_to_normal_min"]
    axis_min = max(0, float(min(actual.min(), predictions[[col for _, col, _ in model_columns]].min().min())) - 5)
    axis_max = float(max(actual.max(), predictions[[col for _, col, _ in model_columns]].max().max())) + 5

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot([axis_min, axis_max], [axis_min, axis_max], color="#222222", linestyle="--", linewidth=1.2)

    for model_name, column, color in model_columns:
        mae = float(results.loc[results["model_name"] == model_name, "mae_min"].iloc[0])
        ax.scatter(
            actual,
            predictions[column],
            alpha=0.78,
            s=48,
            color=color,
            label=f"{model_name} (MAE {mae:.1f} min)",
        )

    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.set_title("V1 Clearance Nowcast: Predicted vs Actual Holdout Events")
    ax.set_xlabel("Actual return-to-normal time after observed peak (minutes)")
    ax.set_ylabel("Predicted return-to-normal time after observed peak (minutes)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PREDICTED_VS_ACTUAL_PNG, dpi=170)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = load_nowcast_dataset()
    training_rows, holdout_rows = split_chronologically(data)

    predictions, results, fitted_models = build_predictions_and_results(
        training_rows, holdout_rows
    )
    model_result_rows = results[results["model_name"].isin(fitted_models)]
    best_model_name = str(model_result_rows.sort_values("mae_min").iloc[0]["model_name"])
    feature_importance = build_feature_importance(
        {best_model_name: fitted_models[best_model_name]},
        holdout_rows,
    )

    predictions.to_csv(PREDICTIONS_CSV, index=False)
    results.to_csv(RESULTS_CSV, index=False)
    feature_importance.to_csv(FEATURE_IMPORTANCE_CSV, index=False)
    save_predicted_vs_actual_plot(predictions, results)

    print("Saved:")
    print(f"- {PREDICTIONS_CSV}")
    print(f"- {RESULTS_CSV}")
    print(f"- {FEATURE_IMPORTANCE_CSV}")
    print(f"- {PREDICTED_VS_ACTUAL_PNG}")
    print()
    print(
        "Evaluation uses clear-surge events only: "
        f"{len(training_rows)} train / {len(holdout_rows)} holdout."
    )
    print()
    print("Nowcast model comparison:")
    print(
        results[
            [
                "model_name",
                "mae_min",
                "rmse_min",
                "r2",
                "improvement_vs_median_baseline_min",
                "improvement_vs_median_baseline_pct",
            ]
        ].to_string(index=False)
    )
    print()
    print(f"Holdout permutation importances for best model ({best_model_name}):")
    print(feature_importance.to_string(index=False))


if __name__ == "__main__":
    main()
