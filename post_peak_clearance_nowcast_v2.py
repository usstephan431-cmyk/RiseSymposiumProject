"""
V2 live-realistic post-peak clearance nowcast.

V1 used observed_half_life_min, which is useful but only known after the crowd
has already fallen halfway from the observed station peak. V2 evaluates two
more explicit prediction moments:

1. at_peak: prediction made when the observed station peak is detected.
2. 30_min_after_peak: prediction made after the first 30-minute post-peak bin.

The target is remaining_return_to_normal_min at that prediction moment. This
keeps the model honest about what would be known at the time of prediction.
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
ENTRIES_WITH_BASELINE_CSV = OUTPUT_DIR / "entries_with_baseline.csv"

DATASET_CSV = OUTPUT_DIR / "clearance_nowcast_v2_dataset.csv"
PREDICTIONS_CSV = OUTPUT_DIR / "clearance_nowcast_v2_predictions.csv"
RESULTS_CSV = OUTPUT_DIR / "clearance_nowcast_v2_results.csv"
FEATURE_IMPORTANCE_CSV = OUTPUT_DIR / "clearance_nowcast_v2_feature_importance.csv"
PREDICTED_VS_ACTUAL_PNG = OUTPUT_DIR / "clearance_nowcast_v2_predicted_vs_actual.png"

PREDICTION_MOMENTS = {
    0: "at_peak",
    30: "30_min_after_peak",
}
TRAIN_FRACTION = 0.80
RANDOM_SEED = 42
TARGET = "remaining_return_to_normal_min"

CATEGORICAL_FEATURES = ["event_day_bucket", "sport", "season_type"]
NUMERIC_FEATURES = [
    "prediction_min_since_peak",
    "attendance",
    "minutes_from_estimated_end_to_peak",
    "peak_excess_entries",
    "current_excess_entries",
    "current_positive_excess_entries",
    "current_actual_entries",
    "current_baseline_entries",
    "current_above_normal_band_entries",
    "excess_drop_from_peak_entries",
    "excess_drop_fraction_from_peak",
    "recent_drain_rate_entries_per_min",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def load_entries() -> pd.DataFrame:
    entries = pd.read_csv(ENTRIES_WITH_BASELINE_CSV, parse_dates=["service_date"])
    entries["service_datetime"] = pd.to_datetime(
        entries["service_date"].dt.strftime("%Y-%m-%d") + " " + entries["time_bin"]
    )
    return entries.set_index("service_datetime").sort_index()


def load_metrics() -> pd.DataFrame:
    metrics = pd.read_csv(
        EVENT_CLEARANCE_CSV,
        parse_dates=["event_date", "estimated_event_end_datetime", "observed_peak_datetime"],
    )
    required_columns = {
        "event_id",
        "event_date",
        "sport",
        "season_type",
        "event_day_bucket",
        "attendance",
        "minutes_from_estimated_end_to_peak",
        "peak_excess_entries",
        "baseline_normal_band_entries",
        "has_clear_surge",
        "return_to_normal_min",
        "returned_to_normal_within_window",
        "observed_peak_datetime",
    }
    missing = sorted(required_columns - set(metrics.columns))
    if missing:
        raise ValueError(f"{EVENT_CLEARANCE_CSV.name} is missing required columns: {missing}")
    return metrics


def entry_at(entries: pd.DataFrame, timestamp: pd.Timestamp) -> pd.Series | None:
    if timestamp not in entries.index:
        return None
    row = entries.loc[timestamp]
    if isinstance(row, pd.DataFrame):
        return row.iloc[0]
    return row


def build_nowcast_dataset(metrics: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    rows = []

    usable_events = metrics[
        metrics["has_clear_surge"] & metrics["returned_to_normal_within_window"]
    ].copy()

    for event in usable_events.itertuples(index=False):
        peak_excess = float(event.peak_excess_entries)
        normal_band = float(event.baseline_normal_band_entries)

        for prediction_min, timing in PREDICTION_MOMENTS.items():
            prediction_time = event.observed_peak_datetime + pd.Timedelta(minutes=prediction_min)
            current_row = entry_at(entries, prediction_time)
            if current_row is None:
                continue

            current_excess = float(current_row["excess_entries"])
            excess_drop = peak_excess - current_excess
            remaining_return = max(float(event.return_to_normal_min) - prediction_min, 0.0)
            recent_drain_rate = excess_drop / prediction_min if prediction_min else 0.0

            rows.append(
                {
                    "event_id": event.event_id,
                    "event_date": event.event_date,
                    "prediction_timing": timing,
                    "prediction_datetime": prediction_time,
                    "prediction_min_since_peak": float(prediction_min),
                    "return_to_normal_min": float(event.return_to_normal_min),
                    TARGET: remaining_return,
                    "event_day_bucket": event.event_day_bucket,
                    "sport": event.sport,
                    "season_type": event.season_type,
                    "attendance": float(event.attendance),
                    "minutes_from_estimated_end_to_peak": float(event.minutes_from_estimated_end_to_peak),
                    "peak_excess_entries": peak_excess,
                    "current_actual_entries": float(current_row["actual_entries"]),
                    "current_baseline_entries": float(current_row["baseline_mean_entries"]),
                    "current_excess_entries": current_excess,
                    "current_positive_excess_entries": max(current_excess, 0.0),
                    "baseline_normal_band_entries": normal_band,
                    "current_above_normal_band_entries": current_excess - normal_band,
                    "excess_drop_from_peak_entries": excess_drop,
                    "excess_drop_fraction_from_peak": excess_drop / max(peak_excess, 1.0),
                    "recent_drain_rate_entries_per_min": recent_drain_rate,
                }
            )

    dataset = pd.DataFrame(rows).sort_values(
        ["prediction_timing", "event_date", "event_id"]
    ).reset_index(drop=True)

    if dataset.empty:
        raise ValueError("No V2 nowcast rows were created. Check the input files.")

    return dataset


def split_chronologically(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = data.sort_values(["event_date", "event_id"]).reset_index(drop=True)
    split_index = int(len(ordered) * TRAIN_FRACTION)
    if split_index <= 0 or split_index >= len(ordered):
        raise ValueError("Chronological split produced an empty training or holdout set.")
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()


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
    improvement_min = median_baseline_mae - mae
    improvement_pct = improvement_min / median_baseline_mae if median_baseline_mae else np.nan
    error = predicted - actual.to_numpy(dtype=float)
    return {
        "model_name": model_name,
        "mae_min": mae,
        "rmse_min": rmse_minutes(actual, predicted),
        "r2": float(r2_score(actual, predicted)),
        "mean_error_min": float(np.mean(error)),
        "median_error_min": float(np.median(error)),
        "improvement_vs_median_baseline_min": float(improvement_min),
        "improvement_vs_median_baseline_pct": float(improvement_pct),
    }


def evaluate_timing_group(
    timing: str,
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Pipeline], pd.DataFrame]:
    training_rows, holdout_rows = split_chronologically(data)
    y_train = training_rows[TARGET]
    y_holdout = holdout_rows[TARGET]

    train_median = float(y_train.median())
    median_predictions = np.full(len(holdout_rows), train_median)
    median_mae = float(mean_absolute_error(y_holdout, median_predictions))

    models = {
        "linear_regression": build_linear_model(),
        "random_forest": build_random_forest_model(),
    }

    predictions = holdout_rows[
        [
            "event_id",
            "event_date",
            "prediction_timing",
            "prediction_datetime",
            "prediction_min_since_peak",
            "return_to_normal_min",
            TARGET,
            "event_day_bucket",
            "sport",
            "season_type",
            "attendance",
            "minutes_from_estimated_end_to_peak",
            "peak_excess_entries",
            "current_excess_entries",
            "excess_drop_from_peak_entries",
            "excess_drop_fraction_from_peak",
            "recent_drain_rate_entries_per_min",
        ]
    ].copy()
    predictions["train_median_prediction_min"] = median_predictions
    predictions["train_median_abs_error_min"] = (
        predictions["train_median_prediction_min"] - predictions[TARGET]
    ).abs()

    result_rows = [
        {
            "prediction_timing": timing,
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
        model_predictions = np.clip(model.predict(holdout_rows[FEATURES]), a_min=0, a_max=None)
        predictions[f"{model_name}_prediction_min"] = model_predictions
        predictions[f"{model_name}_abs_error_min"] = (
            predictions[f"{model_name}_prediction_min"] - predictions[TARGET]
        ).abs()
        model_result = evaluate_predictions(model_name, y_holdout, model_predictions, median_mae)
        model_result["prediction_timing"] = timing
        result_rows.append(model_result)

    results = pd.DataFrame(result_rows)
    results["training_rows"] = len(training_rows)
    results["holdout_rows"] = len(holdout_rows)
    results["train_start_date"] = training_rows["event_date"].min().date()
    results["train_end_date"] = training_rows["event_date"].max().date()
    results["holdout_start_date"] = holdout_rows["event_date"].min().date()
    results["holdout_end_date"] = holdout_rows["event_date"].max().date()
    results["target"] = TARGET
    results["evaluation_split"] = "chronological_80_20_by_prediction_timing"
    results = results.sort_values(["prediction_timing", "mae_min"]).reset_index(drop=True)

    return predictions, results, models, holdout_rows


def build_feature_importance(
    timing: str,
    model_name: str,
    model: Pipeline,
    holdout_rows: pd.DataFrame,
) -> pd.DataFrame:
    importance = permutation_importance(
        model,
        holdout_rows[FEATURES],
        holdout_rows[TARGET],
        scoring="neg_mean_absolute_error",
        n_repeats=50,
        random_state=RANDOM_SEED,
    )
    rows = []
    for feature, mean_value, std_value in zip(
        FEATURES,
        importance.importances_mean,
        importance.importances_std,
        strict=True,
    ):
        rows.append(
            {
                "prediction_timing": timing,
                "model_name": model_name,
                "feature": feature,
                "mae_increase_min": float(mean_value),
                "mae_increase_std_min": float(std_value),
            }
        )

    output = pd.DataFrame(rows).sort_values("mae_increase_min", ascending=False)
    output["rank"] = range(1, len(output) + 1)
    return output


def save_predicted_vs_actual_plot(predictions: pd.DataFrame, results: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    timing_order = ["at_peak", "30_min_after_peak"]
    model_specs = [
        ("train_median_baseline", "train_median_prediction_min", "#777777"),
        ("linear_regression", "linear_regression_prediction_min", "#1f77b4"),
        ("random_forest", "random_forest_prediction_min", "#2ca02c"),
    ]

    fig, axes = plt.subplots(1, len(timing_order), figsize=(15, 6), sharex=False, sharey=False)
    if len(timing_order) == 1:
        axes = [axes]

    for ax, timing in zip(axes, timing_order, strict=True):
        rows = predictions[predictions["prediction_timing"] == timing]
        actual = rows[TARGET]
        prediction_columns = [column for _, column, _ in model_specs]
        axis_min = max(0, float(min(actual.min(), rows[prediction_columns].min().min())) - 5)
        axis_max = float(max(actual.max(), rows[prediction_columns].max().max())) + 5
        ax.plot([axis_min, axis_max], [axis_min, axis_max], color="#222222", linestyle="--", linewidth=1.1)

        for model_name, column, color in model_specs:
            mae = float(
                results.loc[
                    (results["prediction_timing"] == timing)
                    & (results["model_name"] == model_name),
                    "mae_min",
                ].iloc[0]
            )
            ax.scatter(
                actual,
                rows[column],
                alpha=0.78,
                s=44,
                color=color,
                label=f"{model_name} (MAE {mae:.1f})",
            )

        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.set_title(timing.replace("_", " "))
        ax.set_xlabel("Actual remaining minutes")
        ax.set_ylabel("Predicted remaining minutes")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("V2 Live-Realistic Clearance Nowcast", y=1.02)
    fig.tight_layout()
    fig.savefig(PREDICTED_VS_ACTUAL_PNG, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    metrics = load_metrics()
    entries = load_entries()
    dataset = build_nowcast_dataset(metrics, entries)

    prediction_tables = []
    result_tables = []
    importance_tables = []

    for timing in PREDICTION_MOMENTS.values():
        timing_rows = dataset[dataset["prediction_timing"] == timing].copy()
        predictions, results, fitted_models, holdout_rows = evaluate_timing_group(timing, timing_rows)
        prediction_tables.append(predictions)
        result_tables.append(results)

        best_model_row = results[results["model_name"] != "train_median_baseline"].sort_values("mae_min").iloc[0]
        best_model_name = str(best_model_row["model_name"])
        importance_tables.append(
            build_feature_importance(
                timing,
                best_model_name,
                fitted_models[best_model_name],
                holdout_rows,
            )
        )

    predictions = pd.concat(prediction_tables, ignore_index=True)
    results = pd.concat(result_tables, ignore_index=True).sort_values(
        ["prediction_timing", "mae_min"]
    )
    feature_importance = pd.concat(importance_tables, ignore_index=True)

    dataset.to_csv(DATASET_CSV, index=False)
    predictions.to_csv(PREDICTIONS_CSV, index=False)
    results.to_csv(RESULTS_CSV, index=False)
    feature_importance.to_csv(FEATURE_IMPORTANCE_CSV, index=False)
    save_predicted_vs_actual_plot(predictions, results)

    print("Saved:")
    print(f"- {DATASET_CSV}")
    print(f"- {PREDICTIONS_CSV}")
    print(f"- {RESULTS_CSV}")
    print(f"- {FEATURE_IMPORTANCE_CSV}")
    print(f"- {PREDICTED_VS_ACTUAL_PNG}")
    print()
    print("V2 live-realistic model comparison:")
    print(
        results[
            [
                "prediction_timing",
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
    print("Best-model holdout permutation importances:")
    print(feature_importance.groupby("prediction_timing", group_keys=False).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
