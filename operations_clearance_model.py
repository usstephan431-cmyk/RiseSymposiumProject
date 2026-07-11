"""
Operations-focused clearance model for TD Garden event crowds.

This script shifts the project from "is there a surge?" to:

- When does the event crowd actually peak at North Station?
- How long does it take to fall by half?
- How long until it is practically back to normal?
- Does the crowd behave more like exponential dispersal or linear draining?
- What operational response does that imply?

It aligns each event by the observed peak in excess station entries, not only by
estimated game end time. That is more useful for station operations because the
station peak happens after people walk from TD Garden and tap through faregates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "model_outputs"
ENTRIES_WITH_BASELINE_CSV = OUTPUT_DIR / "entries_with_baseline.csv"
EVENTS_CSV = PROJECT_DIR / "events.csv"
BASELINE_DIAGNOSTICS_CSV = OUTPUT_DIR / "baseline_holdout_diagnostics.csv"

EVENT_CLEARANCE_CSV = OUTPUT_DIR / "event_clearance_metrics.csv"
COMPOSITE_PEAK_DECAY_CSV = OUTPUT_DIR / "observed_peak_composite_decay.csv"
CLEARANCE_MODEL_RESULTS_CSV = OUTPUT_DIR / "operations_clearance_model_results.csv"
RECOMMENDATIONS_CSV = OUTPUT_DIR / "operations_recommendations.csv"
CLEARANCE_PNG = OUTPUT_DIR / "operations_clearance_curve.png"
CLEARANCE_BY_BUCKET_PNG = OUTPUT_DIR / "operations_clearance_by_day_bucket.png"

ASSUMED_END_TIMES = {
    "Celtics": "22:00",
    "Bruins": "21:45",
}

# Search near the estimated event end for the station surge. This is wide enough
# to handle uncertain game endings, overtime, walking time, and 30-minute bins.
PEAK_SEARCH_BEFORE_ESTIMATED_END_MIN = 90
PEAK_SEARCH_AFTER_ESTIMATED_END_MIN = 90
POST_PEAK_ANALYSIS_MIN = 180
MINUTES_PER_BIN = 30


def exponential_decay(minutes: np.ndarray, amplitude: float, theta: float) -> np.ndarray:
    return amplitude * np.exp(-theta * minutes)


def linear_decay(minutes: np.ndarray, amplitude: float, drain_rate: float) -> np.ndarray:
    return np.maximum(amplitude - drain_rate * minutes, 0)


def parse_event_end_datetime(row: pd.Series) -> tuple[pd.Timestamp, str]:
    event_date = pd.to_datetime(row["date"]).normalize()

    for candidate in ["end_time", "estimated_end_time"]:
        if candidate in row.index and pd.notna(row[candidate]) and str(row[candidate]).strip():
            return pd.to_datetime(f"{event_date.date()} {row[candidate]}"), candidate

    sport = str(row.get("sport", "")).strip()
    assumed_end_time = ASSUMED_END_TIMES.get(sport, "22:00")
    return pd.to_datetime(f"{event_date.date()} {assumed_end_time}"), "assumed_by_sport"


def assign_day_bucket(date: pd.Timestamp) -> str:
    day_name = date.day_name()
    if day_name in {"Monday", "Tuesday", "Wednesday", "Thursday"}:
        return "Mon-Thu"
    return day_name


def load_normal_band() -> float:
    diagnostics = pd.read_csv(BASELINE_DIAGNOSTICS_CSV)
    overall = diagnostics[diagnostics["day_bucket"] == "OVERALL"]
    if overall.empty:
        return float(diagnostics["mae_entries"].mean())
    return float(overall["mae_entries"].iloc[0])


def load_entries() -> pd.DataFrame:
    entries = pd.read_csv(ENTRIES_WITH_BASELINE_CSV, parse_dates=["service_date"])
    entries["service_datetime"] = pd.to_datetime(
        entries["service_date"].dt.strftime("%Y-%m-%d") + " " + entries["time_bin"]
    )
    entries["positive_excess_entries"] = entries["excess_entries"].clip(lower=0)
    return entries


def load_events() -> pd.DataFrame:
    events = pd.read_csv(EVENTS_CSV, parse_dates=["date"])
    parsed = events.apply(parse_event_end_datetime, axis=1, result_type="expand")
    events["estimated_event_end_datetime"] = parsed[0]
    events["event_end_source"] = parsed[1]
    events["event_day_name"] = events["date"].dt.day_name()
    events["event_day_bucket"] = events["date"].map(assign_day_bucket)
    events["event_id"] = (
        events["date"].dt.strftime("%Y-%m-%d")
        + "_"
        + events["sport"].astype(str)
        + "_"
        + events["opponent"].astype(str).str.replace(r"[^A-Za-z0-9]+", "-", regex=True)
    )
    return events


def crossing_time(rows: pd.DataFrame, threshold: float, value_col: str = "positive_excess_entries") -> float | None:
    ordered = rows.sort_values("minutes_since_observed_peak")
    prev_time = None
    prev_value = None

    for row in ordered.itertuples(index=False):
        minute = float(row.minutes_since_observed_peak)
        value = float(getattr(row, value_col))

        if minute == 0 and value <= threshold:
            return 0.0

        if prev_time is not None and prev_value is not None:
            if prev_value > threshold and value <= threshold:
                if prev_value == value:
                    return minute
                fraction = (prev_value - threshold) / (prev_value - value)
                return float(prev_time + fraction * (minute - prev_time))

        prev_time = minute
        prev_value = value

    return None


def build_event_windows_and_metrics(
    entries: pd.DataFrame, events: pd.DataFrame, normal_band_entries: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    aligned_windows = []
    metrics = []

    for event in events.itertuples(index=False):
        search_start = event.estimated_event_end_datetime - pd.Timedelta(minutes=PEAK_SEARCH_BEFORE_ESTIMATED_END_MIN)
        search_end = event.estimated_event_end_datetime + pd.Timedelta(minutes=PEAK_SEARCH_AFTER_ESTIMATED_END_MIN)

        search_rows = entries[
            (entries["service_datetime"] >= search_start)
            & (entries["service_datetime"] <= search_end)
        ].copy()
        if search_rows.empty:
            continue

        peak_idx = search_rows["excess_entries"].idxmax()
        peak_row = search_rows.loc[peak_idx]
        peak_time = peak_row["service_datetime"]
        peak_excess = float(peak_row["excess_entries"])

        window_end = peak_time + pd.Timedelta(minutes=POST_PEAK_ANALYSIS_MIN)
        window_rows = entries[
            (entries["service_datetime"] >= peak_time)
            & (entries["service_datetime"] <= window_end)
        ].copy()
        if window_rows.empty:
            continue

        window_rows["event_id"] = event.event_id
        window_rows["event_date"] = event.date
        window_rows["sport"] = event.sport
        window_rows["season"] = event.season
        window_rows["season_type"] = event.season_type
        window_rows["opponent"] = event.opponent
        window_rows["attendance"] = event.attendance
        window_rows["event_day_bucket"] = event.event_day_bucket
        window_rows["event_day_name"] = event.event_day_name
        window_rows["estimated_event_end_datetime"] = event.estimated_event_end_datetime
        window_rows["event_end_source"] = event.event_end_source
        window_rows["observed_peak_datetime"] = peak_time
        window_rows["minutes_from_estimated_end_to_peak"] = (
            peak_time - event.estimated_event_end_datetime
        ).total_seconds() / 60
        window_rows["minutes_since_observed_peak"] = (
            window_rows["service_datetime"] - peak_time
        ).dt.total_seconds() / 60
        window_rows["positive_excess_entries"] = window_rows["excess_entries"].clip(lower=0)
        aligned_windows.append(window_rows)

        post_peak = window_rows[window_rows["minutes_since_observed_peak"] >= 0].copy()
        half_life_min = crossing_time(post_peak, max(peak_excess, 0) / 2)
        return_to_normal_min = crossing_time(post_peak, normal_band_entries)

        metrics.append(
            {
                "event_id": event.event_id,
                "event_date": event.date,
                "sport": event.sport,
                "season": event.season,
                "season_type": event.season_type,
                "opponent": event.opponent,
                "event_day_bucket": event.event_day_bucket,
                "attendance": event.attendance,
                "estimated_event_end_datetime": event.estimated_event_end_datetime,
                "event_end_source": event.event_end_source,
                "observed_peak_datetime": peak_time,
                "minutes_from_estimated_end_to_peak": (peak_time - event.estimated_event_end_datetime).total_seconds() / 60,
                "peak_actual_entries": float(peak_row["actual_entries"]),
                "peak_baseline_entries": float(peak_row["baseline_mean_entries"]),
                "peak_excess_entries": peak_excess,
                "baseline_normal_band_entries": normal_band_entries,
                "has_clear_surge": peak_excess > normal_band_entries,
                "observed_half_life_min": half_life_min,
                "return_to_normal_min": return_to_normal_min,
                "returned_to_normal_within_window": return_to_normal_min is not None,
                "support_needed_until_min": return_to_normal_min if return_to_normal_min is not None else POST_PEAK_ANALYSIS_MIN,
            }
        )

    if not aligned_windows:
        raise ValueError("No event windows created. Check event dates and entries.")

    return pd.concat(aligned_windows, ignore_index=True), pd.DataFrame(metrics)


def build_composite_peak_decay(aligned_windows: pd.DataFrame) -> pd.DataFrame:
    return (
        aligned_windows.groupby(["minutes_since_observed_peak"], as_index=False)
        .agg(
            mean_excess_entries=("excess_entries", "mean"),
            median_excess_entries=("excess_entries", "median"),
            mean_positive_excess_entries=("positive_excess_entries", "mean"),
            event_count=("event_id", "nunique"),
            observations=("excess_entries", "size"),
        )
        .sort_values("minutes_since_observed_peak")
    )


def fit_models(composite: pd.DataFrame) -> pd.DataFrame:
    fit_rows = composite[composite["minutes_since_observed_peak"] >= 0].copy()
    minutes = fit_rows["minutes_since_observed_peak"].to_numpy(dtype=float)
    excess = fit_rows["mean_positive_excess_entries"].to_numpy(dtype=float)

    exp_params, _ = curve_fit(
        exponential_decay,
        minutes,
        excess,
        p0=[max(excess[0], 1.0), 0.02],
        bounds=([0, 1e-6], [np.inf, 1.0]),
        maxfev=10000,
    )
    lin_params, _ = curve_fit(
        linear_decay,
        minutes,
        excess,
        p0=[max(excess[0], 1.0), max(excess[0], 1.0) / max(minutes[-1], 1.0)],
        bounds=([0, 0], [np.inf, np.inf]),
        maxfev=10000,
    )

    rows = []
    for model_name, params, pred, k in [
        ("exponential", exp_params, exponential_decay(minutes, *exp_params), 2),
        ("linear_constant_drain", lin_params, linear_decay(minutes, *lin_params), 2),
    ]:
        sse = float(np.sum((excess - pred) ** 2))
        rmse = float(np.sqrt(sse / len(excess)))
        aic = float(len(excess) * np.log(max(sse, 1e-9) / len(excess)) + 2 * k)
        if model_name == "exponential":
            half_life = float(np.log(2) / params[1])
            rows.append(
                {
                    "model_name": model_name,
                    "amplitude": float(params[0]),
                    "theta": float(params[1]),
                    "drain_rate_per_min": np.nan,
                    "half_life_min": half_life,
                    "rmse": rmse,
                    "sse": sse,
                    "aic": aic,
                }
            )
        else:
            half_life = float((params[0] / 2) / params[1]) if params[1] > 0 else np.nan
            rows.append(
                {
                    "model_name": model_name,
                    "amplitude": float(params[0]),
                    "theta": np.nan,
                    "drain_rate_per_min": float(params[1]),
                    "half_life_min": half_life,
                    "rmse": rmse,
                    "sse": sse,
                    "aic": aic,
                }
            )

    results = pd.DataFrame(rows).sort_values("aic")
    results["delta_aic"] = results["aic"] - results["aic"].min()
    return results


def make_recommendations(metrics: pd.DataFrame, model_results: pd.DataFrame, normal_band_entries: float) -> pd.DataFrame:
    clear_events = metrics[metrics["has_clear_surge"]].copy()
    best_model = model_results.sort_values("aic").iloc[0]

    median_peak = float(clear_events["peak_excess_entries"].median())
    median_half_life = float(clear_events["observed_half_life_min"].median())
    median_return = float(clear_events["support_needed_until_min"].median())
    p75_return = float(clear_events["support_needed_until_min"].quantile(0.75))

    if best_model["model_name"] == "linear_constant_drain":
        bottleneck = "throughput-limited / constant-drain pattern"
        primary_action = "prioritize train capacity, platform flow, and keeping post-event service active through the clearance window"
    else:
        bottleneck = "dispersal-limited / exponential pattern"
        primary_action = "prioritize crowd routing, signage, and station staffing to spread arrivals and reduce the initial peak"

    rows = [
        {
            "decision_question": "How large is the typical event shock?",
            "result": f"Median observed peak excess is {median_peak:.0f} entries above baseline.",
            "operational_use": "Sets the scale of post-event staffing and platform monitoring.",
        },
        {
            "decision_question": "How fast does the crowd fall by half?",
            "result": f"Median observed half-life is {median_half_life:.1f} minutes after the station peak.",
            "operational_use": "Measures how quickly the worst crowd pressure eases.",
        },
        {
            "decision_question": "How long should extra support stay active?",
            "result": f"Median return-to-normal is {median_return:.1f} minutes; 75th percentile is {p75_return:.1f} minutes. Normal is defined as within {normal_band_entries:.1f} entries of baseline.",
            "operational_use": "A practical rule for how long to keep extra staffing or service attention at North Station.",
        },
        {
            "decision_question": "What kind of bottleneck does the shape suggest?",
            "result": f"Best-fit shape is {best_model['model_name']} ({bottleneck}).",
            "operational_use": primary_action,
        },
    ]
    return pd.DataFrame(rows)


def save_plots(composite: pd.DataFrame, metrics: pd.DataFrame, normal_band_entries: float) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(
        composite["minutes_since_observed_peak"],
        composite["mean_positive_excess_entries"],
        color="#1f77b4",
        linewidth=2.5,
        marker="o",
        label="Mean positive excess after observed peak",
    )
    ax.axhline(normal_band_entries, color="#d62728", linestyle="--", linewidth=1.6, label="Return-to-normal threshold")
    ax.axvline(0, color="#333333", linestyle="--", linewidth=1.1)
    ax.set_title("Operational Clearance Curve After Observed Station Peak")
    ax.set_xlabel("Minutes since observed excess peak")
    ax.set_ylabel("Mean positive excess entries per 30-minute bin")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CLEARANCE_PNG, dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 7))
    ordered = ["Mon-Thu", "Friday", "Saturday", "Sunday"]
    clear_metrics = metrics[metrics["has_clear_surge"]].copy()
    data = [
        clear_metrics.loc[clear_metrics["event_day_bucket"] == bucket, "support_needed_until_min"].dropna()
        for bucket in ordered
    ]
    ax.boxplot(data, tick_labels=ordered, showmeans=True)
    ax.set_title("Post-Event Support Window by Baseline Day Bucket")
    ax.set_xlabel("Event day bucket")
    ax.set_ylabel("Minutes from observed peak until return-to-normal threshold")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(CLEARANCE_BY_BUCKET_PNG, dpi=170)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    normal_band_entries = load_normal_band()
    entries = load_entries()
    events = load_events()

    aligned_windows, metrics = build_event_windows_and_metrics(entries, events, normal_band_entries)
    composite = build_composite_peak_decay(aligned_windows)
    model_results = fit_models(composite)
    recommendations = make_recommendations(metrics, model_results, normal_band_entries)

    metrics.to_csv(EVENT_CLEARANCE_CSV, index=False)
    composite.to_csv(COMPOSITE_PEAK_DECAY_CSV, index=False)
    model_results.to_csv(CLEARANCE_MODEL_RESULTS_CSV, index=False)
    recommendations.to_csv(RECOMMENDATIONS_CSV, index=False)
    save_plots(composite, metrics, normal_band_entries)

    print("Saved:")
    print(f"- {EVENT_CLEARANCE_CSV}")
    print(f"- {COMPOSITE_PEAK_DECAY_CSV}")
    print(f"- {CLEARANCE_MODEL_RESULTS_CSV}")
    print(f"- {RECOMMENDATIONS_CSV}")
    print(f"- {CLEARANCE_PNG}")
    print(f"- {CLEARANCE_BY_BUCKET_PNG}")
    print()
    print(f"Return-to-normal threshold: {normal_band_entries:.2f} entries above baseline")
    print()
    print("Model comparison:")
    print(model_results.to_string(index=False))
    print()
    print("Operational recommendations:")
    print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()
