"""
Starter disruption/decay models for TD Garden event nights.

Inputs:
- model_outputs/entries_with_baseline.csv
- events.csv

Outputs:
- model_outputs/event_disruption_windows.csv
- model_outputs/composite_decay_curve.csv
- model_outputs/disruption_model_results.csv
- model_outputs/disruption_model_predictions.csv
- model_outputs/composite_decay_models.png

Important assumption:
events.csv currently has event dates, but not actual game end times. If an
`end_time` column is added later, this script will use it. Until then, it uses
sport-specific assumed end times so the workflow can be tested.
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

EVENT_WINDOWS_CSV = OUTPUT_DIR / "event_disruption_windows.csv"
COMPOSITE_CURVE_CSV = OUTPUT_DIR / "composite_decay_curve.csv"
MODEL_RESULTS_CSV = OUTPUT_DIR / "disruption_model_results.csv"
MODEL_PREDICTIONS_CSV = OUTPUT_DIR / "disruption_model_predictions.csv"
MODEL_PLOT = OUTPUT_DIR / "composite_decay_models.png"

# These are intentionally visible assumptions. Replace by adding real `end_time`
# values to events.csv when actual game-end data is available.
ASSUMED_END_TIMES = {
    "Celtics": "22:00",
    "Bruins": "21:45",
}

POST_EVENT_WINDOW_MINUTES = 180
MINUTES_PER_BIN = 30
MIN_EXCESS_FOR_DECAY = 1.0


@dataclass
class FitResult:
    model_name: str
    n_points: int
    parameters: dict[str, float]
    sse: float
    rmse: float
    aic: float
    half_life_min: float | None


def exponential_decay(minutes: np.ndarray, amplitude: float, theta: float) -> np.ndarray:
    return amplitude * np.exp(-theta * minutes)


def linear_decay(minutes: np.ndarray, amplitude: float, drain_rate: float) -> np.ndarray:
    return np.maximum(amplitude - drain_rate * minutes, 0)


def double_exponential_decay(
    minutes: np.ndarray, amplitude_fast: float, theta_fast: float, amplitude_slow: float, theta_slow: float
) -> np.ndarray:
    return (
        amplitude_fast * np.exp(-theta_fast * minutes)
        + amplitude_slow * np.exp(-theta_slow * minutes)
    )


def aic(n: int, sse: float, k: int) -> float:
    if n <= 0:
        return np.nan
    return n * np.log(max(sse, 1e-9) / n) + 2 * k


def parse_event_end_datetime(row: pd.Series) -> tuple[pd.Timestamp, str]:
    event_date = pd.to_datetime(row["date"]).normalize()

    for candidate in ["end_time", "estimated_end_time"]:
        if candidate in row.index and pd.notna(row[candidate]) and str(row[candidate]).strip():
            end_time = str(row[candidate]).strip()
            return pd.to_datetime(f"{event_date.date()} {end_time}"), candidate

    sport = str(row.get("sport", "")).strip()
    assumed_end_time = ASSUMED_END_TIMES.get(sport, "22:00")
    return pd.to_datetime(f"{event_date.date()} {assumed_end_time}"), "assumed_by_sport"


def load_entries() -> pd.DataFrame:
    entries = pd.read_csv(ENTRIES_WITH_BASELINE_CSV, parse_dates=["service_date"])
    entries["service_datetime"] = pd.to_datetime(
        entries["service_date"].dt.strftime("%Y-%m-%d") + " " + entries["time_bin"]
    )
    return entries


def load_events() -> pd.DataFrame:
    events = pd.read_csv(EVENTS_CSV, parse_dates=["date"])
    parsed = events.apply(parse_event_end_datetime, axis=1, result_type="expand")
    events["event_end_datetime"] = parsed[0]
    events["event_end_source"] = parsed[1]
    events["event_id"] = (
        events["date"].dt.strftime("%Y-%m-%d")
        + "_"
        + events["sport"].astype(str)
        + "_"
        + events["opponent"].astype(str).str.replace(r"[^A-Za-z0-9]+", "-", regex=True)
    )
    return events


def build_event_windows(entries: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    windows = []

    for event in events.itertuples(index=False):
        event_end = event.event_end_datetime
        window_start = event_end
        window_end = event_end + pd.Timedelta(minutes=POST_EVENT_WINDOW_MINUTES)

        rows = entries[
            (entries["service_datetime"] >= window_start)
            & (entries["service_datetime"] <= window_end)
        ].copy()

        if rows.empty:
            continue

        rows["event_id"] = event.event_id
        rows["event_date"] = event.date
        rows["sport"] = event.sport
        rows["season"] = event.season
        rows["season_type"] = event.season_type
        rows["opponent"] = event.opponent
        rows["attendance"] = event.attendance
        rows["event_end_datetime"] = event_end
        rows["event_end_source"] = event.event_end_source
        rows["minutes_since_event_end"] = (
            rows["service_datetime"] - event_end
        ).dt.total_seconds() / 60
        windows.append(rows)

    if not windows:
        return pd.DataFrame()

    event_windows = pd.concat(windows, ignore_index=True)
    event_windows["positive_excess_entries"] = event_windows["excess_entries"].clip(lower=0)
    return event_windows


def build_composite_curve(event_windows: pd.DataFrame) -> pd.DataFrame:
    composite = (
        event_windows.groupby("minutes_since_event_end", as_index=False)
        .agg(
            mean_excess_entries=("excess_entries", "mean"),
            median_excess_entries=("excess_entries", "median"),
            mean_positive_excess_entries=("positive_excess_entries", "mean"),
            event_count=("event_id", "nunique"),
            observations=("excess_entries", "size"),
        )
        .sort_values("minutes_since_event_end")
    )
    return composite


def fit_exponential(minutes: np.ndarray, excess: np.ndarray) -> FitResult:
    amplitude_guess = max(float(excess[0]), 1.0)
    params, _ = curve_fit(
        exponential_decay,
        minutes,
        excess,
        p0=[amplitude_guess, 0.02],
        bounds=([0, 1e-6], [np.inf, 1.0]),
        maxfev=10000,
    )
    pred = exponential_decay(minutes, *params)
    sse = float(np.sum((excess - pred) ** 2))
    theta = float(params[1])
    return FitResult(
        model_name="exponential",
        n_points=len(excess),
        parameters={"amplitude": float(params[0]), "theta": theta},
        sse=sse,
        rmse=float(np.sqrt(sse / len(excess))),
        aic=aic(len(excess), sse, 2),
        half_life_min=float(np.log(2) / theta),
    )


def fit_linear(minutes: np.ndarray, excess: np.ndarray) -> FitResult:
    amplitude_guess = max(float(excess[0]), 1.0)
    drain_guess = amplitude_guess / max(float(minutes[-1]), 1.0)
    params, _ = curve_fit(
        linear_decay,
        minutes,
        excess,
        p0=[amplitude_guess, drain_guess],
        bounds=([0, 0], [np.inf, np.inf]),
        maxfev=10000,
    )
    pred = linear_decay(minutes, *params)
    sse = float(np.sum((excess - pred) ** 2))
    drain_rate = float(params[1])
    half_life = float((params[0] / 2) / drain_rate) if drain_rate > 0 else None
    return FitResult(
        model_name="linear_constant_drain",
        n_points=len(excess),
        parameters={"amplitude": float(params[0]), "drain_rate_per_min": drain_rate},
        sse=sse,
        rmse=float(np.sqrt(sse / len(excess))),
        aic=aic(len(excess), sse, 2),
        half_life_min=half_life,
    )


def fit_double_exponential(minutes: np.ndarray, excess: np.ndarray) -> FitResult:
    amplitude_guess = max(float(excess[0]), 1.0)
    params, _ = curve_fit(
        double_exponential_decay,
        minutes,
        excess,
        p0=[amplitude_guess * 0.7, 0.04, amplitude_guess * 0.3, 0.005],
        bounds=([0, 1e-6, 0, 1e-6], [np.inf, 1.0, np.inf, 1.0]),
        maxfev=20000,
    )
    pred = double_exponential_decay(minutes, *params)
    sse = float(np.sum((excess - pred) ** 2))

    dense_minutes = np.linspace(0, max(minutes), 1000)
    dense_pred = double_exponential_decay(dense_minutes, *params)
    half_target = dense_pred[0] / 2
    below_half = np.where(dense_pred <= half_target)[0]
    half_life = float(dense_minutes[below_half[0]]) if len(below_half) else None

    return FitResult(
        model_name="double_exponential",
        n_points=len(excess),
        parameters={
            "amplitude_fast": float(params[0]),
            "theta_fast": float(params[1]),
            "amplitude_slow": float(params[2]),
            "theta_slow": float(params[3]),
        },
        sse=sse,
        rmse=float(np.sqrt(sse / len(excess))),
        aic=aic(len(excess), sse, 4),
        half_life_min=half_life,
    )


def fit_decay_models(composite: pd.DataFrame) -> tuple[list[FitResult], pd.DataFrame]:
    fit_rows = composite[
        composite["mean_positive_excess_entries"] >= MIN_EXCESS_FOR_DECAY
    ].copy()

    minutes = fit_rows["minutes_since_event_end"].to_numpy(dtype=float)
    excess = fit_rows["mean_positive_excess_entries"].to_numpy(dtype=float)

    if len(fit_rows) < 4:
        raise ValueError("Need at least 4 post-event time bins with positive excess to fit models.")

    results = [
        fit_exponential(minutes, excess),
        fit_linear(minutes, excess),
        fit_double_exponential(minutes, excess),
    ]

    prediction_grid = pd.DataFrame(
        {
            "minutes_since_event_end": np.arange(
                0, POST_EVENT_WINDOW_MINUTES + MINUTES_PER_BIN, MINUTES_PER_BIN
            )
        }
    )
    grid = prediction_grid["minutes_since_event_end"].to_numpy(dtype=float)

    for result in results:
        params = result.parameters
        if result.model_name == "exponential":
            prediction_grid[result.model_name] = exponential_decay(
                grid, params["amplitude"], params["theta"]
            )
        elif result.model_name == "linear_constant_drain":
            prediction_grid[result.model_name] = linear_decay(
                grid, params["amplitude"], params["drain_rate_per_min"]
            )
        elif result.model_name == "double_exponential":
            prediction_grid[result.model_name] = double_exponential_decay(
                grid,
                params["amplitude_fast"],
                params["theta_fast"],
                params["amplitude_slow"],
                params["theta_slow"],
            )

    return results, prediction_grid


def save_results(results: list[FitResult]) -> pd.DataFrame:
    rows = []
    best_aic = min(result.aic for result in results)
    for result in sorted(results, key=lambda item: item.aic):
        row = {
            "model_name": result.model_name,
            "n_points": result.n_points,
            "sse": result.sse,
            "rmse": result.rmse,
            "aic": result.aic,
            "delta_aic": result.aic - best_aic,
            "half_life_min": result.half_life_min,
        }
        row.update(result.parameters)
        rows.append(row)
    output = pd.DataFrame(rows)
    output.to_csv(MODEL_RESULTS_CSV, index=False)
    return output


def save_plot(composite: pd.DataFrame, predictions: pd.DataFrame) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        composite["minutes_since_event_end"],
        composite["mean_positive_excess_entries"],
        label="Composite observed excess",
        color="#1f77b4",
    )
    ax.plot(
        predictions["minutes_since_event_end"],
        predictions["exponential"],
        label="Exponential",
        color="#d62728",
    )
    ax.plot(
        predictions["minutes_since_event_end"],
        predictions["linear_constant_drain"],
        label="Linear / constant drain",
        color="#2ca02c",
    )
    ax.plot(
        predictions["minutes_since_event_end"],
        predictions["double_exponential"],
        label="Double exponential",
        color="#9467bd",
    )

    ax.set_title("Composite Post-Event North Station Excess Entries")
    ax.set_xlabel("Minutes since estimated event end")
    ax.set_ylabel("Mean positive excess entries per 30-minute bin")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(MODEL_PLOT, dpi=160)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    entries = load_entries()
    events = load_events()
    event_windows = build_event_windows(entries, events)

    if event_windows.empty:
        raise ValueError("No event windows were created. Check event dates and baseline entries.")

    composite = build_composite_curve(event_windows)
    results, predictions = fit_decay_models(composite)
    results_table = save_results(results)

    event_windows.to_csv(EVENT_WINDOWS_CSV, index=False)
    composite.to_csv(COMPOSITE_CURVE_CSV, index=False)
    predictions.to_csv(MODEL_PREDICTIONS_CSV, index=False)
    save_plot(composite, predictions)

    print("Saved:")
    print(f"- {EVENT_WINDOWS_CSV}")
    print(f"- {COMPOSITE_CURVE_CSV}")
    print(f"- {MODEL_RESULTS_CSV}")
    print(f"- {MODEL_PREDICTIONS_CSV}")
    print(f"- {MODEL_PLOT}")
    print()
    print("Event end time sources:")
    print(events["event_end_source"].value_counts().to_string())
    print()
    print("Model comparison:")
    print(results_table.to_string(index=False))


if __name__ == "__main__":
    main()
