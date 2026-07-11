"""
Baseline model for North Station half-hour entries.

This is a starter model, not the final research analysis. The idea is simple:
for each 30-minute time bin, estimate "normal" North Station entries from days
in the same broad day bucket:

- Mon-Thu
- Friday
- Saturday
- Sunday

Later, game-day excess can be computed as:

    actual entries - expected baseline entries

If an events.csv file exists, this script will exclude those dates from the
baseline training set so game nights do not inflate the normal profile. It
uses an 80/20 split of non-event dates for validation, then rebuilds the final
exported baseline using 100% of non-event dates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
ENTRIES_CSV = PROJECT_DIR / "north_station_total_entries.csv"
EVENTS_CSV = PROJECT_DIR / "events.csv"
OUTPUT_DIR = PROJECT_DIR / "model_outputs"


def parse_time_period(value: str) -> str:
    """Convert values like '(21:30:00)' into '21:30'."""
    cleaned = str(value).strip().strip("()")
    return pd.to_datetime(cleaned, format="%H:%M:%S").strftime("%H:%M")


def assign_day_bucket(service_date: pd.Timestamp) -> str:
    day_name = service_date.day_name()
    if day_name in {"Monday", "Tuesday", "Wednesday", "Thursday"}:
        return "Mon-Thu"
    return day_name


def load_entries(path: Path = ENTRIES_CSV) -> pd.DataFrame:
    entries = pd.read_csv(path, parse_dates=["service_date"])
    entries["time_bin"] = entries["time_period"].map(parse_time_period)
    entries["day_name"] = entries["service_date"].dt.day_name()
    entries["day_bucket"] = entries["service_date"].map(assign_day_bucket)
    entries["month"] = entries["service_date"].dt.month
    entries["is_game_season"] = entries["month"].isin([10, 11, 12, 1, 2, 3, 4])

    return entries.rename(
        columns={"total_north_station_entries": "actual_entries"}
    )


def load_event_dates(path: Path = EVENTS_CSV) -> set[pd.Timestamp]:
    if not path.exists():
        return set()

    events = pd.read_csv(path)
    date_col = None
    for candidate in ["date", "service_date", "event_date"]:
        if candidate in events.columns:
            date_col = candidate
            break

    if date_col is None:
        raise ValueError(
            f"{path.name} exists, but it needs a date/service_date/event_date column."
        )

    return set(pd.to_datetime(events[date_col]).dt.normalize())


def build_baseline_profile(training_rows: pd.DataFrame) -> pd.DataFrame:
    profile = (
        training_rows.groupby(["day_bucket", "time_bin"], as_index=False)
        .agg(
            baseline_mean_entries=("actual_entries", "mean"),
            baseline_median_entries=("actual_entries", "median"),
            baseline_std_entries=("actual_entries", "std"),
            baseline_q10_entries=("actual_entries", lambda s: s.quantile(0.10)),
            baseline_q90_entries=("actual_entries", lambda s: s.quantile(0.90)),
            training_observations=("actual_entries", "size"),
        )
        .sort_values(["day_bucket", "time_bin"])
    )
    return profile


def attach_baseline(entries: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    modeled = entries.merge(profile, on=["day_bucket", "time_bin"], how="left")
    modeled["excess_entries"] = (
        modeled["actual_entries"] - modeled["baseline_mean_entries"]
    )
    modeled["excess_vs_median_entries"] = (
        modeled["actual_entries"] - modeled["baseline_median_entries"]
    )
    return modeled


def split_non_event_dates(
    entries: pd.DataFrame, event_dates: set[pd.Timestamp], train_fraction: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    normal_entries = entries.copy()
    if event_dates:
        normal_entries = normal_entries[
            ~normal_entries["service_date"].dt.normalize().isin(event_dates)
        ]

    unique_dates = pd.Series(sorted(normal_entries["service_date"].dt.normalize().unique()))
    split_index = int(len(unique_dates) * train_fraction)
    train_dates = set(unique_dates.iloc[:split_index])
    holdout_dates = set(unique_dates.iloc[split_index:])

    train = normal_entries[
        normal_entries["service_date"].dt.normalize().isin(train_dates)
    ].copy()
    holdout = normal_entries[
        normal_entries["service_date"].dt.normalize().isin(holdout_dates)
    ].copy()

    return train, holdout


def remove_event_dates(
    entries: pd.DataFrame, event_dates: set[pd.Timestamp]
) -> pd.DataFrame:
    if not event_dates:
        return entries.copy()

    return entries[
        ~entries["service_date"].dt.normalize().isin(event_dates)
    ].copy()


def temporal_holdout_summary(
    training_rows: pd.DataFrame, holdout_rows: pd.DataFrame
) -> pd.DataFrame:
    profile = build_baseline_profile(training_rows)
    scored = attach_baseline(holdout_rows, profile).dropna(subset=["baseline_mean_entries"])
    scored["abs_error"] = (scored["actual_entries"] - scored["baseline_mean_entries"]).abs()
    scored["squared_error"] = (
        scored["actual_entries"] - scored["baseline_mean_entries"]
    ) ** 2

    summary = (
        scored.groupby("day_bucket", as_index=False)
        .agg(
            holdout_rows=("actual_entries", "size"),
            mae_entries=("abs_error", "mean"),
            rmse_entries=("squared_error", lambda s: float(np.sqrt(s.mean()))),
            mean_actual_entries=("actual_entries", "mean"),
            mean_baseline_entries=("baseline_mean_entries", "mean"),
        )
        .sort_values("day_bucket")
    )

    overall = pd.DataFrame(
        [
            {
                "day_bucket": "OVERALL",
                "holdout_rows": len(scored),
                "mae_entries": scored["abs_error"].mean(),
                "rmse_entries": float(np.sqrt(scored["squared_error"].mean())),
                "mean_actual_entries": scored["actual_entries"].mean(),
                "mean_baseline_entries": scored["baseline_mean_entries"].mean(),
            }
        ]
    )
    return pd.concat([summary, overall], ignore_index=True)

def save_baseline_plot(profile: pd.DataFrame, output_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping plot.")
        return

    ordered_buckets = ["Mon-Thu", "Friday", "Saturday", "Sunday"]
    fig, ax = plt.subplots(figsize=(12, 6))

    for bucket in ordered_buckets:
        rows = profile[profile["day_bucket"] == bucket]
        ax.plot(rows["time_bin"], rows["baseline_mean_entries"], label=bucket)

    ax.set_title("Baseline North Station Entries by Day Bucket")
    ax.set_xlabel("Time of day")
    ax.set_ylabel("Expected entries per 30-minute bin")
    ax.legend()
    ax.grid(alpha=0.25)

    tick_positions = list(range(0, 48, 4))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(profile["time_bin"].drop_duplicates().iloc[tick_positions], rotation=45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    entries = load_entries()
    event_dates = load_event_dates()

    validation_training, validation_holdout = split_non_event_dates(entries, event_dates)
    final_baseline_training = remove_event_dates(entries, event_dates)

    if event_dates:
        print(f"Excluded {len(event_dates)} event dates before splitting train/test.")
    else:
        print("No events.csv found, so this baseline uses all available dates.")
        print("Add events.csv later to exclude TD Garden game dates from the baseline.")

    print(
        f"Validation: training on "
        f"{validation_training['service_date'].dt.normalize().nunique()} "
        f"non-event dates and testing on "
        f"{validation_holdout['service_date'].dt.normalize().nunique()} non-event dates."
    )
    print(
        f"Final baseline: training on "
        f"{final_baseline_training['service_date'].dt.normalize().nunique()} "
        f"non-event dates."
    )

    final_profile = build_baseline_profile(final_baseline_training)
    modeled_entries = attach_baseline(entries, final_profile)
    diagnostics = temporal_holdout_summary(validation_training, validation_holdout)

    final_profile.to_csv(OUTPUT_DIR / "baseline_profiles.csv", index=False)
    modeled_entries.to_csv(OUTPUT_DIR / "entries_with_baseline.csv", index=False)
    diagnostics.to_csv(OUTPUT_DIR / "baseline_holdout_diagnostics.csv", index=False)
    save_baseline_plot(final_profile, OUTPUT_DIR / "baseline_profiles.png")

    print("\nSaved:")
    print(f"- {OUTPUT_DIR / 'baseline_profiles.csv'}")
    print(f"- {OUTPUT_DIR / 'entries_with_baseline.csv'}")
    print(f"- {OUTPUT_DIR / 'baseline_holdout_diagnostics.csv'}")
    print(f"- {OUTPUT_DIR / 'baseline_profiles.png'}")
    print("\nHoldout diagnostics:")
    print(diagnostics.to_string(index=False))


if __name__ == "__main__":
    main()
