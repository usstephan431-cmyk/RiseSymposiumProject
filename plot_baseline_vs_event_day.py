"""
Plot actual event-day North Station entries against the baseline.

This creates composite event-day curves by aligning each TD Garden event to an
estimated event end time, then averaging actual entries and baseline entries at
each relative time.

Outputs include one overall graph and separate graphs for the same day buckets
used by the baseline model: Mon-Thu, Friday, Saturday, and Sunday.

If events.csv later gets real `end_time` values, this script will use them.
Until then, it uses the same visible assumptions as disruption_models.py.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "model_outputs"
ENTRIES_WITH_BASELINE_CSV = OUTPUT_DIR / "entries_with_baseline.csv"
EVENTS_CSV = PROJECT_DIR / "events.csv"

OUT_CSV = OUTPUT_DIR / "baseline_vs_event_day_curve.csv"
OUT_PNG = OUTPUT_DIR / "baseline_vs_event_day.png"
OUT_BY_BUCKET_CSV = OUTPUT_DIR / "baseline_vs_event_day_by_day_bucket_curve.csv"
OUT_BY_BUCKET_PNG = OUTPUT_DIR / "baseline_vs_event_day_by_day_bucket.png"

ASSUMED_END_TIMES = {
    "Celtics": "22:00",
    "Bruins": "21:45",
}

MINUTES_BEFORE_EVENT_END = 120
MINUTES_AFTER_EVENT_END = 180
ORDERED_BUCKETS = ["Mon-Thu", "Friday", "Saturday", "Sunday"]


def assign_day_bucket(date: pd.Timestamp) -> str:
    day_name = date.day_name()
    if day_name in {"Monday", "Tuesday", "Wednesday", "Thursday"}:
        return "Mon-Thu"
    return day_name


def parse_event_end_datetime(row: pd.Series) -> tuple[pd.Timestamp, str]:
    event_date = pd.to_datetime(row["date"]).normalize()

    for candidate in ["end_time", "estimated_end_time"]:
        if candidate in row.index and pd.notna(row[candidate]) and str(row[candidate]).strip():
            return pd.to_datetime(f"{event_date.date()} {row[candidate]}"), candidate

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


def align_events(entries: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    aligned_rows = []

    for event in events.itertuples(index=False):
        window_start = event.event_end_datetime - pd.Timedelta(minutes=MINUTES_BEFORE_EVENT_END)
        window_end = event.event_end_datetime + pd.Timedelta(minutes=MINUTES_AFTER_EVENT_END)

        rows = entries[
            (entries["service_datetime"] >= window_start)
            & (entries["service_datetime"] <= window_end)
        ].copy()
        if rows.empty:
            continue

        rows["event_id"] = event.event_id
        rows["event_date"] = event.date
        rows["sport"] = event.sport
        rows["opponent"] = event.opponent
        rows["event_day_bucket"] = event.event_day_bucket
        rows["event_day_name"] = event.event_day_name
        rows["event_end_source"] = event.event_end_source
        rows["minutes_since_event_end"] = (
            rows["service_datetime"] - event.event_end_datetime
        ).dt.total_seconds() / 60
        aligned_rows.append(rows)

    if not aligned_rows:
        raise ValueError("No event windows were found. Check event dates and baseline entries.")

    return pd.concat(aligned_rows, ignore_index=True)


def summarize_curve(aligned: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    return (
        aligned.groupby(group_cols, as_index=False)
        .agg(
            mean_actual_entries=("actual_entries", "mean"),
            mean_baseline_entries=("baseline_mean_entries", "mean"),
            median_actual_entries=("actual_entries", "median"),
            median_baseline_entries=("baseline_median_entries", "median"),
            mean_excess_entries=("excess_entries", "mean"),
            event_count=("event_id", "nunique"),
            observations=("actual_entries", "size"),
        )
        .sort_values(group_cols)
    )


def plot_curve_on_axis(ax, curve: pd.DataFrame, title: str) -> None:
    x = curve["minutes_since_event_end"]
    actual = curve["mean_actual_entries"]
    baseline = curve["mean_baseline_entries"]

    ax.plot(x, actual, color="#1f77b4", linewidth=2.2, label="Event-day actual")
    ax.plot(x, baseline, color="#ff7f0e", linewidth=2.2, label="Matched baseline")
    ax.fill_between(
        x,
        baseline,
        actual,
        where=actual >= baseline,
        color="#1f77b4",
        alpha=0.16,
        interpolate=True,
        label="Above-baseline surge",
    )
    ax.axvline(0, color="#333333", linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Minutes since estimated event end")
    ax.set_ylabel("Mean entries per 30-minute bin")
    ax.grid(alpha=0.25)


def save_overall_plot(curve: pd.DataFrame, event_end_source_counts: pd.Series) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 7))
    plot_curve_on_axis(ax, curve, "North Station Entries: Event Days vs Baseline")
    ax.legend()

    source_note = ", ".join(
        f"{source}: {count}" for source, count in event_end_source_counts.items()
    )
    fig.text(
        0.01,
        0.01,
        f"Composite across TD Garden events. Event end time source: {source_note}.",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT_PNG, dpi=170)
    plt.close(fig)


def save_bucket_plots(bucket_curves: pd.DataFrame, event_end_source_counts: pd.Series) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    axes = axes.ravel()

    for ax, bucket in zip(axes, ORDERED_BUCKETS):
        rows = bucket_curves[bucket_curves["event_day_bucket"] == bucket]
        if rows.empty:
            ax.set_title(f"{bucket}: no events")
            ax.axis("off")
            continue

        event_count = int(rows["event_count"].max())
        plot_curve_on_axis(ax, rows, f"{bucket} events (n={event_count})")

        individual_path = OUTPUT_DIR / (
            "baseline_vs_event_day_"
            + bucket.lower().replace("-", "_").replace(" ", "_")
            + ".png"
        )
        individual_fig, individual_ax = plt.subplots(figsize=(10, 6))
        plot_curve_on_axis(
            individual_ax,
            rows,
            f"North Station Entries: {bucket} Events vs Baseline",
        )
        individual_ax.legend()
        individual_fig.tight_layout()
        individual_fig.savefig(individual_path, dpi=170)
        plt.close(individual_fig)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)

    source_note = ", ".join(
        f"{source}: {count}" for source, count in event_end_source_counts.items()
    )
    fig.suptitle("North Station Entries: Event Days vs Baseline by Baseline Day Bucket")
    fig.text(
        0.01,
        0.01,
        f"Composite curves by event-date bucket. Event end time source: {source_note}.",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(OUT_BY_BUCKET_PNG, dpi=170)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    entries = load_entries()
    events = load_events()
    aligned = align_events(entries, events)

    overall_curve = summarize_curve(aligned, ["minutes_since_event_end"])
    bucket_curves = summarize_curve(aligned, ["event_day_bucket", "minutes_since_event_end"])

    overall_curve.to_csv(OUT_CSV, index=False)
    bucket_curves.to_csv(OUT_BY_BUCKET_CSV, index=False)
    save_overall_plot(overall_curve, events["event_end_source"].value_counts())
    save_bucket_plots(bucket_curves, events["event_end_source"].value_counts())

    print("Saved:")
    print(f"- {OUT_CSV}")
    print(f"- {OUT_PNG}")
    print(f"- {OUT_BY_BUCKET_CSV}")
    print(f"- {OUT_BY_BUCKET_PNG}")
    for bucket in ORDERED_BUCKETS:
        path = OUTPUT_DIR / (
            "baseline_vs_event_day_"
            + bucket.lower().replace("-", "_").replace(" ", "_")
            + ".png"
        )
        print(f"- {path}")

    print()
    print("Event counts by baseline bucket:")
    print(events["event_day_bucket"].value_counts().reindex(ORDERED_BUCKETS).fillna(0).astype(int).to_string())
    print()
    print("Event end time sources:")
    print(events["event_end_source"].value_counts().to_string())


if __name__ == "__main__":
    main()
