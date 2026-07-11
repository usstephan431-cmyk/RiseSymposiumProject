import pandas as pd

df = pd.read_csv("north_station_gated_entries.csv")

# Sum Green + Orange for each date/time bin
clean = (
    df.groupby(["service_date", "time_period"], as_index=False)["gated_entries"]
    .sum()
    .rename(columns={"gated_entries": "total_north_station_entries"})
)

# Optional: keep main game-season window only
clean["service_date"] = pd.to_datetime(clean["service_date"])
clean = clean[clean["service_date"].dt.month.isin([10, 11, 12, 1, 2, 3, 4])]

clean.to_csv("north_station_total_entries.csv", index=False)

print(clean.head())
print(f"Saved {len(clean)} rows")