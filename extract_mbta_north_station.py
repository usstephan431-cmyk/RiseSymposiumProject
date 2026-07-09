import csv
import json
import urllib.parse
import urllib.request
from datetime import datetime

ITEM_ID = "001c177f07594e7c99f193dde32284c9"

OUT_CSV = "north_station_gated_entries.csv"

WHERE = (
    "stop_id = 'place-north' "
    "AND (route_or_line = 'Green Line' OR route_or_line = 'Orange Line')"
)

FIELDS = [
    "service_date",
    "time_period",
    "stop_id",
    "station_name",
    "route_or_line",
    "gated_entries",
]


def get_json(url, params):
    query = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{url}?{query}") as response:
        return json.loads(response.read().decode("utf-8"))


def get_layer_url():
    item_url = f"https://www.arcgis.com/sharing/rest/content/items/{ITEM_ID}"
    item = get_json(item_url, {"f": "json"})

    service_url = item["url"].rstrip("/")

    if service_url.endswith("/FeatureServer"):
        return service_url + "/0"

    return service_url


def clean_service_date(value):
    # ArcGIS often stores dates as milliseconds since 1970.
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000).strftime("%Y-%m-%d")

    return value


def main():
    layer_url = get_layer_url()
    query_url = layer_url + "/query"

    rows = []
    offset = 0
    batch_size = 2000

    while True:
        data = get_json(
            query_url,
            {
                "f": "json",
                "where": WHERE,
                "outFields": ",".join(FIELDS),
                "returnGeometry": "false",
                "resultOffset": offset,
                "resultRecordCount": batch_size,
                "orderByFields": "service_date,time_period,route_or_line",
            },
        )

        features = data.get("features", [])
        if not features:
            break

        for feature in features:
            attrs = feature["attributes"]
            attrs["service_date"] = clean_service_date(attrs["service_date"])
            rows.append(attrs)

        print(f"Downloaded {len(rows)} rows...")
        offset += batch_size

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()