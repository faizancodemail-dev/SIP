"""Mask clipped ERA5-Land grid strictly to India's land boundary, aggregate
2015-2024 NASA FIRMS MODIS vegetation fires onto the 0.1-deg monthly grid,
and export a clean tabular Parquet dataset for ML training.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.path import Path as MplPath

CLIMATE_NC = Path("data/era5_india_bbox_2015_2024.nc")
BOUNDARY_JSON = Path("data/india_boundary.geojson")
FIRMS_DIR = Path("data/firms")
OUTPUT_PARQUET = Path("data/india_fire_weather_2015_2024.parquet")


def build_india_polygon_mask(lats: np.ndarray, lons: np.ndarray, geojson_path: Path) -> np.ndarray:
    """Return a 2D boolean mask (len(lats), len(lons)) for points inside India's boundary."""
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    lon_grid, lat_grid = np.meshgrid(lons, lats)
    points = np.column_stack([lon_grid.ravel(), lat_grid.ravel()])
    inside = np.zeros(len(points), dtype=bool)

    for feature in gj["features"]:
        geom = feature["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            outer = MplPath(np.asarray(poly[0]))
            in_poly = outer.contains_points(points)
            # Subtract any interior holes
            for hole_coords in poly[1:]:
                hole = MplPath(np.asarray(hole_coords))
                in_poly &= ~hole.contains_points(points)
            inside |= in_poly

    return inside.reshape(len(lats), len(lons))


def load_firms_monthly_grid(firms_dir: Path, min_confidence: int = 30) -> pd.DataFrame:
    """Load 2015-2024 MODIS India CSVs, keep nominal/high-confidence vegetation fires,
    and aggregate onto (year, month, latitude, longitude) 0.1-deg cells.
    """
    csv_files = sorted(firms_dir.glob("modis_*_India.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No MODIS India CSV files found in {firms_dir}")

    frames = []
    total_raw = 0
    for path in csv_files:
        df = pd.read_csv(
            path,
            usecols=["latitude", "longitude", "acq_date", "confidence", "type"],
        )
        total_raw += len(df)
        # type == 0: presumed vegetation fire; confidence >= 30: nominal + high
        df = df[(df["type"] == 0) & (df["confidence"] >= min_confidence)].copy()
        dt = pd.to_datetime(df["acq_date"])
        df["year"] = dt.dt.year.astype(np.int16)
        df["month"] = dt.dt.month.astype(np.int8)
        df["lat_grid"] = np.round(df["latitude"].values, 1)
        df["lon_grid"] = np.round(df["longitude"].values, 1)

        agg = (
            df.groupby(["year", "month", "lat_grid", "lon_grid"], as_index=False)
            .size()
            .rename(columns={"size": "fire_count", "lat_grid": "latitude", "lon_grid": "longitude"})
        )
        frames.append(agg)

    all_fires = pd.concat(frames, ignore_index=True)
    all_fires = all_fires.groupby(
        ["year", "month", "latitude", "longitude"], as_index=False
    )["fire_count"].sum()
    print(f"Loaded {total_raw:,} raw FIRMS detections -> {len(all_fires):,} unique fire cell-months")
    return all_fires


def main() -> None:
    ds = xr.open_dataset(CLIMATE_NC)
    lats = np.round(ds["latitude"].values, 1)
    lons = np.round(ds["longitude"].values, 1)

    india_poly_mask = build_india_polygon_mask(lats, lons, BOUNDARY_JSON)
    land_mask = ~np.isnan(ds["temperature_c"].isel(valid_time=0).values)
    valid_mask = india_poly_mask & land_mask

    print(
        f"Grid points: total={valid_mask.size:,}, "
        f"inside India polygon={int(india_poly_mask.sum()):,}, "
        f"India land valid={int(valid_mask.sum()):,}"
    )

    # Mask outside India before converting to DataFrame to keep memory small
    ds_india = ds.where(xr.DataArray(valid_mask, coords={"latitude": lats, "longitude": lons}, dims=("latitude", "longitude")))
    climate_df = ds_india.to_dataframe().reset_index()
    climate_df = climate_df.dropna(subset=["temperature_c", "relative_humidity", "wind_speed", "rainfall_mm"]).copy()

    climate_df["year"] = pd.to_datetime(climate_df["valid_time"]).dt.year.astype(np.int16)
    climate_df["month"] = pd.to_datetime(climate_df["valid_time"]).dt.month.astype(np.int8)
    climate_df["latitude"] = np.round(climate_df["latitude"].values, 1)
    climate_df["longitude"] = np.round(climate_df["longitude"].values, 1)
    climate_df = climate_df.drop(columns=["valid_time", "expver", "number"], errors="ignore")

    fires_df = load_firms_monthly_grid(FIRMS_DIR, min_confidence=30)

    merged = climate_df.merge(
        fires_df,
        on=["year", "month", "latitude", "longitude"],
        how="left",
    )
    merged["fire_count"] = merged["fire_count"].fillna(0).astype(np.int32)
    merged["fire"] = (merged["fire_count"] > 0).astype(np.int8)

    # Clean column order
    cols = [
        "year",
        "month",
        "latitude",
        "longitude",
        "temperature_c",
        "relative_humidity",
        "wind_speed",
        "rainfall_mm",
        "fire_count",
        "fire",
    ]
    merged = merged[cols]

    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(OUTPUT_PARQUET, index=False)

    pos = int(merged["fire"].sum())
    total = len(merged)
    print(f"Saved dataset to {OUTPUT_PARQUET} ({OUTPUT_PARQUET.stat().st_size / 1e6:.2f} MB)")
    print(f"Total rows: {total:,} | Fire cell-months: {pos:,} ({100.0 * pos / total:.2f}%)")
    print("Fire rate by year:")
    print(merged.groupby("year")["fire"].agg(["count", "sum", "mean"]).to_string())


if __name__ == "__main__":
    main()
