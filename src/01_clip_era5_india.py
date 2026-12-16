"""Clip global ERA5-Land monthly means (2015-2024) to the Indian bounding box
and derive weather features (temperature, relative humidity, wind speed, rainfall).
"""

from pathlib import Path
import numpy as np
import xarray as xr

INPUT_NC = Path("dateset/reanalysis-era5-land-monthly-means.nc")
OUTPUT_NC = Path("data/era5_india_bbox_2015_2024.nc")

# Bounding box covering mainland India + Andaman & Nicobar / Lakshadweep
LAT_MAX = 37.5
LAT_MIN = 6.5
LON_MIN = 68.0
LON_MAX = 97.5


def compute_relative_humidity(temp_c: xr.DataArray, dewpoint_c: xr.DataArray) -> xr.DataArray:
    """Compute relative humidity (%) using the Magnus-Tetens approximation."""
    a = 17.625
    b = 243.04
    rh = 100.0 * np.exp((a * dewpoint_c) / (b + dewpoint_c) - (a * temp_c) / (b + temp_c))
    return rh.clip(min=0.0, max=100.0)


def main() -> None:
    OUTPUT_NC.parent.mkdir(parents=True, exist_ok=True)

    ds = xr.open_dataset(INPUT_NC)
    # ERA5 latitude is descending (90 to -90), longitude is 0 to 359.9
    sub = ds.sel(
        latitude=slice(LAT_MAX, LAT_MIN),
        longitude=slice(LON_MIN, LON_MAX),
    )

    temp_c = sub["t2m"] - 273.15
    dewpoint_c = sub["d2m"] - 273.15
    rh_pct = compute_relative_humidity(temp_c, dewpoint_c)
    wind_speed = np.hypot(sub["u10"], sub["v10"])

    # tp is mean daily total precipitation (m/day) in ERA5-Land monthly means
    days_in_month = sub["valid_time"].dt.days_in_month
    rainfall_mm = (sub["tp"] * 1000.0 * days_in_month).clip(min=0.0)

    out = xr.Dataset(
        {
            "temperature_c": temp_c.astype(np.float32),
            "relative_humidity": rh_pct.astype(np.float32),
            "wind_speed": wind_speed.astype(np.float32),
            "rainfall_mm": rainfall_mm.astype(np.float32),
        }
    )

    out["temperature_c"].attrs = {"units": "degC", "long_name": "2m air temperature"}
    out["relative_humidity"].attrs = {"units": "%", "long_name": "2m relative humidity"}
    out["wind_speed"].attrs = {"units": "m s-1", "long_name": "10m wind speed"}
    out["rainfall_mm"].attrs = {"units": "mm", "long_name": "Monthly total precipitation"}

    # Round coordinates to 1 decimal place to avoid float precision drift (e.g. 68.0000000001)
    out = out.assign_coords(
        latitude=np.round(out["latitude"].values, 1),
        longitude=np.round(out["longitude"].values, 1),
    )

    encoding = {var: {"zlib": True, "complevel": 4} for var in out.data_vars}
    out.to_netcdf(OUTPUT_NC, encoding=encoding)
    print(f"Saved clipped India climate dataset to {OUTPUT_NC} ({OUTPUT_NC.stat().st_size / 1e6:.2f} MB)")
    print("Grid dimensions:", dict(out.sizes))


if __name__ == "__main__":
    main()
