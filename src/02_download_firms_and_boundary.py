"""Download India's ADM0 boundary GeoJSON (GeoBoundaries) and 2015-2024
NASA FIRMS country active-fire CSVs for India.
"""

import argparse
from pathlib import Path
import requests

GEOJSON_URL = (
    "https://www.geoboundaries.org/data/snapshots/"
    "1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc/"
    "gbOpen/IND/ADM0/geoBoundaries-IND-ADM0_simplified.geojson"
)
BOUNDARY_PATH = Path("data/india_boundary.geojson")
FIRMS_DIR = Path("data/firms")


def download_file(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Skipping existing {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    print(f"Downloaded {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensor", choices=["modis", "viirs-snpp"], default="modis")
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2024)
    args = parser.parse_args()

    download_file(GEOJSON_URL, BOUNDARY_PATH)

    for year in range(args.start_year, args.end_year + 1):
        url = f"https://firms.modaps.eosdis.nasa.gov/data/country/{args.sensor}/{year}/{args.sensor}_{year}_India.csv"
        dest = FIRMS_DIR / f"{args.sensor}_{year}_India.csv"
        download_file(url, dest)


if __name__ == "__main__":
    main()
