"""Inspect TS-SatFire files: band count, shapes, dtypes, label values (Jan 6-9)."""
from pathlib import Path

import rasterio

from firedetect import DATA


def describe(path: Path) -> None:
    with rasterio.open(path) as src:
        print(f"{path.name}: bands={src.count} size={src.width}x{src.height} "
              f"dtype={src.dtypes[0]} crs={src.crs}")
        for i, desc in enumerate(src.descriptions, 1):
            print(f"  band {i}: {desc}")


def main(limit: int = 5) -> None:
    files = sorted((DATA / "raw" / "ts-satfire").rglob("*.tif"))
    print(f"Found {len(files)} GeoTIFFs")
    for f in files[:limit]:
        describe(f)


if __name__ == "__main__":
    main()
