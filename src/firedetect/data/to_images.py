"""Convert multi-band VIIRS GeoTIFFs into 3-channel images for YOLOv8n.

Record the band choice and normalization in procedure.md.
"""
import numpy as np

BANDS = (1, 2, 3)  # TODO: choose after explore.py (e.g. a false-colour composite)


def normalize(band: np.ndarray, lo_pct: float = 2, hi_pct: float = 98) -> np.ndarray:
    lo, hi = np.nanpercentile(band, [lo_pct, hi_pct])
    out = np.clip((band - lo) / (hi - lo + 1e-6), 0, 1)
    return (np.nan_to_num(out) * 255).astype(np.uint8)


def main() -> None:
    raise NotImplementedError("TODO: iterate selected events, write PNGs to data/yolo/images")


if __name__ == "__main__":
    main()
