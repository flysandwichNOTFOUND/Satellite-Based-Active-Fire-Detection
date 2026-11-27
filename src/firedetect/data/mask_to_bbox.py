"""Convert pixel-level active-fire masks to YOLO bounding boxes via connected components."""
import numpy as np
from skimage.measure import label, regionprops


def mask_to_boxes(mask: np.ndarray, connectivity: int = 2, min_pixels: int = 1):
    """Return boxes as (x_min, y_min, x_max, y_max) in pixels (max exclusive)."""
    labeled = label(mask > 0, connectivity=connectivity)
    boxes = []
    for region in regionprops(labeled):
        if region.area < min_pixels:
            continue
        r0, c0, r1, c1 = region.bbox
        boxes.append((c0, r0, c1, r1))
    return boxes


def to_yolo_lines(boxes, width: int, height: int, cls: int = 0):
    lines = []
    for x0, y0, x1, y1 in boxes:
        xc, yc = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
        w, h = (x1 - x0) / width, (y1 - y0) / height
        lines.append(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return lines


def main() -> None:
    raise NotImplementedError("TODO: read AF masks, write data/yolo/labels/*.txt")


if __name__ == "__main__":
    main()
