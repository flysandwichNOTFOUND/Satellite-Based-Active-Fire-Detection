"""Box-level evaluation: greedy IoU>=0.5 matching -> TP/FP/FN -> precision/recall/F1.

The same function is used for YOLOv8n predictions and for U-Net masks converted
to boxes, so both models are scored identically.
"""


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(preds, gts, thr: float = 0.5):
    """preds: list of (box, score); gts: list of boxes. Returns (tp, fp, fn)."""
    used, tp = set(), 0
    for box, _ in sorted(preds, key=lambda p: -p[1]):
        best, best_j = 0.0, None
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(box, g)
            if v > best:
                best, best_j = v, j
        if best >= thr:
            used.add(best_j)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def prf1(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def main() -> None:
    raise NotImplementedError("TODO: run model on test split, aggregate, write results/metrics/*.csv")


if __name__ == "__main__":
    main()
