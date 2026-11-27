"""Measure inference latency (warm-up, then repeated timed runs) -> mean/median/std."""
import statistics
import time

import torch


def time_fn(fn, warmup: int = 20, runs: int = 200):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": statistics.mean(times), "median_ms": statistics.median(times),
            "std_ms": statistics.stdev(times)}


def main() -> None:
    raise NotImplementedError("TODO: time YOLOv8n and U-Net at identical resolution")


if __name__ == "__main__":
    main()
