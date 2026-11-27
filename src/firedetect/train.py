"""Train YOLOv8n from a yaml config."""
import argparse

import yaml
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="configs/train_baseline.yaml")
    with open(p.parse_args().cfg) as f:
        cfg = yaml.safe_load(f)
    model = YOLO(cfg.pop("model"))
    model.train(**cfg)


if __name__ == "__main__":
    main()
