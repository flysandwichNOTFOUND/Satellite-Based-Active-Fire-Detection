# Satellite-Based Active Fire Detection

Evaluates YOLOv8n for active-fire detection on Western-US wildfire events from the
TS-SatFire dataset (Zhao et al., 2025), comparing F1-score and inference speed with
the 2D U-Net baseline.

This project is still awaiting approval.

See [procedure.md](procedure.md) for the designed procedure.

## Setup
```
conda env create -f environment.yml
conda activate aar2026
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest tests
```

## Pipeline
1. Put the TS-SatFire download in `data/raw/ts-satfire/`
2. `python -m firedetect.data.explore`: inspect bands, shapes, labels
3. `python -m firedetect.data.select_events`: Western-US events + official splits
4. `python -m firedetect.data.to_images`: GeoTIFF → 3-channel images
5. `python -m firedetect.data.mask_to_bbox`: AF masks → YOLO boxes
6. `python -m firedetect.train --cfg configs/train_baseline.yaml`
7. `python -m firedetect.evaluate` / `python -m firedetect.benchmark_speed`
8. `python app/app.py`: demo UI

## Layout
- `configs/`: dataset + training configs
- `src/firedetect/`: reusable package
- `results/`: metrics CSVs and figures
- `app/`: prototype UI
- `survey/`: questionnaire and analysis (raw responses are never committed)
