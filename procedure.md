# Wildfire Project Execution Plan

**Project objective:** Train and evaluate YOLOv8n for satellite-based active-fire detection, compare its accuracy and inference speed with a 2D U-Net baseline, and build a prototype that firefighters can evaluate.

**Critical methodological decision:** TS-SatFire’s active-fire task uses pixel-level labels, while standard YOLOv8n predicts bounding boxes. Your execution plan must explicitly address this difference; a bounding-box F1 score cannot be directly compared with a published segmentation F1 score.

The settings below are **proposed starting points**, to be validated experimentally.

## 1. TS-SatFire Dataset Preprocessing

- **Download and document the dataset.**
  - Obtain the dataset from the official TS-SatFire release and record the dataset version, download date, and source.
  - Keep downloaded GeoTIFFs unchanged in `data/raw/`.
  - Save processed inputs in `data/processed/` and training-ready images and labels in `data/yolo/`.
  - Inspect the official `dataset_gen_afba.py` script and data-processing modules to understand image organization, AF labels, and benchmark preprocessing.

- **Establish the geographic scope and split protocol.**
  - Define which states or geographic boundary count as “Western U.S.” before selecting events.
  - The official AF test set includes events across multiple continents; therefore, distinguish a full benchmark experiment from a Western U.S. subset analysis.
  - Preserve the official train/validation/test assignments when reproducing the benchmark.
  - For a custom Western U.S. experiment, split by **wildfire event**, not individual image or tile.
  - Keep every date and tile from the same event in the same split.
  - Check for geographically overlapping events that could leak nearly identical observations across splits.
  - Report a custom subset as a separate experiment, rather than claiming exact reproduction of the published benchmark.

- **Create a dataset manifest.**
  - Generate `manifest.csv` with:
    - `event_id`, `acquisition_time`, `image_path`, `mask_path`, and `split`.
    - Geographic bounds, coordinate reference system, image dimensions, and pixel resolution.
    - Band names and order, valid-pixel percentage, and active-fire pixel count.
  - Assert that no event ID appears in multiple splits.
  - Detect missing image–label pairs and duplicate files.

- **Inspect and align the rasters.**
  - Use `rasterio` to read GeoTIFF arrays, transforms, CRS, and nodata values.
  - Verify that each AF mask matches its image’s dimensions and geographic grid.
  - Where reprojection is necessary, use nearest-neighbor resampling for categorical masks.
  - Preserve a valid-data mask; missing observations must not silently become confirmed non-fire labels.
  - Use the benchmark’s validity rules for any reproduction experiment and document deviations.

- **Prepare spectral inputs.**
  - Audit available bands and their physical meaning before choosing channels.
  - Start with a fixed three-band input suitable for standard pretrained YOLOv8n; prioritize thermal/fire-sensitive information rather than assuming ordinary RGB.
  - Record the exact band names, order, scaling, and units in `preprocessing.yaml`.
  - Compute normalization parameters using training data only.
  - Apply the saved parameters unchanged to validation, test, and UI uploads.
  - Avoid independent per-image contrast stretching for model inputs because it changes the relationship between pixel values and physical measurements.
  - Keep full-precision arrays; if exporting to 8-bit images, document clipping limits and quantization.

- **Convert AF masks into bounding boxes.**
  - Identify connected fire regions using `scipy.ndimage.label`, initially with 8-neighbor connectivity.
  - Create one bounding box per connected component.
  - Retain small components initially; removing them could exclude the small fires the project should detect.
  - Document the limitation that adjacent active-fire pixels become one object under this definition.
  - Save single-class labels with class `0 = active_fire`.
  - Use YOLO’s normalized format: `class_id x_center y_center width height`, with coordinates between 0 and 1.

- **Implement tiling only if needed.**
  - Inspect source dimensions before choosing a tile size.
  - For large scenes, start with `640 × 640` source-pixel tiles and approximately 20% overlap.
  - Record tile offsets and transforms so predictions can be restored to the original scene.
  - Clip boxes consistently at tile boundaries and flag truncated objects.
  - Retain non-fire tiles; record any training-only negative sampling.
  - Keep the complete validation and test scene distributions.
  - Recognize that resizing an image does not improve the satellite’s underlying spatial resolution.

- **Perform preprocessing quality checks.**
  - Inspect at least 50 image–mask–box overlays across different events, dates, and fire sizes.
  - Check for swapped coordinates, misaligned labels, missing channels, and incorrect normalization.
  - Calculate image counts, event counts, fire-pixel prevalence, box-size distribution, and empty-image frequency for each split.
  - **Completion criterion:** reproducible preprocessing, a frozen split manifest, and correctly aligned labels.

## 2. Building Coding Components for Model Training

- **Create a reproducible Python environment.**
  - Use PyTorch and Ultralytics for YOLOv8n.
  - Use `rasterio`, NumPy, SciPy, and pandas for preprocessing.
  - Use Matplotlib and Seaborn for reporting.
  - Pin package versions and record Python, CUDA, GPU driver, and operating-system versions.
  - Verify GPU operation before launching full experiments.

- **Organize the project into separate modules.**
  - `configs/`: preprocessing, dataset, training, and evaluation settings.
  - `src/wildfire/data/`: manifests, raster loading, normalization, tiling, and label conversion.
  - `src/wildfire/models/`: YOLO and U-Net adapters.
  - `src/wildfire/train.py`: training entry point.
  - `src/wildfire/evaluate.py`: prediction matching and accuracy metrics.
  - `src/wildfire/benchmark.py`: latency and memory measurements.
  - `src/wildfire/infer.py`: shared inference pipeline.
  - `src/wildfire/visualize.py`: graphs and overlay generation.
  - `app/`: user interface.
  - `tests/`: checks for label conversion, coordinate transforms, and metric calculations.
  - `runs/`: experiment configurations, logs, checkpoints, and predictions.

- **Define shared model interfaces.**
  - Implement `load_model()`, `preprocess()`, `predict()`, and `postprocess()`.
  - Return standardized outputs containing boxes or masks, confidence scores, timing, and geographic metadata.
  - Keep model-specific logic inside adapters so the UI can use either model.

- **Create the initial YOLOv8n configuration.**
  - Initialize from `yolov8n.pt`.
  - Set one class: `active_fire`.
  - Start with `imgsz=640`, `epochs=100`, `batch=8`, and `patience=20`.
  - Reduce batch size if GPU memory is insufficient; record the actual setting.
  - Specify the optimizer and learning rate explicitly rather than allowing hidden automatic choices.
  - Use mixed precision where supported and verify that loss values remain finite.
  - Set the random seed and deterministic options; record any remaining nondeterminism. Ultralytics exposes both seed and deterministic training controls.

- **Use conservative initial augmentation.**
  - Start with spatial flips and modest translation.
  - Disable HSV augmentation for non-RGB spectral channels.
  - Initially disable mosaic and mixup to preserve interpretable spectral and spatial relationships.
  - Apply geometric transformations identically to images and labels.
  - Introduce stronger augmentation only through controlled experiments.

- **Run a training smoke test.**
  - Train briefly on a small subset to verify loading, loss computation, checkpoint saving, and inference.
  - Attempt to overfit a few labeled examples; failure can reveal broken labels or preprocessing.
  - Inspect predictions before committing to a full run.

- **Build the U-Net baseline.**
  - Start from the official implementation where feasible.
  - Create a controlled comparison using the same image channels, splits, and spatial coverage as YOLOv8n.
  - Keep any faithful published-configuration reproduction separate from this matched-input experiment.
  - Train final configurations using three fixed seeds, such as `0`, `1`, and `2`.
  - **Completion criterion:** both models train successfully and produce traceable predictions from saved checkpoints.

## 3. Model Evaluation and Graphs

- **Define two distinct evaluation tracks.**
  - **Object detection:** evaluate YOLOv8n boxes against boxes derived from AF masks.
  - **Pixel-level comparison:** rasterize predicted YOLO boxes onto the original image grid and compare the covered pixels with the AF mask.
  - Label the latter clearly as a **box-derived fire-coverage mask**; it will include non-fire pixels inside boxes.
  - Evaluate U-Net masks on the same valid pixels.
  - Optionally convert U-Net predictions into connected-component boxes for a secondary object-level comparison.
  - Do not present these conversions as equivalent to native segmentation.

- **Calculate object-level metrics.**
  - Match predictions to reference boxes one-to-one at a prespecified IoU threshold, initially `0.50`.
  - Count unmatched predictions as false positives and unmatched reference boxes as false negatives.
  - Report precision, recall, F1, AP@0.50, and mAP@0.50:0.95.
  - Select the confidence threshold on validation data and freeze it before test evaluation.
  - Document handling of images with no reference or predicted objects.

- **Calculate pixel-level metrics.**
  - Compute precision, recall, F1, and IoU from valid pixels.
  - Report pooled metrics across all valid test pixels.
  - Also report per-event metrics so large fires do not dominate the interpretation.
  - Document undefined-metric handling rather than silently assigning perfect scores to empty scenes.
  - Compare with published results only when splits, inputs, and metric aggregation are sufficiently aligned.

- **Measure speed under controlled conditions.**
  - Use the same hardware, image dimensions, precision, and batch size for both models.
  - Measure batch-size-one latency for interactive use.
  - Warm up each model for approximately 30 passes.
  - Time at least 200 passes over representative samples.
  - Synchronize CUDA around timing boundaries.
  - Report median and 95th-percentile latency, throughput, and peak GPU memory.
  - Measure separately:
    - Model forward-pass time.
    - Full inference time, including preprocessing, transfers, and postprocessing.
    - Whole-scene processing time when tiling is required.
  - Record laptop power mode and thermal conditions.

- **Generate the research figures.**
  - Training and validation loss versus epoch.
  - Validation F1 versus epoch.
  - Precision–recall curves.
  - F1 versus confidence threshold.
  - Per-event F1 comparison between YOLOv8n and U-Net.
  - Recall by reference-object size.
  - Accuracy versus latency scatterplot.
  - Representative correct detections, false positives, and missed fires.
  - Ground-truth masks, YOLO boxes, and U-Net masks displayed side by side.

- **Quantify uncertainty.**
  - Report mean and standard deviation across training seeds.
  - Use event-level bootstrap resampling for confidence intervals; avoid treating neighboring pixels as independent samples.
  - Keep seed variability and event-sampling uncertainty separately labeled.
  - **Completion criterion:** reusable evaluation scripts, exported metric tables, and publication-ready figures.
  - **Timing rule:** develop these tools on validation data now; reserve final test evaluation until tuning is complete.

## 4. Model Fine Tuning

- **Freeze the initial baseline.**
  - Save its checkpoint, preprocessing parameters, configuration, and validation results.
  - Give every subsequent experiment a unique ID.
  - Change one major factor at a time before testing combinations.

- **Set a bounded tuning budget.**
  - Start with approximately 12–20 short exploratory runs.
  - Promote the best two or three configurations to full training.
  - Repeat the chosen configuration across three seeds.

- **Tune the highest-impact variables.**
  - Learning rate: test values such as `0.0001`, `0.0003`, and `0.001` with the same optimizer.
  - Input resolution: compare `320`, `640`, and a larger setting only if memory permits.
  - Spectral input: compare a small number of physically motivated three-band combinations.
  - Augmentation: compare the conservative baseline with additional spatial transformations.
  - Negative-image sampling: assess false-positive reduction without modifying validation prevalence.
  - Pretraining: compare pretrained initialization with training from scratch if resources permit.

- **Treat multispectral expansion as a separate experiment.**
  - If using more than three channels, modify the input layer and data-loading path.
  - Document how pretrained input weights are adapted.
  - Compare against the three-channel version with otherwise matched settings.
  - Avoid changing channel count, optimizer, and augmentation simultaneously.

- **Tune inference settings on validation data.**
  - Sweep confidence thresholds.
  - Tune non-maximum suppression IoU.
  - Inspect whether nearby genuine fire regions are incorrectly merged or suppressed.
  - Examine maximum-detection limits for scenes containing many disconnected regions.

- **Perform structured error analysis.**
  - Categorize failures by fire size, background type, missing data, scene boundaries, and available quality flags.
  - Identify whether errors arise from labels, spectral preprocessing, object definitions, or model behavior.
  - Use training-set hard negatives where useful; never move test examples into training.

- **Freeze and evaluate the final model.**
  - Select the final configuration using a predefined validation criterion.
  - If recall is prioritized, specify an acceptable precision constraint before selection.
  - Run the locked test evaluation once the model and thresholds are frozen.
  - **Completion criterion:** documented accuracy–speed tradeoff, final checkpoints, and a complete experiment log.

## 5. Develop Package and UI

- **Package the inference pipeline.**
  - Create an installable Python package using `pyproject.toml`.
  - Include inference dependencies separately from training dependencies.
  - Bundle or reference the checkpoint, channel specification, normalization parameters, and model version.
  - Provide command-line commands for prediction, evaluation, and benchmarking.

- **Build a local prototype interface.**
  - Use Streamlit for the first version to keep implementation manageable.
  - Support compatible GeoTIFF uploads and a built-in demonstration scene.
  - Validate CRS, band count, band order, dimensions, and nodata handling.
  - Reject incompatible inputs with specific error messages.

- **Implement the core workflow.**
  - Select a scene and model.
  - Display acquisition time, scene bounds, and input validity.
  - Run preprocessing and inference.
  - Display detections over a consistent spectral composite.
  - Allow users to toggle predictions, reference labels when available, and confidence labels.
  - Provide a confidence-threshold slider with the validated default clearly marked.
  - Display processing time and model version.

- **Preserve geographic accuracy.**
  - Convert tile-relative coordinates back to scene coordinates.
  - Transform detection bounds into geographic coordinates for map display.
  - Apply scene-level duplicate suppression across overlapping tiles.
  - Export GeoJSON detections, CSV summaries, and annotated images.

- **Make limitations visible where they affect interpretation.**
  - Distinguish image acquisition time from processing time.
  - Label confidence as a model score rather than a calibrated probability.
  - Describe boxes as detected active-fire regions, not precise fire perimeters.
  - Identify the application as a research prototype.
  - Avoid claiming real-time monitoring based solely on fast model inference.

- **Verify the packaged application.**
  - Test no-fire scenes, multiple detections, missing bands, nodata-heavy inputs, and malformed files.
  - Confirm that CLI and UI inference give the same results for identical inputs.
  - Test installation in a clean environment.
  - **Completion criterion:** a reproducible local application with sample inputs and exportable results.

## 6. Send Survey to Fire Stations

- **Define the feedback objective.**
  - Evaluate usability, interpretability, and potential workflow relevance.
  - Keep stakeholder feedback separate from technical accuracy evaluation.
  - Prepare the survey early, then distribute it after the prototype is usable.

- **Recruit relevant respondents.**
  - Identify approximately 10–15 departments or stations with wildfire-related responsibilities.
  - Use public administrative or community-contact channels.
  - Request participation from personnel involved in wildfire response, GIS, planning, or incident information.
  - Track invitations and responses without treating this convenience sample as representative of all firefighters.

- **Prepare a standardized demonstration.**
  - Provide a short screen recording or guided prototype session.
  - Show a successful detection, a missed fire, and a false positive.
  - State the image resolution, acquisition date, and meaning of confidence scores.
  - Give each respondent the same basic tasks and explanations.

- **Create a 5–8 minute questionnaire.**
  - Collect optional role and wildfire-experience categories.
  - Use five-point rating questions for:
    - Ease of interpreting the map.
    - Clarity of confidence scores.
    - Usefulness of timestamps and geographic coordinates.
    - Ease of distinguishing model output from reference information.
    - Usefulness of export options.
  - Ask respondents to rank missing features.
  - Ask how false positives and missed fires would affect their interpretation.
  - Include open-ended questions about confusing results and necessary improvements.
  - Avoid requesting sensitive incident information or unnecessary personal details.
  - Check school research requirements before recruitment.

- **Include practical usability tasks when feasible.**
  - Locate the highest-confidence detection.
  - Identify when the image was acquired.
  - Adjust the display threshold.
  - Export a detection result.
  - Record task completion, time, and recurring errors with participant consent.

- **Analyze responses.**
  - Report response counts and rating distributions.
  - Use medians and ranges for ordinal ratings.
  - Code open-ended feedback into themes such as clarity, timeliness, accuracy concerns, and workflow integration.
  - Separate direct observations from your interpretation.
  - **Completion criterion:** an anonymized feedback summary and a prioritized list of changes.

## 7. Revise Package and Model

- **Translate feedback into actionable issues.**
  - Record the observed problem, evidence, proposed change, priority, and acceptance criterion.
  - Separate interface changes from model changes.
  - Prioritize issues that cause users to misinterpret location, timing, or confidence.

- **Revise the interface.**
  - Improve timestamps, legends, color contrast, labels, and error messages.
  - Simplify controls that respondents misunderstood.
  - Add requested exports or map interactions when feasible.
  - Repeat the same usability tasks to check whether revisions solve the observed problems.

- **Revise the model only when supported by evidence.**
  - If small fires are frequently missed, examine effective object size after resizing and relevant training examples.
  - If false positives cluster in particular backgrounds, evaluate additional training-only negative examples.
  - If latency is excessive, profile preprocessing, inference, and postprocessing before optimizing.
  - If testing ONNX or another export format, measure prediction agreement, accuracy, and speed after conversion.

- **Maintain evaluation integrity.**
  - Tune revisions using training and validation data.
  - If the original test results influenced model revisions, treat later results on that test set as exploratory.
  - Reserve a new event-level holdout for a fresh confirmatory claim where feasible.
  - Do not change the selection metric after observing which metric favors the revised model.

- **Run regression checks.**
  - Confirm geographic coordinates remain correct.
  - Verify unchanged preprocessing for existing supported inputs.
  - Check accuracy, latency, memory, exports, and clean installation.
  - Record any improvement that introduces a tradeoff.

- **Prepare the final release and research deliverables.**
  - Version the package, checkpoint, preprocessing configuration, and dataset manifest together.
  - Include installation instructions, example inputs, and reproducible commands.
  - Provide a model card describing scope, evaluation protocol, performance, and known failure cases.
  - Export final graphs, metric tables, and the stakeholder-feedback summary.
  - **Completion criterion:** a documented prototype and defensible conclusions about when YOLOv8n provides a useful accuracy–speed tradeoff for the selected satellite active-fire task.

## References

- [TS-SatFire paper](https://www.nature.com/articles/s41597-025-06271-3)
- [Official TS-SatFire repository](https://github.com/zhaoyutim/TS-SatFire)
- [TS-SatFire dataset](https://www.kaggle.com/datasets/z789456sx/ts-satfire)
- [Ultralytics detection dataset format](https://docs.ultralytics.com/datasets/detect/)
- [Ultralytics configuration reference](https://docs.ultralytics.com/usage/cfg/)