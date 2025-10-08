## Automated Welding Defect Detection using YOLO

### 1. Objective
Build an end-to-end detector that identifies welding defects alongside contextual classes using YOLO, and report training/validation curves, confusion matrices (raw and normalized), and standard metrics (precision, recall, F1, mAP).

### 2. Dataset
- Format: YOLO (images + label txts)
- Splits: `train/`, `valid/`, `test/` already provided
- Config: `data.yaml` defines class names and paths
- Classes observed in results: `Defect`, `Welding Line`, `Workpiece`

### 3. Method
- Model: YOLOv11n (`ultralytics` 8.3.33)
- Input size: 640
- Optimizer/augmentation: Defaults from Ultralytics
- Training: 50 epochs, batch size 16, single CPU runtime in logs

### 4. Training & Validation Artifacts
- Training curves (loss/metrics): `runs/weld/yolo11/results.png`
- Validation plots (Ultralytics): `runs/weld/yolo11-val/`
  - Confusion matrix (raw): `confusion_matrix.png`
  - Confusion matrix (normalized): `confusion_matrix_normalized.png`
  - Curves: `PR_curve.png`, `F1_curve.png`, `P_curve.png`, `R_curve.png`
- Summary metrics CSV: `runs/weld/yolo11/reports/summary_metrics.csv`
- Per-class mAP CSV: `runs/weld/yolo11/reports/per_class_map.csv` (if available)

### 5. Results (Validation)
From the final validation run (50 epochs):
- Overall: P=0.790, R=0.791, mAP@0.5=0.796, mAP@0.5:0.95=0.599
- Per class:
  - Defect — P=0.473, R=0.412, mAP@0.5=0.418, mAP@0.5:0.95=0.189
  - Welding Line — P=0.938, R=0.973, mAP@0.5=0.977, mAP@0.5:0.681
  - Workpiece — P=0.959, R=0.989, mAP@0.5=0.994, mAP@0.5:0.928
- Approx. overall F1 (from mean P/R): 2PR/(P+R) ≈ 0.790

The confusion matrices (`runs/weld/yolo11-val/*.png`) visualize error distribution; normalized matrix highlights relative misclassifications. Curves provide trends of precision/recall and F1 across confidence thresholds.

### 6. Test-Time Detections
- Command:
  - `python infer.py --weights runs/weld/yolo11/weights/best.pt --source test/images --project runs/detect --name test`
- Outputs: Annotated images saved to `runs/detect/test`

### 7. Discussion & Error Analysis
- Strong performance on `Welding Line` and `Workpiece` suggests these have clearer visual signatures and/or more balanced annotations.
- Lower `Defect` performance implies class imbalance, small-object difficulty, or labeling variance. The normalized confusion matrix can reveal whether defects are missed (FN) or confused with background.

### 8. Recommendations
- Address class imbalance: oversample defect images or augment defect crops.
- Use a larger backbone (`yolo11s.pt`/`yolo11m.pt`) if compute allows.
- Increase input size (e.g., 768/896) for small defects.
- Apply targeted augmentations (mosaic/mixup, random erasing, sharpening) sparingly to avoid over-regularization.
- Train longer (100–200 epochs) with early stopping.
- Post-processing: tune confidence/NMS thresholds for desired P/R trade-off.

### 9. Reproducibility
- Environment: Python 3.13, CPU; `requirements.txt` lists exact packages.
- Commands:
  - Train: `python train_eval.py --data data.yaml --model yolo11n.pt --epochs 50 --batch 16 --imgsz 640 --project runs/weld --name yolo11`
  - Revalidate/export only: `python train_eval.py --data data.yaml --model runs/weld/yolo11/weights/best.pt --skip-train --imgsz 640 --project runs/weld --name yolo11`
  - Infer: `python infer.py --weights runs/weld/yolo11/weights/best.pt --source test/images --project runs/detect --name test`
