## Automated Welding Defect Detection (YOLO)

This project trains a YOLO model on your dataset (in `data.yaml`) to detect welding defects and reports:
- Training/validation curves (losses, precision, recall, mAP)
- Raw and normalized confusion matrices
- Metrics table (precision, recall, F1, mAP@0.5, mAP@0.5:0.95)
- Sample detections on test images

### Quickstart (Windows PowerShell)
1. Create venv (optional) and install requirements:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
2. Train and validate (produces plots + tables):
```powershell
python train_eval.py --data data.yaml --model yolo11n.pt --epochs 50 --batch 16 --imgsz 640 --project runs/weld --name yolo11
```
Key outputs:
- `runs/weld/yolo11/results.png` (training curves: losses, metrics)
- `runs/weld/yolo11-val/confusion_matrix.png`
- `runs/weld/yolo11-val/confusion_matrix_normalized.png`
- `runs/weld/yolo11-val/PR_curve.png`, `F1_curve.png`, `P_curve.png`, `R_curve.png`
- `runs/weld/yolo11/reports/summary_metrics.csv` (precision, recall, F1, mAP)
- `runs/weld/yolo11/reports/per_class_map.csv` (if available)

3. Inference on test images (saves annotated images):
```powershell
python infer.py --weights runs/weld/yolo11/weights/best.pt --source test/images --project runs/detect --name test
```
Outputs saved to `runs/detect/test`.

### Notes
- You can switch to other model sizes (e.g., `yolo11s.pt`, `yolo11m.pt`) depending on your GPU.
- Ensure `data.yaml` paths are correct for `train/`, `val`/`valid`, and `test` splits.
