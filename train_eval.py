import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO


def parse_args():
	parser = argparse.ArgumentParser(description="Train/validate YOLO on welding defect dataset and generate plots/tables.")
	parser.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml")
	parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base model checkpoint (e.g., yolo11n.pt)")
	parser.add_argument("--imgsz", type=int, default=640, help="Image size")
	parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
	parser.add_argument("--batch", type=int, default=16, help="Batch size")
	parser.add_argument("--project", type=str, default="runs/weld", help="Ultralytics project directory")
	parser.add_argument("--name", type=str, default="yolo11", help="Run name inside project")
	parser.add_argument("--skip-train", action="store_true", help="Skip training and only run validation/export")
	return parser.parse_args()


def ensure_dir(path: Path) -> None:
	path.mkdir(parents=True, exist_ok=True)


def compute_summary_table(metrics, class_names):
	mp = getattr(metrics.box, "mp", float("nan"))
	mr = getattr(metrics.box, "mr", float("nan"))
	map50 = getattr(metrics.box, "map50", float("nan"))
	map = getattr(metrics.box, "map", float("nan"))
	f1 = (2 * mp * mr / (mp + mr)) if (mp + mr) > 0 else float("nan")

	summary = pd.DataFrame([
		{"precision": mp, "recall": mr, "f1_score": f1, "map50": map50, "map50_95": map}
	])

	per_class_map = getattr(metrics.box, "maps", None)
	per_class_df = None
	if per_class_map is not None and len(per_class_map) == len(class_names):
		per_class_df = pd.DataFrame({"class": class_names, "map50_95": per_class_map})

	return summary, per_class_df


def main():
	args = parse_args()
	project_dir = Path(args.project)
	run_dir = project_dir / args.name
	ensure_dir(project_dir)

	best_weights = run_dir / "weights" / "best.pt"

	# Train (unless skipped)
	if not args.skip_train:
		model = YOLO(args.model)
		model.train(
			data=args.data,
			epochs=args.epochs,
			imgsz=args.imgsz,
			batch=args.batch,
			project=args.project,
			name=args.name,
			plots=True,
		)

	# Load best weights if present; otherwise load base
	weights_to_use = str(best_weights) if best_weights.exists() else args.model
	model = YOLO(weights_to_use)

	val_results = model.val(data=args.data, imgsz=args.imgsz, project=args.project, name=f"{args.name}-val", plots=True)

	class_names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
	metrics = val_results  # DetMetrics object
	summary_df, per_class_df = compute_summary_table(metrics, class_names)

	out_dir = run_dir / "reports"
	ensure_dir(out_dir)
	summary_csv = out_dir / "summary_metrics.csv"
	summary_df.to_csv(summary_csv, index=False)
	if per_class_df is not None:
		per_class_df.to_csv(out_dir / "per_class_map.csv", index=False)

	train_dir = run_dir
	val_dir = project_dir / f"{args.name}-val"

	print("\nKey artifacts (paths):")
	print(f"- Summary CSV: {summary_csv}")
	print(f"- Training curves: {train_dir / 'results.png'}")
	print(f"- Confusion matrix: {val_dir / 'confusion_matrix.png'}")
	print(f"- Normalized confusion: {val_dir / 'confusion_matrix_normalized.png'}")
	print(f"- PR curve: {val_dir / 'PR_curve.png'}")
	print(f"- F1 curve: {val_dir / 'F1_curve.png'}")
	print(f"- Precision curve: {val_dir / 'P_curve.png'}")
	print(f"- Recall curve: {val_dir / 'R_curve.png'}")

	print("\nPer-class mAP CSV is saved if class metrics are available.")


if __name__ == "__main__":
	main()
