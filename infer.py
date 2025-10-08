import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
	parser = argparse.ArgumentParser(description="Run test-time inference on images using trained YOLO model.")
	parser.add_argument("--weights", type=str, default="runs/weld/yolo11/weights/best.pt", help="Path to trained weights")
	parser.add_argument("--source", type=str, default="test/images", help="Folder or file for inference")
	parser.add_argument("--imgsz", type=int, default=640, help="Image size")
	parser.add_argument("--project", type=str, default="runs/detect", help="Output project directory")
	parser.add_argument("--name", type=str, default="test", help="Run name inside project")
	parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
	return parser.parse_args()


def main():
	args = parse_args()
	weights_path = Path(args.weights)
	if not weights_path.exists():
		raise FileNotFoundError(f"Weights not found: {weights_path}")

	model = YOLO(str(weights_path))
	model.predict(
		source=args.source,
		imgsz=args.imgsz,
		project=args.project,
		name=args.name,
		save=True,
		conf=args.conf,
	)
	print(f"Detections saved to: {Path(args.project) / args.name}")


if __name__ == "__main__":
	main()
