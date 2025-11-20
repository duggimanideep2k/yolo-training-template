import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8 weights to ONNX.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (.pt).")
    parser.add_argument("--output", type=str, required=True, help="Desired ONNX output path.")
    parser.add_argument("--img-size", type=int, default=640, help="Input image size for export.")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic axes in ONNX graph.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights_path = Path(args.weights).resolve()
    output_path = Path(args.output).resolve()

    if not weights_path.exists():
        print(f"[ERROR] Weights not found: {weights_path}")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    try:
        exported = model.export(
            format="onnx",
            imgsz=args.img_size,
            dynamic=args.dynamic,
            simplify=True,
            opset=12,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Export failed: {exc}")
        sys.exit(1)

    exported_path = Path(exported)
    if exported_path != output_path:
        shutil.move(str(exported_path), output_path)

    print(f"[INFO] ONNX model saved to: {output_path}")
    print(f"[INFO] Input shape: (batch, 3, {args.img_size}, {args.img_size})")
    if args.dynamic:
        print("[INFO] Dynamic axes enabled for variable image sizes.")
    else:
        print("[INFO] Static input size set during export.")


if __name__ == "__main__":
    main()
