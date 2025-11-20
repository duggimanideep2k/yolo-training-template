import argparse
import sys
from pathlib import Path
from typing import List

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on images/videos.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (.pt).")
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Image path, directory of images, or video file.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    return parser.parse_args()


def is_video(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}


def print_speed(results: List) -> None:
    if not results:
        return
    speed = getattr(results[0], "speed", None)
    if not speed:
        return
    total_ms = sum(speed.values())
    if total_ms > 0:
        fps = 1000.0 / total_ms
        print(f"[INFO] Approximate FPS (per frame): {fps:.2f}")


def main() -> None:
    args = parse_args()
    weights_path = Path(args.weights).resolve()
    source_path = Path(args.source).resolve()

    if not weights_path.exists():
        print(f"[ERROR] Weights file not found: {weights_path}")
        sys.exit(1)
    if not source_path.exists():
        print(f"[ERROR] Source not found: {source_path}")
        sys.exit(1)

    output_root = Path("outputs").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    name_suffix = source_path.stem
    model = YOLO(str(weights_path))
    try:
        results = model.predict(
            source=str(source_path),
            conf=args.conf,
            save=True,
            project=str(output_root),
            name=name_suffix,
            exist_ok=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Inference failed: {exc}")
        sys.exit(1)

    save_dir = output_root / name_suffix
    print(f"[INFO] Results saved to: {save_dir}")

    if is_video(source_path):
        print_speed(results)


if __name__ == "__main__":
    main()
