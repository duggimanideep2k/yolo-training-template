import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any

import yaml
from ultralytics import YOLO


REQUIRED_KEYS = [
    "project_name",
    "experiment_name",
    "data_dir",
    "train_images_dir",
    "train_labels_dir",
    "val_images_dir",
    "val_labels_dir",
    "num_classes",
    "class_names",
    "img_size",
    "output_dir",
]


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r") as f:
        config = yaml.safe_load(f) or {}
    return config


def validate_config(config: Dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise KeyError(f"Config file is missing required keys: {', '.join(missing)}")


def resolve_path(config_dir: Path, path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = (config_dir / path).resolve()
    return path


def build_data_yaml(config: Dict[str, Any], config_dir: Path, run_dir: Path) -> Path:
    if "data_yaml" in config and config["data_yaml"]:
        custom_yaml = resolve_path(config_dir, config["data_yaml"])
        if not custom_yaml.exists():
            raise FileNotFoundError(f"data_yaml not found: {custom_yaml}")
        return custom_yaml

    names = {idx: name for idx, name in enumerate(config["class_names"])}
    data_yaml = {
        "path": str(resolve_path(config_dir, config["data_dir"])),
        "train": str(resolve_path(config_dir, config["train_images_dir"])),
        "val": str(resolve_path(config_dir, config["val_images_dir"])),
        "names": names,
        "nc": config["num_classes"],
    }

    test_images = config.get("test_images_dir")
    if test_images:
        data_yaml["test"] = str(resolve_path(config_dir, test_images))

    data_yaml_path = run_dir / "data.yaml"
    with data_yaml_path.open("w") as f:
        yaml.safe_dump(data_yaml, f)
    return data_yaml_path


def metrics_to_dict(results: Any) -> Dict[str, float]:
    if hasattr(results, "results_dict"):
        return {k: float(v) for k, v in results.results_dict.items()}
    if hasattr(results, "metrics") and isinstance(results.metrics, dict):
        return {k: float(v) for k, v in results.metrics.items()}
    return {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights (.pt).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    weights_path = Path(args.weights).resolve()
    if not weights_path.exists():
        print(f"[ERROR] Weights file not found: {weights_path}")
        sys.exit(1)

    try:
        config = load_config(config_path)
        validate_config(config)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}")
        sys.exit(1)

    config_dir = config_path.parent
    output_dir = resolve_path(config_dir, str(config["output_dir"]))
    run_dir = output_dir / config["project_name"] / config["experiment_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        data_yaml_path = build_data_yaml(config, config_dir, run_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Failed to build data.yaml: {exc}")
        sys.exit(1)

    print(f"[INFO] Evaluating weights: {weights_path}")
    print(f"[INFO] Using data YAML: {data_yaml_path}")
    print(f"[INFO] Results will be saved under: {run_dir}")

    model = YOLO(str(weights_path))
    try:
        results = model.val(
            data=str(data_yaml_path),
            imgsz=config["img_size"],
            project=str(run_dir),
            name="eval",
            exist_ok=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Evaluation failed: {exc}")
        sys.exit(1)

    metrics = metrics_to_dict(results)
    if metrics:
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
    else:
        print("[WARN] Could not parse metrics from results object.")

    metrics_path = run_dir / "eval_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[INFO] Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
