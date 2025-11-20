import argparse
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
    "batch_size",
    "epochs",
    "model_name",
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
    if len(config.get("class_names", [])) != config.get("num_classes"):
        print(
            "Warning: num_classes does not match length of class_names. "
            "Please double-check your config."
        )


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


def ensure_run_dir(output_dir: Path, project_name: str, experiment_name: str) -> Path:
    run_dir = output_dir / project_name / experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 model from config.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    try:
        config = load_config(config_path)
        validate_config(config)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}")
        sys.exit(1)

    config_dir = config_path.parent
    output_dir = resolve_path(config_dir, str(config["output_dir"]))
    run_dir = ensure_run_dir(output_dir, config["project_name"], config["experiment_name"])

    try:
        data_yaml_path = build_data_yaml(config, config_dir, run_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Failed to build data.yaml: {exc}")
        sys.exit(1)

    print(f"[INFO] Using config: {config_path}")
    print(f"[INFO] Run directory: {run_dir}")
    print(f"[INFO] Data YAML: {data_yaml_path}")

    model = YOLO(config["model_name"])

    train_args: Dict[str, Any] = {
        "data": str(data_yaml_path),
        "epochs": config["epochs"],
        "batch": config["batch_size"],
        "imgsz": config["img_size"],
        "project": str(output_dir / config["project_name"]),
        "name": config["experiment_name"],
        "exist_ok": True,
        "lr0": config.get("lr0"),
        "weight_decay": config.get("weight_decay"),
        "momentum": config.get("momentum"),
        "warmup_epochs": config.get("warmup_epochs"),
        "cos_lr": config.get("cos_lr", False),
    }

    # Remove None values to avoid overriding defaults with null
    train_args = {k: v for k, v in train_args.items() if v is not None}

    try:
        results = model.train(**train_args)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Training failed: {exc}")
        sys.exit(1)

    best_weights = run_dir / "weights" / "best.pt"
    last_weights = run_dir / "weights" / "last.pt"
    print(f"[INFO] Training complete. Best weights: {best_weights}")
    print(f"[INFO] Last weights: {last_weights}")

    # Save a copy of the config used for this run
    run_config_path = run_dir / "used_config.yaml"
    with run_config_path.open("w") as f:
        yaml.safe_dump(config, f)

    if hasattr(results, "metrics"):
        print(f"[INFO] Final metrics: {getattr(results, 'metrics')}")


if __name__ == "__main__":
    main()
