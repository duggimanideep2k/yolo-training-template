# YOLOv8 Training Template (Robotics-Friendly)

A clean, beginner-friendly template for training YOLOv8 object detectors on robotics datasets (chips packets, bottles, tools, etc.) or any YOLO-format dataset. Everything is config-driven so you can plug in your own data and run.

## Quickstart
1. Clone and set up a virtual environment (Python 3.10+). Example:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
2. Drop your dataset into `data/` following YOLO format (see below).
3. Update `configs/config_example.yaml` with your paths, classes, and hyperparameters.
4. Train:
   ```bash
   python scripts/train.py --config configs/config_example.yaml
   ```

## Dataset layout (YOLO format)
```
data/
  your_dataset_root/
    images/
      train/*.jpg|png
      val/*.jpg|png
      test/*.jpg|png  # optional
    labels/
      train/*.txt     # one file per image
      val/*.txt
      test/*.txt      # optional
```
Label files use YOLO format: `class x_center y_center width height` (normalized 0-1). Filenames must match their images.

## Configuration (`configs/config_example.yaml`)
Key fields:
- `project_name`, `experiment_name`: where runs are stored under `output_dir`.
- `data_dir`, `train_images_dir`, `train_labels_dir`, `val_images_dir`, `val_labels_dir`: dataset paths (relative paths are fine).
- `num_classes`, `class_names`: total classes and names.
- `img_size`, `batch_size`, `epochs`, `model_name`: core training parameters.
- `lr0`, `weight_decay`, `momentum`, `warmup_epochs`, `cos_lr`: common YOLO hyperparameters.
- `output_dir`: root for all runs.
- Optional: `test_images_dir`, `test_labels_dir`, or `data_yaml` if you already have a YOLO data YAML.

## Scripts
All scripts are config-driven. Examples assume your config is `configs/config_example.yaml`.

- Train:
  ```bash
  python scripts/train.py --config configs/config_example.yaml
  ```
  Saves runs to `runs/<project_name>/<experiment_name>/` with `best.pt` and `last.pt`.

- Evaluate (mAP/precision/recall):
  ```bash
  python scripts/eval.py --config configs/config_example.yaml --weights runs/<project>/<exp>/weights/best.pt
  ```
  Metrics are printed and stored in `eval_metrics.json` inside the run folder.

- Inference on image/folder/video:
  ```bash
  python scripts/infer.py --weights runs/<project>/<exp>/weights/best.pt --source path/to/image_or_dir_or_video --conf 0.25
  ```
  Annotated outputs land in `outputs/<source_name>/`.

- Export ONNX:
  ```bash
  python scripts/export_onnx.py --weights runs/<project>/<exp>/weights/best.pt --output outputs/model.onnx --img-size 640
  ```
  Use `--dynamic` to enable dynamic shapes.

## Notebook
`notebooks/explore_dataset.ipynb` provides a quick visual check of images and labels. Update the config path in the notebook and run a few cells to see bounding boxes overlaid on samples.

## Tips for robotics datasets
- Keep class names simple and consistent (`wrench`, `soda_can`, `marker`).
- Match training resolution (`img_size`) to your camera feeds; avoid downscaling too aggressively to preserve small objects.
- Balance lighting: include samples from different lighting conditions and robot viewpoints.
- Test split: record a short run from the robot you did not use for training to gauge generalization.
- Augment carefully: motion blur, slight rotations, and color jitter often help; extreme flips may hurt if your robot never sees those angles.

## Repo structure
```
configs/
  config_example.yaml
scripts/
  train.py | eval.py | infer.py | export_onnx.py
data/
  README.md
notebooks/
  explore_dataset.ipynb
outputs/  # inference results
runs/     # training runs
```

Happy training!
