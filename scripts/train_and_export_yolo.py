"""Train YOLO on the generated dataset and export the best model to ONNX."""

from __future__ import annotations  # Allow modern type annotations.

import argparse  # Read training settings from the command line.
import shutil  # Copy the exported ONNX model to the final destination.
from pathlib import Path  # Work with model and dataset paths.

import torch  # Check whether CUDA GPU support is available.
from ultralytics import YOLO  # Load, train, and export Ultralytics YOLO.


def main() -> None:
    """Train a YOLO model, select best.pt, export ONNX, and copy the result."""

    parser = argparse.ArgumentParser(
        description="Train a synthetic dent detector and export it to ONNX."
    )
    parser.add_argument(
        "--data",
        default="synthetic_dataset/dataset.yaml",
    )  # YOLO dataset configuration.
    parser.add_argument(
        "--base-model",
        default="yolo11n.pt",
    )  # Small pretrained model used for transfer learning.
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )  # Number of complete passes over the training data.
    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
    )  # Square image dimension used during training/export.
    parser.add_argument(
        "--batch",
        type=int,
        default=4,
    )  # Images processed together in one training step.
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )  # Data-loader processes; zero is safer on Windows.
    parser.add_argument(
        "--device",
        default=None,
        help="Examples: 0, 1, cpu. Default: GPU 0 when CUDA is available.",
    )
    parser.add_argument(
        "--output",
        default="models/dent_model.onnx",
    )  # Final ONNX destination used by the C++ program.

    args = parser.parse_args()  # Read all command-line values.

    if args.epochs <= 0 or args.image_size <= 0 or args.batch <= 0:
        parser.error("--epochs, --image-size and --batch must be positive.")
    if args.workers < 0:
        parser.error("--workers cannot be negative.")

    data_path = Path(args.data)
    if not data_path.exists():
        parser.error(
            f"Dataset configuration not found: {data_path}. "
            "Run generate_synthetic_dataset.py first."
        )

    device: str | int
    if args.device is not None:
        device = args.device  # Respect an explicitly requested device.
    else:
        device = 0 if torch.cuda.is_available() else "cpu"
        # Automatically use GPU 0 when CUDA is available, otherwise CPU.

    runs_directory = Path("runs").resolve()  # Training logs and weights folder.
    model = YOLO(args.base_model)  # Load pretrained weights.

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.image_size,
        batch=args.batch,
        device=device,
        workers=args.workers,
        amp=False,  # Disable automatic mixed precision for compatibility.
        project=str(runs_directory),
        name="synthetic_dent_detector",
        exist_ok=True,
    )  # Fine-tune the model on the dent dataset.

    if model.trainer is None:
        raise RuntimeError("Ultralytics did not return a trainer after training.")

    best_model_path = Path(model.trainer.best)  # Best validation checkpoint.
    if not best_model_path.exists():
        raise FileNotFoundError(
            f"Best trained model was not found: {best_model_path}"
        )

    trained_model = YOLO(str(best_model_path))  # Reload the best checkpoint.
    exported_path = Path(
        trained_model.export(
            format="onnx",
            imgsz=args.image_size,
            simplify=True,
        )
    )  # Convert PyTorch best.pt into a portable ONNX model.

    destination = Path(args.output)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )  # Create the models folder when needed.

    shutil.copy2(
        exported_path,
        destination,
    )  # Copy ONNX file while preserving metadata.

    print(f"Best PyTorch model: {best_model_path.resolve()}")
    print(f"ONNX model copied to: {destination.resolve()}")


if __name__ == "__main__":  # Run only when this script is executed directly.
    main()
