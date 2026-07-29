"""Generate a small synthetic YOLO dataset for pipeline testing.

The generated ellipses are not realistic vehicle dents. Use real labelled
vehicle images before treating the detector as a production system.
"""

from __future__ import annotations  # Allow modern type hints consistently.

import argparse  # Read command-line settings.
import random  # Generate repeatable dent sizes and positions.
from pathlib import Path  # Build portable file and folder paths.

import cv2  # Draw dents, blur images, and save JPG files.
import numpy as np  # Create image arrays, gradients, and pixel noise.
import yaml  # Write the dataset.yaml configuration used by YOLO.

# One YOLO label: class ID, normalized center X/Y, normalized width/height.
YoloLabel = tuple[int, float, float, float, float]


def create_image(
    width: int,
    height: int,
    rng: random.Random,
) -> tuple[np.ndarray, list[YoloLabel]]:
    """Create one metallic-looking image and its normalized YOLO labels."""

    base_brightness = rng.randint(185, 230)  # Choose a light-gray base color.
    image = np.full(
        (height, width, 3),  # Rows, columns, and three BGR color channels.
        base_brightness,
        dtype=np.uint8,  # Standard image values from 0 to 255.
    )

    gradient = np.linspace(
        -18,
        18,
        width,
        dtype=np.float32,
    )  # Create smooth dark-to-bright lighting from left to right.

    image = np.clip(
        image.astype(np.float32) + gradient[None, :, None],
        0,
        255,
    ).astype(np.uint8)  # Apply the gradient and restore normal image type.

    noise_generator = np.random.default_rng(
        rng.randint(0, 10_000_000)
    )  # Create a repeatable NumPy noise pattern for this image.

    pixel_noise = noise_generator.normal(
        0.0,
        3.5,
        image.shape,
    )  # Generate one small random brightness change per pixel channel.

    image = np.clip(
        image.astype(np.float32) + pixel_noise,
        0,
        255,
    ).astype(np.uint8)  # Add texture while keeping valid pixel values.

    labels: list[YoloLabel] = []  # Store one YOLO label for every dent.
    dent_count = rng.randint(1, 6)  # Put between one and six dents in the image.

    for _ in range(dent_count):
        radius_x = rng.randint(10, 34)  # Horizontal dent radius.
        radius_y = rng.randint(8, 30)  # Vertical dent radius.

        center_x = rng.randint(
            radius_x + 15,
            width - radius_x - 15,
        )  # Keep the dent away from left and right borders.

        center_y = rng.randint(
            radius_y + 15,
            height - radius_y - 15,
        )  # Keep the dent away from top and bottom borders.

        angle = rng.randint(-25, 25)  # Give dents different orientations.
        dark_value = rng.randint(55, 125)  # Choose the dent's dark-gray shade.

        overlay = image.copy()  # Draw on a copy so the dent can be blended softly.
        cv2.ellipse(
            overlay,
            (center_x, center_y),
            (radius_x, radius_y),
            angle,
            0,
            360,
            (dark_value, dark_value, dark_value),
            cv2.FILLED,
        )  # Draw the filled dark dent shape.

        image = cv2.addWeighted(
            overlay,
            0.45,
            image,
            0.55,
            0,
        )  # Blend the dent with the metallic background.

        cv2.ellipse(
            image,
            (
                center_x - max(1, radius_x // 5),
                center_y - max(1, radius_y // 5),
            ),
            (max(2, radius_x // 3), max(2, radius_y // 4)),
            angle,
            0,
            360,
            (235, 235, 235),
            1,
        )  # Add a bright reflection line inside the dent.

        box_width = 2 * radius_x + 8  # Dent width plus a small label margin.
        box_height = 2 * radius_y + 8  # Dent height plus a small label margin.

        labels.append(
            (
                0,  # Class 0 means "dent".
                center_x / width,  # Normalize center X to 0-1.
                center_y / height,  # Normalize center Y to 0-1.
                box_width / width,  # Normalize bounding-box width.
                box_height / height,  # Normalize bounding-box height.
            )
        )

    blurred = cv2.GaussianBlur(
        image,
        (3, 3),
        0,
    )  # Soften artificial edges and strong pixel noise.

    return blurred, labels


def write_split(
    root: Path,
    split: str,
    image_count: int,
    seed: int,
) -> None:
    """Generate and save one dataset split such as train or val."""

    image_directory = root / "images" / split  # Example: images/train.
    label_directory = root / "labels" / split  # Example: labels/train.

    image_directory.mkdir(parents=True, exist_ok=True)
    label_directory.mkdir(parents=True, exist_ok=True)
    # Create all missing parent folders without failing if they already exist.

    rng = random.Random(seed)  # Fixed seed makes the generated split reproducible.

    for index in range(image_count):
        image, labels = create_image(640, 420, rng)  # Generate one image and labels.
        file_stem = f"synthetic_{index:04d}"  # Example: synthetic_0005.

        image_path = image_directory / f"{file_stem}.jpg"
        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError(f"Could not write image: {image_path}")

        label_path = label_directory / f"{file_stem}.txt"
        with label_path.open("w", encoding="utf-8") as output:
            for class_id, center_x, center_y, width, height in labels:
                output.write(
                    f"{class_id} {center_x:.6f} {center_y:.6f} "
                    f"{width:.6f} {height:.6f}\n"
                )  # Write one YOLO annotation line for each dent.


def main() -> None:
    """Read settings, generate train/val data, and write dataset.yaml."""

    parser = argparse.ArgumentParser(
        description="Generate a synthetic YOLO dent dataset."
    )
    parser.add_argument(
        "--output",
        default="synthetic_dataset",
    )  # Root folder for the generated dataset.
    parser.add_argument(
        "--train-count",
        type=int,
        default=160,
    )  # Number of training images.
    parser.add_argument(
        "--val-count",
        type=int,
        default=40,
    )  # Number of validation images.

    args = parser.parse_args()  # Read command-line values.

    if args.train_count <= 0 or args.val_count <= 0:
        parser.error("--train-count and --val-count must be positive.")

    root = Path(args.output).resolve()  # Convert output to a full absolute path.
    write_split(root, "train", args.train_count, seed=42)
    write_split(root, "val", args.val_count, seed=84)
    # Different seeds prevent identical training and validation images.

    dataset_config = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "dent"},
    }  # Tell Ultralytics where images are and what class 0 means.

    with (root / "dataset.yaml").open("w", encoding="utf-8") as output:
        yaml.safe_dump(
            dataset_config,
            output,
            sort_keys=False,
        )  # Save the dataset configuration in readable order.

    print(f"Synthetic dataset created at: {root}")
    print("Training images:  ", args.train_count)
    print("Validation images:", args.val_count)
    print("This dataset demonstrates the pipeline; it is not real dent data.")


if __name__ == "__main__":  # Run main only when this file is executed directly.
    main()
