# Code walkthrough

## `main.cpp`

Reads command-line settings, loads the input image, creates `YoloDetector`, runs
the pipeline and saves the annotated image and JSON report.

## `Detection.hpp`

Defines the data carried between pipeline stages:

- class ID and class name;
- confidence;
- bounding box;
- approximate diameter;
- severity.

## `YoloDetector`

### Preprocessing

1. Letterbox-resizes the image without changing its aspect ratio.
2. Adds gray padding to reach the model input size.
3. Converts BGR to RGB.
4. Normalizes pixel values from 0–255 to 0–1.
5. Builds a tensor shaped approximately `[1, 3, 640, 640]`.

### Inference

OpenCV DNN loads `models/dent_model.onnx` and executes one forward pass on the
CPU. Training used CUDA, but this standard OpenCV deployment uses CPU inference.

### Postprocessing

1. Reads the current one-class YOLO11 output shaped `[1, 5, predictions]`.
2. Removes predictions below the confidence threshold.
3. Converts model coordinates back to the original image.
4. Applies non-maximum suppression to remove duplicate overlapping boxes.
5. Returns `std::vector<Detection>`.

## `DamageAnalyzer`

Uses the mean of the bounding-box width and height as an approximate diameter.
With `--pixels-per-mm`, it also calculates an approximate millimetre value.
This is not a measurement of dent depth.

## `Visualizer`

Draws each box, confidence and severity on a copy of the input image.

## `ReportWriter`

Writes the detector output as JSON. It also escapes special characters and
checks whether the output stream completed successfully.

## Python scripts

- `generate_synthetic_dataset.py`: creates images and YOLO label files;
- `create_new_test.py`: reuses the generator to create one unseen image;
- `train_and_export_yolo.py`: fine-tunes YOLO and exports `best.pt` to ONNX.
