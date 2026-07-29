# Interview notes

## 60-second explanation

> I built a YOLO-only image-inspection pipeline in C++ and OpenCV. I generated a
> small synthetic dataset with Python and OpenCV, fine-tuned YOLO11n with
> PyTorch and CUDA, and exported the best model to ONNX. The C++ application
> letterbox-resizes and normalizes an image, runs ONNX inference through OpenCV
> DNN, applies confidence filtering and non-maximum suppression, maps the boxes
> back to the original image, estimates an approximate size, draws the results
> and writes a JSON report. I separated each responsibility into its own class
> so the model or analysis logic can be replaced independently.

## File relationship

```text
scripts/generate_synthetic_dataset.py
        ↓
synthetic_dataset/images + labels
        ↓
scripts/train_and_export_yolo.py
        ↓
models/dent_model.onnx
        ↓
src/main.cpp → YoloDetector → DamageAnalyzer
                              ↘ Visualizer
                              ↘ ReportWriter
```

## Strong answers

### Why YOLO?

YOLO is a single-stage object detector with a useful balance of speed and
accuracy. It also exports cleanly to ONNX for C++ deployment.

### Why ONNX?

Training stays in Python/PyTorch while deployment stays in C++/OpenCV. The two
parts are independent.

### Why letterboxing?

It preserves the image aspect ratio. Direct stretching could distort dents and
shift the learned visual features.

### Why NMS?

YOLO may predict several overlapping boxes for one dent. NMS keeps the strongest
box and removes duplicates according to IoU.

### What did the model learn?

The current model mainly learned the artificial dark elliptical pattern created
by the generator. It did not learn the full visual variation of real dents.

### How would you improve it?

Collect and label real vehicle images, add negative examples, vary lighting and
view angles, create an independent test set, evaluate segmentation, calibrate
physical size and consider 3D surface information.

## Be honest about metrics

Say:

> The model performed strongly on the synthetic validation set, but the
> validation images came from the same generation process. Therefore, those
> metrics demonstrate pipeline consistency, not real-world dent accuracy.

Do not call the synthetic mAP value “real dent accuracy.”

## Current architecture limitation

The NVIDIA GPU was used for PyTorch training. The C++ application is configured
for CPU inference through the standard OpenCV DNN backend. GPU deployment would
require an appropriate OpenCV CUDA build or another runtime such as ONNX Runtime
with CUDA support.
