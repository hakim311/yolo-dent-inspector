# YOLO Dent Inspector

A small **C++17 + OpenCV DNN + YOLO/ONNX** proof of concept for detecting synthetic dents on vehicle-panel images.

The application:

- detects dents with a trained YOLO model;
- draws bounding boxes, confidence scores, and severity labels;
- estimates an approximate dent size;
- saves an annotated image and a JSON report.

> The included model was trained on synthetic ellipse-like dents. It demonstrates the complete training and deployment pipeline, but it is not a production detector for real vehicle damage.

## Example result

![Example dent detections](docs/sample_result.jpg)

## Pipeline

```text
Input image
   ↓
Letterbox resize and normalization
   ↓
YOLO ONNX inference with OpenCV DNN
   ↓
Confidence filtering and NMS
   ↓
Size analysis
   ↓
Annotated image and JSON report
```

## Requirements

Windows setup:

- Visual Studio 2022 Build Tools with **Desktop development with C++**
- CMake
- Git

Python is only needed for generating synthetic images or retraining the model.

## Build

Open PowerShell in the project folder and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_windows.ps1
```

The script installs or reuses vcpkg, installs OpenCV, configures CMake, and builds the program.

The executable is created at:

```text
build\bin\Debug\dent_inspector.exe
```

## Run the included example

```powershell
.\build\bin\Debug\dent_inspector.exe `
  --input .\images\sample_car_panel.png `
  --model .\models\dent_model.onnx `
  --classes .\config\classes.txt `
  --output-dir .\output `
  --no-display
```

A shorter command is also provided:

```powershell
.\run_yolo.bat
```

Generated files:

```text
output\sample_car_panel_annotated.jpg
output\sample_car_panel_report.json
```

## Create another synthetic test image

Install the Python packages once:

```powershell
python -m pip install -r .\scripts\requirements.txt
```

Create a new image:

```powershell
python .\scripts\create_new_test.py --seed 1234
```

Run the detector on it:

```powershell
.\build\bin\Debug\dent_inspector.exe `
  --input .\images\new_test_dent.jpg `
  --model .\models\dent_model.onnx `
  --classes .\config\classes.txt `
  --output-dir .\output `
  --no-display
```

The same seed creates the same image. A different seed creates another image.

## Retrain and export the model

Training is only necessary when the data, labels, classes, or model should change.

```powershell
python .\scripts\generate_synthetic_dataset.py
python .\scripts\train_and_export_yolo.py
```

The exported model is copied to:

```text
models\dent_model.onnx
```

## Main files

```text
include\Detection.hpp       Data stored for one detection
src\main.cpp                Coordinates the complete pipeline
src\YoloDetector.cpp        Preprocessing, inference, and NMS
src\DamageAnalyzer.cpp      Approximate size and severity
src\Visualizer.cpp          Bounding boxes and labels
src\ReportWriter.cpp        JSON report generation
models\dent_model.onnx      Trained one-class YOLO model
```

## Current limitations

- The model and test images are synthetic.
- The C++ parser currently expects one class: `dent`.
- Confidence is not a physical damage measurement.
- Bounding boxes do not measure dent depth.
- Millimetre values require camera calibration.
- Real deployment needs labelled vehicle images, negative examples, varied lighting, independent evaluation, and likely segmentation or 3D information.

Possible extensions include scratches, cracks, paint damage, broken parts, multiple camera-calibration profiles, segmentation, and depth estimation.
## Build troubleshooting

If vcpkg is already installed in another folder, provide its path:

    .\setup_windows.ps1 -VcpkgRoot "C:\path\to\vcpkg"
