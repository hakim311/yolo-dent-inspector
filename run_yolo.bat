@echo off
rem Run the already-built YOLO dent-inspector executable with sample files.
setlocal

rem Expected executable location for a Visual Studio Debug build.
set "EXE=build\bin\Debug\dent_inspector.exe"

rem Stop with a helpful message when the project has not been built yet.
if not exist "%EXE%" (
    echo Error: %EXE% was not found. Build the project first.
    exit /b 1
)

rem Analyze the included sample image and save results without opening a window.
"%EXE%" ^
  --input images\sample_car_panel.png ^
  --model models\dent_model.onnx ^
  --classes config\classes.txt ^
  --output-dir output ^
  --no-display

endlocal
