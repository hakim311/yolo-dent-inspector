# Pre-push checklist

Run these commands from the project root:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_windows.ps1
.\run_yolo.bat
python -m py_compile .\scripts\*.py
```

Confirm that:

- the build completes without errors;
- the annotated sample image looks correct;
- `output/sample_car_panel_report.json` is valid JSON;
- no `build`, `runs`, `synthetic_dataset`, generated output, or Python cache files are staged;
- `models/dent_model.onnx` is intentionally staged;
- the repository license and third-party notices match the intended use.

Suggested Git commands:

```powershell
git init
git add .
git status
git diff --cached --check
git commit -m "Add YOLO dent inspection pipeline"
```
