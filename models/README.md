# Model

`dent_model.onnx` is included so the YOLO-only application can run immediately.

Model class order must match `config/classes.txt`:

```text
dent
```

The model was trained on the repository's simple synthetic ellipse generator.
It is suitable for demonstrating the training/export/deployment workflow, not
for production inspection of real vehicles.
