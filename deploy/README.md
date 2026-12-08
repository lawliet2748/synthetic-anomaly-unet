# deploy — SocketInspector

Standalone inference for integration. Works with an exported `.onnx` (onnxruntime, no torch) or a `.pt`
checkpoint. Model files are **not** in this repository; export one with `scripts/export_onnx.py`.

```python
from socket_inspector import SocketInspector

insp = SocketInspector("deploy/models/exp_C.onnx")   # load once
r = insp.inspect("image.jpg")                          # path, or HxWx3 uint8 RGB/BGR array
r["ng"], r["max_area"], r["max_prob"]
for reg in r["regions"]:                               # original-image coordinates
    reg["bbox"], reg["area"], reg["is_ng"], reg["contour"]   # contour: outer + hole contours
insp.draw("image.jpg", r)                              # overlay along real region outlines
```

CLI: `python deploy/socket_inspector.py model.onnx a.jpg b.jpg`

Decision rule (same as evaluation): probability ≥ 0.5 → 8-connected regions → NG if the largest region
≥ 300 px at the 640×640 working scale. Preprocessing: non-uniform `INTER_AREA` resize to 640×640, RGB 0–1;
normalisation and sigmoid are inside the exported model (input `image` float32 [N,3,640,640], output `prob`).

The model card (`<model>.json`, written by the exporter) records source run, preprocessing and rules.
