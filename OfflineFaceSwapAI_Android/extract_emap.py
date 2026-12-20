"""
Extracts the 512x512 float32 `emap` projection matrix from `inswapper_128.onnx`
into `emap.bin` (1 MB) so the Android app can run InsightFace ONNX Runtime offline.

Usage on PC:
    pip install onnx numpy
    python extract_emap.py path/to/inswapper_128.onnx
"""
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

if len(sys.argv) < 2:
    print("Usage: python extract_emap.py <path_to_inswapper_128.onnx>")
    sys.exit(1)

model_path = Path(sys.argv[1])
if not model_path.is_file():
    print(f"File not found: {model_path}")
    sys.exit(1)

model = onnx.load(str(model_path))
emap = numpy_helper.to_array(model.graph.initializer[-1]).astype(np.float32)

if emap.shape != (512, 512):
    raise ValueError(f"Unexpected emap shape: {emap.shape} (expected (512, 512))")

out_path = model_path.parent / "emap.bin"
emap.tofile(str(out_path))
print(f"OK! Saved {out_path} ({out_path.stat().st_size} bytes)")
