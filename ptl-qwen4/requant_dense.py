#!/usr/bin/env python3
"""Copy a GGUF, re-storing selected Q8_0 tensors in a smaller K-quant (ggml_quantize_chunk through libggml-base); every other
tensor and all metadata are copied unchanged. Prints the relative RMS error of each converted tensor against its Q8_0 values.
  python3 ptl-qwen4/requant_dense.py IN.gguf OUT.gguf --type Q5_K [--match REGEX] [--dry]"""
import argparse, ctypes, re, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
import os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/gguf-py"); import gguf
from gguf.quants import dequantize
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--type", default="Q5_K")
ap.add_argument("--match", default=r"^blk\.\d+\..*\.weight$"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args(); rx = re.compile(a.match); Q = gguf.GGMLQuantizationType; NEW = Q[a.type]
lib = ctypes.CDLL(R + "/build/bin/libggml-base.so")
lib.ggml_quantize_chunk.restype = ctypes.c_size_t
lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
lib.ggml_row_size.restype = ctypes.c_size_t; lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
r = gguf.GGUFReader(a.src)
sel = [t for t in r.tensors if t.tensor_type == Q.Q8_0 and rx.search(t.name) and len(t.shape) == 2 and int(t.shape[0]) % 256 == 0]
by = {}
for t in sel:
    k = re.sub(r"blk\.\d+\.", "", t.name); by.setdefault(k, [0, 0]); by[k][0] += 1; by[k][1] += int(t.n_bytes)
print(f"{len(sel)} tensors, {sum(int(t.n_bytes) for t in sel)/2**30:.2f} GiB Q8_0 -> {a.type}")
for k, (n, b) in sorted(by.items(), key=lambda x: -x[1][1]): print(f"   {n:3d} x {k:32s} {b/2**20:8.1f} MiB")
if a.dry: sys.exit(0)

def conv(t):
    n_per_row, nrows = int(t.shape[0]), int(t.shape[1])
    f = np.ascontiguousarray(dequantize(t.data, Q.Q8_0).astype(np.float32).reshape(nrows, n_per_row))
    rs = lib.ggml_row_size(NEW.value, n_per_row); out = np.empty(nrows * rs, dtype=np.uint8)
    step = max(1, nrows // (a.threads * 2))
    def part(s):
        n = min(step, nrows - s)
        lib.ggml_quantize_chunk(NEW.value, f.ctypes.data, out.ctypes.data, s * n_per_row, n, n_per_row, None)
    with ThreadPoolExecutor(a.threads) as ex: list(ex.map(part, range(0, nrows, step)))
    back = dequantize(out.reshape(nrows, rs), NEW).reshape(nrows, n_per_row)
    err = float(np.sqrt(((back - f) ** 2).mean()) / (np.sqrt((f ** 2).mean()) + 1e-30))
    return out.reshape(nrows, rs), err

arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
w = gguf.GGUFWriter(a.dst, arch=arch, endianess=r.endianess)
for f in r.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."): continue
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)
names = {t.name for t in sel}; errs = {}
for t in r.tensors:
    if t.name in names:
        d, e = conv(t); errs[t.name] = e
        w.add_tensor(t.name, d, raw_dtype=NEW)
    else:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
e = np.array(list(errs.values())); print(f"relative RMS error vs Q8_0: mean {e.mean():.4f}, max {e.max():.4f} ({max(errs, key=errs.get)})")
