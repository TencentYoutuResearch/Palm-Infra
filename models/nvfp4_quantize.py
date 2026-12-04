"""CPU NVFP4 reference quantization; no CUDA or calibration inputs required.

The FP32 global scale belongs to one expert projection, not an entire MoE
layer. Codes use E2M1 RNE, scales use positive E4M3FN RNE, block size 16.
MSE searches all positive finite E4M3 scales at the same fixed global scale.
"""
from pathlib import Path
import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
_codes = np.arange(127, dtype=np.uint8)
_exp, _mant = (_codes >> 3).astype(int), (_codes & 7).astype(int)
E4M3 = np.where(_exp == 0, _mant / 512.,
                (1 + _mant / 8.) * np.exp2(_exp - 7)).astype(np.float32)


def nearest(values, grid):
    """Round to nearest, ties to the code with an even low bit."""
    hi = np.searchsorted(grid, values).clip(0, len(grid) - 1)
    lo = np.maximum(hi - 1, 0)
    dl, dh = values - grid[lo], grid[hi] - values
    return np.where((dl < dh) | ((dl == dh) & ((lo & 1) == 0)), lo, hi).astype(np.uint8)


def quantize(matrix, method="max"):
    """Return packed row-major codes, FP8 scale bytes, and FP32 global scale."""
    w = np.asarray(matrix, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] % 16 or not w.size or not np.isfinite(w).all():
        raise ValueError("NVFP4 needs a finite nonempty matrix with K divisible by 16")
    if method not in ("max", "mse"):
        raise ValueError("NVFP4 method must be max or mse")
    global_scale = np.float32(float(np.max(np.abs(w))) / (6 * 448))
    if global_scale == 0:
        global_scale = np.float32(1)
    blocks = w.reshape(-1, 16)
    magnitude = np.abs(blocks)
    scale_codes = nearest(np.maximum(magnitude.max(axis=1) / (6 * global_scale),
                                    E4M3[1]), E4M3)
    if method == "mse":
        # Bound temporary memory independently of the source projection size.
        for first in range(0, len(blocks), 2048):
            x = magnitude[first:first + 2048]
            best = np.full(len(x), np.inf, dtype=np.float64)
            selected = scale_codes[first:first + len(x)].copy()
            for code in range(1, len(E4M3)):
                scale = E4M3[code] * global_scale
                q = nearest(x / scale, E2M1)
                error = np.square(x - E2M1[q] * scale).sum(axis=1, dtype=np.float64)
                better = error < best
                best[better], selected[better] = error[better], code
            scale_codes[first:first + len(x)] = selected
    scales = E4M3[scale_codes] * global_scale
    q = nearest(magnitude / scales[:, None], E2M1)
    q |= np.signbit(blocks).astype(np.uint8) << 3
    q = q.reshape(w.shape)
    return q[:, 0::2] | (q[:, 1::2] << 4), scale_codes.reshape(w.shape[0], -1), global_scale


def stream_fused_experts(index, name, directory, *, split_gate_up=False, method="max"):
    """Quantize fused BF16 [E,N,K], retaining separate gate/up global scales."""
    from transpile import Precision, StreamedWeight, WeightByteRange, WEIGHT_FLAG_NVFP4_Q8_PAIR
    from safetensors_stream import _pair_pack_nvfp4
    t = index.tensor(name)
    if t.dtype != "BF16" or len(t.shape) != 3:
        raise ValueError(f"expected fused BF16 experts: {name}")
    experts, rows, columns = t.shape
    if rows % (8 if split_gate_up else 4) or columns % 16:
        raise ValueError(f"unsupported NVFP4 expert geometry: {t.shape}")
    base = Path(directory) / name.replace('.', '_')
    data_path, scale_path = str(base) + '.codes', str(base) + '.scales'
    matrix_bytes = rows * columns * 2
    with open(t.source.path, 'rb') as source, open(data_path, 'wb') as data, open(scale_path, 'wb') as sidecar:
        for expert in range(experts):
            source.seek(t.source.offset + expert * matrix_bytes)
            raw = source.read(matrix_bytes)
            if len(raw) != matrix_bytes:
                raise EOFError(name)
            w = (np.frombuffer(raw, dtype='<u2').astype(np.uint32) << 16).view(np.float32).reshape(rows, columns)
            parts = np.split(w, 2) if split_gate_up else [w]
            block_scales, globals_ = [], []
            for part in parts:
                codes, scales, global_scale = quantize(part, method)
                data.write(_pair_pack_nvfp4(columns // 2)(codes.tobytes()))
                block_scales.append(scales.tobytes())
                globals_.append(np.full(len(part), global_scale, dtype='<f4').tobytes())
            for payload in block_scales + globals_:
                sidecar.write(payload)
    return StreamedWeight(Precision.NVFP4, (experts * rows, columns),
        [WeightByteRange(data_path, 0, Path(data_path).stat().st_size)],
        [WeightByteRange(scale_path, 0, Path(scale_path).stat().st_size)],
        group_size=16, num_groups=experts * rows * (columns // 16),
        flags=WEIGHT_FLAG_NVFP4_Q8_PAIR, expert_interleave_count=experts)


def quantize_dense_cpp(weight, path):
    """Use the existing C++ W4G32 exporter with bounded Python staging memory."""
    import subprocess
    from transpile import Precision, StreamedWeight, WeightByteRange, _find_cpp_quant_helper, _read_weight_header
    helper = _find_cpp_quant_helper()
    if not helper:
        raise RuntimeError("build mollm-quantize before converting Qwen4")
    raw, target = Path(str(path) + '.raw'), Path(str(path) + '.quant')
    rows, columns = weight.logical_shape
    if weight.precision != Precision.FP16 or weight.scales_size:
        raise ValueError("dense quantization requires an unscaled FP16 matrix")
    try:
        with raw.open('wb') as f:
            StreamedWeight._copy_ranges(f, weight.data_ranges)
        subprocess.run([helper, str(raw), str(target), 'f16', str(rows), str(columns), 'w4', '32'],
                       check=True, stdout=subprocess.DEVNULL)
    finally:
        raw.unlink(missing_ok=True)
    h = _read_weight_header(str(target))
    if h['precision'] != int(Precision.INT4) or h['group_size'] != 32 or h['scales_size']:
        raise ValueError("unexpected C++ W4G32 output format")
    return StreamedWeight(Precision.INT4, weight.logical_shape,
        [WeightByteRange(str(target), h['data_offset'], h['data_size'])],
        group_size=h['group_size'], num_groups=h['num_groups'], flags=h['flags'])
