#!/usr/bin/env python3
"""Smoke tests for MoE expert storage package metadata."""

import io
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))

from safetensors_stream import SafeTensorSlice, aggregate_mxfp4_experts
from transpile import (
    WEIGHT_FLAG_MXFP4_COMPACT_SCALES,
    GraphBuilder,
    Precision,
    StreamedWeight,
    WEIGHT_FLAG_INT4_BG32,
    WeightByteRange,
    _write_weight_file,
    save_package,
)


def read_package_metadata(path: str) -> dict:
    with open(path, "rb") as f:
        header = f.read(128)
        meta_off, meta_len = struct.unpack_from("<QQ", header, 8)
        f.seek(meta_off)
        return json.loads(f.read(meta_len))


def read_package_weights_offset(path: str) -> int:
    with open(path, "rb") as f:
        return struct.unpack_from("<Q", f.read(128), 88)[0]


def check_mxfp4_scale_masks(root: Path):
    """Keep both raw projections before the optional masks of each expert."""
    tensors = {}
    names = []
    matrices = []
    original_scales = []
    masks = []
    for i in range(4):
        # Two experts, each with gate and up. Exercise both sides of bit 32.
        name = f"matrix{i}"
        names.append(name + ".weight")
        codes = bytes([i]) * (2 * 64 * 16)
        scales = bytearray([120] * 128)
        scales[i] = scales[32 + i] = 121
        scales[64] = 119  # The second row must use its original E8M0 bytes.
        matrices.append(codes)
        masks.append(struct.pack("<6I", 0, 1 << i, 1 << i, 1, 0, 0))
        path = root / name
        path.write_bytes(codes + scales)
        tensors[names[-1]] = SafeTensorSlice(
            names[-1], "I8", (2, 1024), WeightByteRange(str(path), 0, len(codes)))
        tensors[name + ".scale"] = SafeTensorSlice(
            name + ".scale", "F8_E8M0", (2, 64),
            WeightByteRange(str(path), len(codes), len(scales)))
        original_scales.append(bytes(scales))

    class Index:
        tensor = staticmethod(tensors.__getitem__)

    for compact in (False, True):
        weight = aggregate_mxfp4_experts(
            Index(), names, interleave_expert_count=2, compact_scales=compact)
        assert bool(weight.header()["flags"] & WEIGHT_FLAG_MXFP4_COMPACT_SCALES) == compact
        payloads = list(weight.expert_payloads())
        assert len(payloads) == 2
        for expert, ranges in enumerate(payloads):
            output = io.BytesIO()
            weight._copy_ranges(output, ranges, chunk_size=64)
            pair = slice(2 * expert, 2 * expert + 2)
            expected = b"".join(matrices[pair] + original_scales[pair])
            if compact:
                expected += b"".join(masks[pair])
            assert output.getvalue() == expected


def main():
    with tempfile.TemporaryDirectory() as tmp:
        check_mxfp4_scale_masks(Path(tmp))
        weights_dir = Path(tmp) / "weights"
        weights_dir.mkdir()

        gate_up_name = "layer0_experts_gate_up.weights"
        down_name = "layer0_experts_down.weights"

        # Logical gate_up: E=2, rows_per_expert=8, K=32. Canonical BG32
        # stores one self-contained 160-byte block per expert.
        gate_up_q4 = np.arange(2 * 160, dtype=np.uint8)
        _write_weight_file(
            str(weights_dir / gate_up_name),
            gate_up_q4,
            group_size=32,
            num_groups=16,
            precision=Precision.INT4,
            logical_shape=(16, 32),
            flags=WEIGHT_FLAG_INT4_BG32,
        )

        # Logical down uses the same canonical blocks and is streamed in
        # expert-major order without a separate scale plane.
        down_q4 = np.arange(2 * 160, dtype=np.uint8)
        down_source = Path(tmp) / "down-source.bin"
        down_source.write_bytes(down_q4.tobytes())
        streamed_down = StreamedWeight(
            precision=Precision.INT4,
            logical_shape=(16, 32),
            data_ranges=[
                WeightByteRange(str(down_source), 0, down_q4.nbytes),
            ],
            group_size=32,
            num_groups=16,
            flags=WEIGHT_FLAG_INT4_BG32,
            expert_interleave_count=2,
        )

        g = GraphBuilder()
        x = g.input("x", (32, 1), prec=Precision.FP32)
        gate_up = g.weight("./" + gate_up_name, (16, 32), Precision.INT4)
        down = g.weight("./" + down_name, (16, 32), Precision.INT4)
        g.matmul(x, gate_up)
        g.matmul(x, down)

        package_path = str(Path(tmp) / "test.mollm")
        save_package(
            package_path,
            g,
            g,
            str(weights_dir),
            {
                "num_experts": 2,
                "moe_expert_storage": {
                    "version": 1,
                    "layout": "aggregate_rows_v1",
                    "num_experts": 2,
                    "layers": [{
                        "layer": 0,
                        "num_experts": 2,
                        "gate_up": {
                            "weight": "./" + gate_up_name,
                            "rows_per_expert": 8,
                            "cols": 32,
                        },
                        "down": {
                            "weight": "./" + down_name,
                            "rows_per_expert": 8,
                            "cols": 32,
                        },
                    }],
                },
            },
            streamed_weights={"./" + down_name: streamed_down},
        )

        metadata = read_package_metadata(package_path)
        layer = metadata["moe_expert_storage"]["layers"][0]
        gate_up_meta = layer["gate_up"]
        down_meta = layer["down"]

        assert gate_up_meta["precision"] == int(Precision.INT4)
        assert gate_up_meta["shape"][:2] == [16, 32]
        assert gate_up_meta["data_offset"] == 88
        assert gate_up_meta["scales_offset"] == 0
        assert gate_up_meta["group_size"] == 32
        assert gate_up_meta["groups_per_row"] == 1
        assert gate_up_meta["expert_data_bytes"] == gate_up_q4.nbytes // 2
        assert gate_up_meta["expert_scales_bytes"] == 0

        assert down_meta["shape"][:2] == [16, 32]
        assert down_meta["expert_data_bytes"] == down_q4.nbytes // 2
        assert down_meta["expert_scales_bytes"] == 0
        assert "expert_stride" not in down_meta
        assert down_meta["data_offset"] == 88
        assert down_meta["scales_offset"] == 0
        assert down_meta["weight_offset"] > gate_up_meta["weight_offset"]

        weights_offset = read_package_weights_offset(package_path)
        with open(package_path, "rb") as package:
            package.seek(
                weights_offset + down_meta["weight_offset"] + 88)
            payload = package.read(down_q4.nbytes)
        data_per_expert = down_q4.nbytes // 2
        expected = bytearray()
        for expert in range(2):
            expected += down_q4.tobytes()[
                expert * data_per_expert:(expert + 1) * data_per_expert]
        assert payload == expected

        # Codes, block scales and row scales remain byte-exact after pairing
        # two logical projections in one physical XMAP blob.
        g = GraphBuilder()
        layer = {"layer": 0, "num_experts": 2}
        streams = {}
        expected_pairs = [bytearray(), bytearray()]
        for key, rows, marker in (("gate_up", 8, 0x11), ("down", 4, 0x22)):
            ref = f"./{key}.weights"
            g.weight(ref, (2 * rows, 32), Precision.NVFP4)
            layer[key] = {"weight": ref, "rows_per_expert": rows, "cols": 32}
            d, s = rows * 16, rows * 6
            raw = Path(tmp) / (key + ".bin")
            codes = [bytes([marker + i]) * d for i in range(2)]
            scales = [bytes([marker + 2 + i]) * s for i in range(2)]
            raw.write_bytes(b"".join(codes + scales))
            streams[ref] = StreamedWeight(Precision.NVFP4, (2 * rows, 32),
                [WeightByteRange(str(raw), 0, 2*d)], [WeightByteRange(str(raw), 2*d, 2*s)],
                group_size=16, num_groups=4*rows, expert_interleave_count=2)
            for i in range(2):
                expected_pairs[i].extend(codes[i] + scales[i])
        save_package(package_path, g, g, str(weights_dir),
                     {"moe_expert_storage": {"version": 2, "layout": "expert_pair_v2",
                                              "num_experts": 2, "layers": [layer]}},
                     streamed_weights=streams)
        meta = read_package_metadata(package_path)
        layer = meta["moe_expert_storage"]["layers"][0]
        assert set(meta["weights"]) == {layer["storage_weight"]}
        gate, down = layer["gate_up"], layer["down"]
        assert gate["expert_stride"] == down["expert_stride"] == len(expected_pairs[0])
        assert down["data_offset"] == gate["scales_offset"] + gate["expert_scales_bytes"]
        with open(package_path, "rb") as package:
            package.seek(read_package_weights_offset(package_path) + gate["weight_offset"] + gate["data_offset"])
            assert package.read() == b"".join(expected_pairs)

    print("MoE expert storage metadata tests passed")


if __name__ == "__main__":
    main()
