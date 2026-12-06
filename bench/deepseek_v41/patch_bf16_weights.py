"""Rewrite a V4.1 package's BF16-sourced weights as raw bfloat16 bits, in place.

Packages converted before the WEIGHT_FLAG_FP16_BF16_BITS flag stored those
weights as FP16, which changes every value below 2^-14. Both encodings use two
bytes per element, so the fix is an in-place rewrite of the data plus one
header flag. The original bytes are saved first, and --restore puts them back.
"""
import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "models"))
from safetensors_stream import SafeTensorIndex  # noqa: E402
from transpile import (PACKAGE_MAGIC, WEIGHT_FLAG_FP16_BF16_BITS, WEIGHT_MAGIC,  # noqa: E402
                       Precision)

HEADER = 88
SOURCES = (
    (re.compile(r"^\./embed_tokens\.weights$"), lambda m: "embed.weight"),
    (re.compile(r"^\./layer_(\d+)_attn_compressor_wkv_weight\.weights$"),
     lambda m: f"layers.{m[1]}.attn.compressor.wkv.weight"),
    (re.compile(r"^\./layer_(\d+)_attn_indexer_weights_proj_weight\.weights$"),
     lambda m: f"layers.{m[1]}.attn.indexer.weights_proj.weight"),
    (re.compile(r"^\./layer_(\d+)_attn_indexer_wk_weight\.weights$"),
     lambda m: f"layers.{m[1]}.attn.indexer.wk.weight"),
)


def fp16_of(bits: bytes) -> bytes:
    values = (np.frombuffer(bits, "<u2").astype(np.uint32) << 16).view(np.float32)
    return values.astype(np.float16).tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("backup", type=Path, help="directory for the original bytes")
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with args.package.open("rb") as f:
        magic, _version = struct.unpack("<II", f.read(8))
        if magic != PACKAGE_MAGIC:
            parser.error("not a package")
        pairs = struct.unpack("<" + "QQ" * 7, f.read(112))
        meta_off, meta_len, weights_off = pairs[0], pairs[1], pairs[10]
        f.seek(meta_off)
        weights = json.loads(f.read(meta_len))["weights"]

    index = SafeTensorIndex(str(args.checkpoint))
    args.backup.mkdir(parents=True, exist_ok=True)
    changed = unchanged = 0
    with args.package.open("rb" if args.dry_run else "r+b") as f:
        for ref, (offset, size) in sorted(weights.items()):
            f.seek(weights_off + offset)
            header = bytearray(f.read(HEADER))
            wmagic, flags, _ndim, precision = struct.unpack_from("<IIII", header)
            if wmagic != WEIGHT_MAGIC or precision != int(Precision.FP16):
                continue
            source = next((name(m) for pattern, name in SOURCES if (m := pattern.match(ref))), None)
            if source is None:
                parser.error(f"FP16 weight with no known BF16 source: {ref}")
            data_offset, data_size = struct.unpack_from("<QQ", header, 48)
            position = weights_off + offset + data_offset
            saved = args.backup / (ref.strip("./").replace("/", "_") + ".orig")
            if args.restore:
                if not saved.exists():
                    print(f"{ref}: no backup, left as is")
                    continue
                original = saved.read_bytes()
                if len(original) != HEADER + data_size:
                    parser.error(f"backup size mismatch for {ref}")
                if not args.dry_run:
                    f.seek(weights_off + offset)
                    f.write(original[:HEADER])
                    f.seek(position)
                    f.write(original[HEADER:])
                changed += 1
                print(f"{ref}: restored")
                continue
            tensor = index.tensor(source)
            if tensor.dtype != "BF16" or tensor.source.size != data_size:
                parser.error(f"{ref}: checkpoint tensor {source} is {tensor.dtype}, {tensor.source.size} bytes")
            with open(tensor.source.path, "rb") as checkpoint:
                checkpoint.seek(tensor.source.offset)
                bits = checkpoint.read(data_size)
            f.seek(position)
            current = f.read(data_size)
            if flags & WEIGHT_FLAG_FP16_BF16_BITS:
                if current != bits:
                    parser.error(f"{ref}: flagged as BF16 bits but differs from the checkpoint")
                unchanged += 1
                print(f"{ref}: already BF16 bits")
                continue
            if current != fp16_of(bits):
                parser.error(f"{ref}: package data is not the FP16 conversion of {source}")
            differing = int((np.frombuffer(current, "<f2").astype(np.float32) !=
                             (np.frombuffer(bits, "<u2").astype(np.uint32) << 16).view(np.float32)).sum())
            print(f"{ref}: {data_size // 2} values, {differing} changed by FP16 -> rewriting from {source}")
            if args.dry_run:
                changed += 1
                continue
            if not saved.exists():
                temporary = saved.with_suffix(".tmp")
                with temporary.open("wb") as out:
                    out.write(bytes(header))
                    out.write(current)
                    out.flush()
                    os.fsync(out.fileno())
                temporary.rename(saved)
            f.seek(position)
            f.write(bits)
            struct.pack_into("<I", header, 4, flags | WEIGHT_FLAG_FP16_BF16_BITS)
            f.seek(weights_off + offset)
            f.write(header)
            changed += 1
        if not args.dry_run:
            f.flush()
            os.fsync(f.fileno())
    print(f"{'restored' if args.restore else 'rewritten'}: {changed}, already current: {unchanged}"
          + (" (dry run)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
