"""Stage the exact checkpoint shards needed for the official DSpark drafter."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time


def copy_shard(source, destination):
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as src, destination.open("wb") as dst:
        while chunk := src.read(8 << 20):
            digest.update(chunk)
            dst.write(chunk)
            size += len(chunk)
    sha256 = digest.hexdigest()
    with destination.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != sha256:
            raise OSError(f"staged checkpoint checksum failed for {source.name}")
    return {"bytes": size, "sha256": sha256}


def stage(source, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    index_name = "model.safetensors.index.json"
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "deepseek_v41":
        raise ValueError("expected a DeepSeek V4.1 checkpoint")
    mapping = json.loads((source / index_name).read_text())["weight_map"]
    selected = {name: shard for name, shard in mapping.items()
                if name.startswith("mtp.") or name in ("embed.weight", "head.weight")}
    if not {"embed.weight", "head.weight"} <= selected.keys() or len(selected) <= 2:
        raise ValueError("checkpoint is missing DSpark or shared embedding/head weights")
    shards = sorted(set(selected.values()))
    if any(Path(shard).name != shard for shard in shards):
        raise ValueError("expected checkpoint shards in the checkpoint directory")
    required = sum((source / shard).stat().st_size for shard in shards)
    if required > shutil.disk_usage(destination.parent).free:
        raise OSError(f"staging requires at least {required} free bytes in {destination.parent}")

    begin = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=".dspark-stage-", dir=destination.parent) as scratch:
        staged = Path(scratch) / "checkpoint"
        staged.mkdir()
        for name in ("config.json", "tokenizer.json"):
            shutil.copyfile(source / name, staged / name)
        (staged / "inference").mkdir()
        for file in (source / "inference").iterdir():
            if file.suffix == ".py" or file.name == "config.json":
                shutil.copyfile(file, staged / "inference" / file.name)
        with ThreadPoolExecutor(max_workers=3) as workers:
            copies = {shard: workers.submit(copy_shard, source / shard, staged / shard) for shard in shards}
            manifest = {shard: copy.result() for shard, copy in copies.items()}
        (staged / index_name).write_text(json.dumps({"weight_map": selected}) + "\n")
        stats = {"source": str(source.resolve()), "tensors": len(selected), "shards": manifest,
                 "elapsed_s": time.perf_counter() - begin}
        (staged / "dspark-stage.json").write_text(json.dumps(stats, indent=2) + "\n")
        staged.rename(destination)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.source, args.destination), indent=2))
