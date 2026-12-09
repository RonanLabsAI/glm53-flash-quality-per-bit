"""Inventory exact safetensors bytes without reading tensor payloads."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess


def inspect(path):
    dtype_bytes = Counter()
    reference_parameters = 0
    files = []
    seen = set()
    for shard in sorted(path.glob("*.safetensors")):
        with shard.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            raw = stream.read(size)
            header = json.loads(raw)
        files.append(dict(name=shard.name, bytes=shard.stat().st_size,
                          header_sha256=hashlib.sha256(raw).hexdigest()))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            if name in seen:
                raise ValueError(f"duplicate tensor {name}")
            seen.add(name)
            start, end = tensor["data_offsets"]
            dtype_bytes[tensor["dtype"]] += end - start
            if not name.endswith((".weight_scale_inv", ".weight_scale", ".input_scale", ".weight_scale_2")):
                reference_parameters += math.prod(tensor["shape"])
    if not files:
        gguf = sorted(path.glob("*.gguf"))
        if gguf:
            return dict(path=str(path), directory_bytes=int(subprocess.check_output(
                ["du", "-sbL", path]).split()[0]), gguf_bytes=sum(f.stat().st_size for f in gguf),
                shards=[dict(name=f.name, bytes=f.stat().st_size) for f in gguf])
        raise ValueError(f"no safetensor shards under {path}")
    return dict(path=str(path), directory_bytes=int(subprocess.check_output(["du", "-sbL", path]).split()[0]),
                safetensors_bytes=sum(file["bytes"] for file in files),
                payload_bytes=sum(dtype_bytes.values()), payload_by_dtype=dict(dtype_bytes),
                stored_nonscale_elements=reference_parameters, shards=files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("arm", type=Path)
    args = parser.parse_args()
    reference = inspect(args.reference)
    arm = reference if args.reference == args.arm else inspect(args.arm)
    params = reference["stored_nonscale_elements"]
    arm["reference_parameter_count"] = params
    if "gguf_bytes" in arm:
        arm["gguf_bits_per_reference_parameter"] = 8*arm["gguf_bytes"]/params
    else:
        arm.update(payload_bits_per_reference_parameter=8*arm["payload_bytes"]/params,
                   safetensors_bits_per_reference_parameter=8*arm["safetensors_bytes"]/params)
    print(json.dumps(arm, indent=2))
