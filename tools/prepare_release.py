#!/usr/bin/env python3
"""
Collect the git-ignored model files into a directory ready to attach to a
GitHub release, with SHA-256 checksums.

The ONNX files written by export_onnx.py carry the dynamo exporter's
per-node debug metadata, which includes absolute paths on the machine that
exported them. The release copies drop that metadata. Model-level
provenance (checkpoint md5, calibration settings) is kept, and each copy is
checked to give bit-identical outputs to the file it came from.

Usage (Mac, from the repository root):
    python3 tools/prepare_release.py --out release
"""

import argparse
import hashlib
import os
import shutil
import sys

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from perception.model.lane_cnn import (  # noqa: E402
    IN_CHANNELS, IN_HEIGHT, IN_WIDTH,
)

# The second one is the pre-ADR-18 model that analyze_adr18_retrain.py
# compares against.
CHECKPOINTS = (
    "perception/model/checkpoints/lane_cnn_width1.0_best.pt",
    "perception/model/checkpoints/"
    "lane_cnn_width1.0_best_ADR14_kappa0_baseline.pt",
)
ONNX_FILES = ("perception/model/onnx/lane_cnn_width1.0_best.onnx",
              "perception/model/onnx/lane_cnn_width1.0_best_int8.onnx")


def strip_node_metadata(model: onnx.ModelProto) -> onnx.ModelProto:
    for node in model.graph.node:
        del node.metadata_props[:]
    return model


def outputs(path: str, frames: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return np.concatenate(
        [session.run(None, {name: frame[None]})[0] for frame in frames])


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def assert_no_home_path(path: str):
    with open(path, "rb") as f:
        raw = f.read()
    if os.path.expanduser("~").encode() in raw:
        raise RuntimeError(f"{path} still contains a path under your home")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="release")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    released = [shutil.copy(path, args.out) for path in CHECKPOINTS]
    frames = np.random.default_rng(0).standard_normal(
        (20, IN_CHANNELS, IN_HEIGHT, IN_WIDTH)).astype(np.float32)
    for source in ONNX_FILES:
        target = os.path.join(args.out, os.path.basename(source))
        onnx.save(strip_node_metadata(onnx.load(source)), target)
        if not np.array_equal(outputs(source, frames),
                              outputs(target, frames)):
            raise RuntimeError(f"{target} does not match {source}")
        released.append(target)

    with open(os.path.join(args.out, "SHA256SUMS"), "w") as f:
        for path in released:
            assert_no_home_path(path)
            digest, name = sha256(path), os.path.basename(path)
            f.write(f"{digest}  {name}\n")
            print(f"{digest}  {name}  {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    main()
