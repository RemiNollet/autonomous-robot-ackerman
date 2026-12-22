"""ONNX export for LaneCNN (M4, docs/decisions.md ADR-28).

Loads the trained checkpoint and writes a single-file ONNX model:
  input   float32 (1, 3, 80, 160), already standardized -- preprocessing
          stays outside the graph (NFR-8, perception/model/preprocess.py)
  output  float32 (1, 4): the raw normalized prediction head
          (e_y, e_psi, kappa, confidence_logit). LaneCNN.forward() also
          returns the b3 feature map; a wrapper drops it at export time,
          LaneCNN itself is untouched.

Exporter and shapes follow ADR-28: dynamo-based exporter, opset pinned to
20, batch fixed at 1, no dynamic axes. Numerical equivalence against
PyTorch is verified separately, not here.

Provenance: the md5 of the checkpoint bytes actually loaded is embedded as
metadata_props["checkpoint_md5"]. It must equal ADR-28's recorded value,
otherwise the export aborts -- a different checkpoint needs its own ADR
before it is exported (pass its md5 via --expected-md5 once it has one).

Usage:
    python3 perception/model/export_onnx.py
    python3 perception/model/export_onnx.py --output /tmp/lane_cnn.onnx
"""

import argparse
import hashlib
import io
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from perception.model.lane_cnn import (  # noqa: E402
    IN_CHANNELS, IN_HEIGHT, IN_WIDTH, LaneCNN,
)

CHECKPOINT_PATH = "perception/model/checkpoints/lane_cnn_width1.0_best.pt"
ONNX_PATH = "perception/model/onnx/lane_cnn_width1.0_best.onnx"
OPSET_VERSION = 20  # ADR-28
INPUT_NAME = "input"
OUTPUT_NAME = "output"
MD5_KEY = "checkpoint_md5"
ADR_28_CHECKPOINT_MD5 = "44d7c52202ba013cd86a7c12b971d402"


class PredictionHead(nn.Module):
    """Export-time wrapper returning only forward()'s (N, 4) prediction."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)[0]


def load_checkpoint(path: str, expected_md5: str):
    """Returns (eval-mode LaneCNN, md5 of the checkpoint file's bytes).

    The bytes are hashed once and the model is loaded from that same
    buffer, so the md5 is of exactly what gets exported."""
    with open(path, "rb") as f:
        raw = f.read()
    md5 = hashlib.md5(raw).hexdigest()
    if md5 != expected_md5:
        raise RuntimeError(
            f"{path!r} has md5 {md5}, expected {expected_md5}. The "
            "checkpoint changed since the md5 recorded in ADR-28; record "
            "the new one in a new ADR, then pass it via --expected-md5.")
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu")
    model = LaneCNN(width_mult=ckpt["width_mult"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, md5


def export_onnx(
        checkpoint_path: str = CHECKPOINT_PATH,
        output_path: str = ONNX_PATH,
        expected_md5: str = ADR_28_CHECKPOINT_MD5) -> str:
    """Exports the checkpoint to output_path; returns the checkpoint md5.
    Raises before writing anything if the md5 does not match."""
    model, md5 = load_checkpoint(checkpoint_path, expected_md5)
    example = torch.zeros(1, IN_CHANNELS, IN_HEIGHT, IN_WIDTH)
    program = torch.onnx.export(
        PredictionHead(model).eval(), (example,), dynamo=True,
        opset_version=OPSET_VERSION, input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME])
    program.model.metadata_props[MD5_KEY] = md5
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    program.save(output_path, external_data=False)
    return md5


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=CHECKPOINT_PATH)
    ap.add_argument("--output", default=ONNX_PATH)
    ap.add_argument(
        "--expected-md5", default=ADR_28_CHECKPOINT_MD5,
        help="md5 the checkpoint must have (default: the value recorded "
             "in ADR-28)")
    args = ap.parse_args()

    md5 = export_onnx(args.checkpoint, args.output, args.expected_md5)
    print(f"checkpoint md5 {md5} matches the expected value")
    print(f"wrote {args.output} ({os.path.getsize(args.output)} bytes, "
          f"opset {OPSET_VERSION})")


if __name__ == "__main__":
    main()
