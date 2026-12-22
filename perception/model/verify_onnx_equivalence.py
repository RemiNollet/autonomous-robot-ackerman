"""PyTorch vs ONNX Runtime equivalence for the exported LaneCNN (M4,
FR-14, docs/decisions.md ADR-29).

Runs the same preprocessed tensor through the PyTorch checkpoint and the
exported .onnx file for every image in data/dataset_v0, and reports the
absolute difference per network output, split into poses near a curvature
transition (ADR-18's definition), away from one, and off-lane (invalid)
samples. Exits non-zero if any output exceeds TOLERANCE.

Outputs are compared as the network emits them (normalized units, and the
confidence logit). Preprocessing is shared by both sides, so it cannot
contribute to the difference.

--attribution additionally separates BatchNorm fusion from the change of
runtime, and compares both backends with a float64 evaluation.

Usage:
    python3 perception/model/export_onnx.py       # writes the .onnx
    python3 perception/model/verify_onnx_equivalence.py
    python3 perception/model/verify_onnx_equivalence.py --attribution
"""

import argparse
import copy
import csv
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from torch.nn.utils.fusion import fuse_conv_bn_eval

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from perception.model.analyze_adr18_retrain import (  # noqa: E402
    L_USABLE, dist_to_next_transition,
)
from perception.model.dataset import IMG_DIR, LABELS_CSV  # noqa: E402
from perception.model.export_onnx import (  # noqa: E402
    ADR_28_CHECKPOINT_MD5, CHECKPOINT_PATH, INPUT_NAME, MD5_KEY, ONNX_PATH,
    OPSET_VERSION, OUTPUT_NAME, PredictionHead, load_checkpoint,
)
from perception.model.preprocess import preprocess  # noqa: E402
from perception.model.targets import (  # noqa: E402
    E_PSI_SCALE, E_Y_SCALE, KAPPA_SCALE,
)

OUTPUT_NAMES = ("e_y", "e_psi", "kappa", "conf_logit")
# ADR-29: per output, the geometric mean of the measured float32 noise
# envelope and the smallest injected export defect.
TOLERANCE = np.array([4e-6, 5e-6, 4e-6, 7e-5])
BUCKETS = ("near", "away", "invalid")


def bucket_of(row: dict) -> str:
    if row["valid"] != "True":
        return "invalid"
    near = dist_to_next_transition(float(row["s"])) <= L_USABLE
    return "near" if near else "away"


def load_rows(per_bucket: int = None) -> list:
    """All label rows, or `per_bucket` evenly spaced ones from each bucket
    (deterministic)."""
    with open(LABELS_CSV) as f:
        rows = list(csv.DictReader(f))
    if per_bucket is None:
        return rows
    picked = []
    for name in BUCKETS:
        group = [r for r in rows if bucket_of(r) == name]
        index = np.linspace(0, len(group) - 1, min(per_bucket, len(group)))
        picked += [group[int(i)] for i in index]
    return picked


def load_inputs(rows: list) -> list:
    """One preprocessed (1, 3, H, W) float32 array per row."""
    return [
        preprocess(Image.open(os.path.join(IMG_DIR, r["filename"])))[None]
        for r in rows]


def torch_outputs(model, inputs: list, dtype=torch.float32) -> np.ndarray:
    """(N, 4) prediction head, evaluated at batch 1 as in deployment."""
    head = PredictionHead(model).eval()
    with torch.no_grad():
        return np.array(
            [head(torch.from_numpy(x).to(dtype))[0].numpy() for x in inputs],
            dtype=np.float64)


def make_session(
        path: str, optimize: bool = True,
        threads: int = 0) -> ort.InferenceSession:
    options = ort.SessionOptions()
    if not optimize:
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(
        path, options, providers=["CPUExecutionProvider"])


def onnx_outputs(session: ort.InferenceSession, inputs: list) -> np.ndarray:
    name = session.get_inputs()[0].name
    return np.array(
        [session.run(None, {name: x})[0][0] for x in inputs],
        dtype=np.float64)


def _row(values) -> str:
    return " ".join(f"{v:11.2e}" for v in values)


def report(diff: np.ndarray, buckets: np.ndarray):
    header = " ".join(f"{n:>11s}" for n in OUTPUT_NAMES)
    print(f"{'|ONNX - PyTorch|':22s} {header}")
    for label in ("all",) + BUCKETS:
        part = diff if label == "all" else diff[buckets == label]
        print(f"{label + ' max':14s} n={len(part):<5d} {_row(part.max(0))}")
        print(f"{label + ' mean':14s} {'':7s} {_row(part.mean(0))}")


def attribution(model, inputs: list, onnx_path: str, eager, shipped):
    """Separates the sources of the difference, and checks each backend
    against a float64 evaluation of the same network."""
    fused = copy.deepcopy(model)
    for block in fused.children():
        if isinstance(block, torch.nn.Sequential):
            block[0] = fuse_conv_bn_eval(block[0], block[1])
            block[1] = torch.nn.Identity()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "unfused.onnx")
        torch.onnx.export(
            PredictionHead(model).eval(), (torch.from_numpy(inputs[0]),),
            dynamo=True, opset_version=OPSET_VERSION,
            input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
            optimize=False).save(path, external_data=False)
        ops = [n.op_type for n in onnx.load(path).graph.node]
        assert "BatchNormalization" in ops, "unfused export was fused"
        unfused = onnx_outputs(make_session(path, optimize=False), inputs)
    exact = torch_outputs(
        copy.deepcopy(model).double(), inputs, torch.float64)
    one_thread = onnx_outputs(make_session(onnx_path, threads=1), inputs)

    print("\nattribution (max, then mean, per output)")
    for label, a, b in (
            ("shipped ONNX vs PyTorch", shipped, eager),
            ("BatchNorm fusion only", torch_outputs(fused, inputs), eager),
            ("runtime only (unfused ONNX)", unfused, eager),
            ("ONNX Runtime 1 thread vs all", one_thread, shipped),
            ("PyTorch float32 vs float64", eager, exact),
            ("ONNX float32 vs float64", shipped, exact)):
        d = np.abs(a - b)
        print(f"{label:30s} {_row(d.max(0))}")
        print(f"{'':30s} {_row(d.mean(0))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=CHECKPOINT_PATH)
    ap.add_argument("--onnx", default=ONNX_PATH)
    ap.add_argument(
        "--attribution", action="store_true",
        help="also separate BatchNorm fusion from the runtime change")
    args = ap.parse_args()

    model, md5 = load_checkpoint(args.checkpoint, ADR_28_CHECKPOINT_MD5)
    session = make_session(args.onnx)
    embedded = session.get_modelmeta().custom_metadata_map.get(MD5_KEY)
    if embedded != md5:
        raise RuntimeError(
            f"{args.onnx!r} was exported from checkpoint md5 {embedded}, "
            f"not {md5}; re-run export_onnx.py")

    rows = load_rows()
    inputs = load_inputs(rows)
    buckets = np.array([bucket_of(r) for r in rows])
    eager = torch_outputs(model, inputs)
    shipped = onnx_outputs(session, inputs)
    diff = np.abs(shipped - eager)
    report(diff, buckets)

    physical = diff.max(0)[:3] * (E_Y_SCALE, E_PSI_SCALE, KAPPA_SCALE)
    print(f"\nmax in physical units: e_y {physical[0]:.2e} m, "
          f"e_psi {physical[1]:.2e} rad, kappa {physical[2]:.2e} 1/m")
    flips = int(((shipped[:, 3] >= 0) != (eager[:, 3] >= 0)).sum())
    print(f"valid-flag flips at confidence 0.5: {flips}")

    if args.attribution:
        attribution(model, inputs, args.onnx, eager, shipped)

    passed = diff.max(0) <= TOLERANCE
    print(f"\n{'tolerance':30s} {_row(TOLERANCE)}")
    print(f"{'worst sample':30s} {_row(diff.max(0))}")
    print("PASS" if passed.all() else "FAIL")
    sys.exit(0 if passed.all() else 1)


if __name__ == "__main__":
    main()
