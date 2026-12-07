"""Static post-training quantization of the exported LaneCNN to INT8
(M4, FR-15, docs/decisions.md ADR-30).

onnxruntime quantize_static(), QDQ format, per-channel weights. The last
layer stays in float: its single output tensor holds both the regression
values (about +-1) and the confidence logit (about -9 to +19), so one INT8
scale for it would quantize e_y in steps of several centimetres.
Calibration images come from the train split only, go through the same
preprocessing as training and ADR-29's equivalence check, and are
stratified like the track itself: off-lane at its dataset share, valid
poses split near/away from a curvature transition in the loop's
proportion (ADR-18).

partition() fixes which images may be used for what:
  pool    train images calibration may draw from, never evaluated on
  select  val split + a held-back quarter of the train "away" poses, for
          choosing calibration size and method
  report  test split + another held-back quarter of the train "away"
          poses, for the final FP32 vs INT8 numbers
The held-back quarters exist because val and test contain no
away-from-transition pose at all (ADR-9's split). Calibration never sees
them, but the FP32 model did, during training.

Usage:
    python3 perception/model/export_onnx.py     # FP32 .onnx first
    python3 perception/model/quantize_onnx.py
"""

import argparse
import collections
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from perception.dataset.track_definitions import (  # noqa: E402
    REFERENCE_TRACK,
)
from perception.model.analyze_adr18_retrain import L_USABLE  # noqa: E402
from perception.model.export_onnx import (  # noqa: E402
    ADR_28_CHECKPOINT_MD5, INPUT_NAME, MD5_KEY, ONNX_PATH,
)
from perception.model.verify_onnx_equivalence import (  # noqa: E402
    bucket_of, load_inputs, load_rows, make_session,
)

INT8_PATH = "perception/model/onnx/lane_cnn_width1.0_best_int8.onnx"
CALIBRATE_METHOD = CalibrationMethod.Percentile
PERCENTILE = 99.999  # ORT's default, pinned (best of 99.9 to 100)
ACTIVATION_TYPE = QuantType.QInt8
CALIBRATION_SIZE = 500
CALIBRATION_SEED = 0
PARTITION_SEED = 0
OFF_LANE_SHARE = 0.10  # dataset_v0's own off-lane share
NEAR_SHARE_OF_VALID = (
    len(REFERENCE_TRACK.starts) * L_USABLE / REFERENCE_TRACK.total_length)


def _pose_id(row: dict) -> str:
    """A render and its mirror twin share one id."""
    return row["source_filename"] or row["filename"]


def partition(rows: list) -> dict:
    """{"pool", "select", "report"}: disjoint, and together all rows."""
    away = sorted({
        _pose_id(r) for r in rows
        if r["split"] == "train" and bucket_of(r) == "away"})
    order = np.random.default_rng(PARTITION_SEED).permutation(len(away))
    quarter = len(away) // 4
    held = {away[i]: "select" for i in order[:quarter]}
    held.update({away[i]: "report" for i in order[quarter:2 * quarter]})

    parts = {"pool": [], "select": [], "report": []}
    by_split = {"val": "select", "test": "report"}
    for r in rows:
        name = by_split.get(r["split"]) or held.get(_pose_id(r), "pool")
        parts[name].append(r)
    return parts


def target_counts(size: int) -> dict:
    invalid = round(size * OFF_LANE_SHARE)
    near = round((size - invalid) * NEAR_SHARE_OF_VALID)
    return {"near": near, "away": size - invalid - near, "invalid": invalid}


def calibration_rows(pool: list, size: int, seed: int) -> list:
    """Stratified draw from the pool. For one seed, a smaller size is a
    subset of a larger one."""
    rng = np.random.default_rng(seed)
    picked = []
    for name, count in target_counts(size).items():
        group = [r for r in pool if bucket_of(r) == name]
        if count > len(group):
            raise ValueError(
                f"size {size} needs {count} '{name}' images, the pool has "
                f"{len(group)}")
        picked += [group[i] for i in rng.permutation(len(group))[:count]]
    return picked


def output_node_name(model_path: str) -> str:
    """Name of the node producing the graph output (LaneCNN's fc2)."""
    graph = onnx.load(model_path).graph
    output = graph.output[0].name
    return next(n.name for n in graph.node if output in n.output)


class CalibrationReader(CalibrationDataReader):
    """Feeds preprocessed (1, 3, H, W) arrays, one at a time."""

    def __init__(self, inputs: list):
        self._feeds = iter([{INPUT_NAME: x} for x in inputs])

    def get_next(self):
        return next(self._feeds, None)


def quantize(
        fp32_path: str, int8_path: str, inputs: list,
        method=CALIBRATE_METHOD, activation_type=ACTIVATION_TYPE,
        quantize_output_layer: bool = False, metadata: dict = None):
    """Writes the INT8 model. The FP32 file's metadata is carried over,
    `metadata` is added to it. quantize_output_layer=True quantizes every
    layer, kept only to measure what that costs."""
    os.makedirs(os.path.dirname(int8_path) or ".", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prepared = os.path.join(tmp, "prepared.onnx")
        quant_pre_process(fp32_path, prepared)
        excluded = (
            [] if quantize_output_layer else [output_node_name(prepared)])
        extra = {}
        if method == CalibrationMethod.Percentile:
            extra["CalibPercentile"] = PERCENTILE
        # ORT prints one line per histogram pass; keep the report readable.
        with contextlib.redirect_stdout(io.StringIO()):
            quantize_static(
                prepared, int8_path, CalibrationReader(inputs),
                quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=activation_type,
                weight_type=QuantType.QInt8, calibrate_method=method,
                nodes_to_exclude=excluded, extra_options=extra)
    model = onnx.load(int8_path)
    for key, value in (metadata or {}).items():
        model.metadata_props.add(key=key, value=str(value))
    onnx.save(model, int8_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fp32", default=ONNX_PATH)
    ap.add_argument("--output", default=INT8_PATH)
    ap.add_argument("--size", type=int, default=CALIBRATION_SIZE)
    ap.add_argument("--seed", type=int, default=CALIBRATION_SEED)
    args = ap.parse_args()

    meta = make_session(args.fp32).get_modelmeta().custom_metadata_map
    if meta.get(MD5_KEY) != ADR_28_CHECKPOINT_MD5:
        raise RuntimeError(
            f"{args.fp32!r} was exported from checkpoint md5 "
            f"{meta.get(MD5_KEY)}, expected {ADR_28_CHECKPOINT_MD5}")

    rows = calibration_rows(
        partition(load_rows())["pool"], args.size, args.seed)
    quantize(
        args.fp32, args.output, load_inputs(rows),
        metadata={
            "calibration_size": args.size, "calibration_seed": args.seed,
            "calibration_method": CALIBRATE_METHOD.name,
            "calibration_percentile": PERCENTILE,
            "activation_type": ACTIVATION_TYPE.name,
            "float_layers": "output"})

    print(f"calibration: {len(rows)} images, splits "
          f"{dict(collections.Counter(r['split'] for r in rows))}, buckets "
          f"{dict(collections.Counter(bucket_of(r) for r in rows))}")
    print(f"wrote {args.output} ({os.path.getsize(args.output)} bytes, "
          f"FP32 {os.path.getsize(args.fp32)} bytes)")


if __name__ == "__main__":
    main()
