"""
Tests for perception/model/quantize_onnx.py and the evaluation adapter in
benchmark_int8.py (M4, ADR-30).

Two kinds: the data discipline behind the benchmark (calibration never
touches an evaluated image), which needs the git-ignored labels.csv; and
the structure of the quantized model, on a random-init checkpoint. INT8
accuracy is measured by benchmark_int8.py, not asserted here. Skipped
without the ONNX stack (Mac-only, ADR-28).
"""

import collections
import hashlib
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from perception.model.benchmark_int8 import OnnxLaneModel  # noqa: E402
from perception.model.dataset import IMG_DIR, LABELS_CSV  # noqa: E402
from perception.model.export_onnx import (  # noqa: E402
    INPUT_NAME, MD5_KEY, export_onnx,
)
from perception.model.lane_cnn import LaneCNN  # noqa: E402
from perception.model.preprocess import preprocess  # noqa: E402
from perception.model.quantize_onnx import (  # noqa: E402
    NEAR_SHARE_OF_VALID, CalibrationReader, calibration_rows, partition,
    quantize, target_counts,
)
from perception.model.verify_onnx_equivalence import (  # noqa: E402
    bucket_of, load_inputs, load_rows,
)

needs_dataset = pytest.mark.skipif(
    not os.path.exists(LABELS_CSV), reason="dataset not generated locally")


def _names(rows):
    return {r["filename"] for r in rows}


def _poses(rows):
    return {r["source_filename"] or r["filename"] for r in rows}


@pytest.fixture(scope="module")
def parts():
    return partition(load_rows())


@needs_dataset
def test_partition_is_disjoint_and_complete(parts):
    names = [_names(parts[k]) for k in ("pool", "select", "report")]
    assert sum(len(n) for n in names) == len(load_rows())
    assert len(set().union(*names)) == len(load_rows())


@needs_dataset
def test_calibration_can_never_see_an_evaluated_pose(parts):
    """Pose level, not file level: a mirror twin is the same scene."""
    assert {r["split"] for r in parts["pool"]} == {"train"}
    for name in ("select", "report"):
        assert not _poses(parts["pool"]) & _poses(parts[name])
    assert not _poses(parts["select"]) & _poses(parts["report"])
    assert "test" not in {r["split"] for r in parts["select"]}
    assert "val" not in {r["split"] for r in parts["report"]}


@needs_dataset
def test_calibration_set_is_train_only_with_the_loop_composition(parts):
    rows = calibration_rows(parts["pool"], 500, seed=0)
    assert {r["split"] for r in rows} == {"train"}
    assert _names(rows) <= _names(parts["pool"])
    counts = collections.Counter(bucket_of(r) for r in rows)
    assert counts == target_counts(500)
    valid = counts["near"] + counts["away"]
    assert abs(counts["near"] / valid - NEAR_SHARE_OF_VALID) < 0.005


@needs_dataset
def test_calibration_subsets_are_nested_for_one_seed(parts):
    small = calibration_rows(parts["pool"], 100, seed=3)
    large = calibration_rows(parts["pool"], 500, seed=3)
    assert _names(small) < _names(large)


@needs_dataset
def test_reader_feeds_exactly_the_shared_preprocessing(parts):
    rows = calibration_rows(parts["pool"], 20, seed=0)[:3]
    reader = CalibrationReader(load_inputs(rows))
    for row in rows:
        image = Image.open(os.path.join(IMG_DIR, row["filename"]))
        feed = reader.get_next()[INPUT_NAME]
        assert np.array_equal(feed, preprocess(image)[None])
    assert reader.get_next() is None


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """(fp32, int8, int8 with every layer) from a random-init network."""
    root = tmp_path_factory.mktemp("quant")
    ckpt = str(root / "ckpt.pt")
    torch.manual_seed(0)
    torch.save({"state_dict": LaneCNN(width_mult=1.0).state_dict(),
                "width_mult": 1.0}, ckpt)
    with open(ckpt, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    paths = [str(root / n) for n in ("fp32.onnx", "int8.onnx", "all.onnx")]
    export_onnx(ckpt, paths[0], expected_md5=md5)
    rng = np.random.default_rng(0)
    inputs = [
        rng.standard_normal((1, 3, 80, 160)).astype(np.float32)
        for _ in range(8)]
    quantize(paths[0], paths[1], inputs, metadata={"calibration_size": 8})
    quantize(paths[0], paths[2], inputs, quantize_output_layer=True)
    return paths


def _output_layer_is_quantized(path):
    graph = onnx.load(path).graph
    output = graph.output[0].name
    last = next(n for n in graph.node if output in n.output)
    return last.op_type == "DequantizeLinear"


def test_int8_is_qdq_with_per_channel_weights(models):
    graph = onnx.load(models[1]).graph
    ops = collections.Counter(n.op_type for n in graph.node)
    assert ops["QuantizeLinear"] > 0 and ops["DequantizeLinear"] > 0
    init = {i.name: i for i in graph.initializer}
    channels = [
        list(init[n.input[1]].dims) for n in graph.node
        if n.op_type == "DequantizeLinear" and n.input[0] in init
        and init[n.input[0]].data_type == onnx.TensorProto.INT8]
    assert channels and all(d and d[0] > 1 for d in channels), channels


def test_output_layer_stays_float_by_default(models):
    """One INT8 scale shared by regression values and the confidence logit
    would quantize e_y in centimetre steps (ADR-30)."""
    assert not _output_layer_is_quantized(models[1])
    assert _output_layer_is_quantized(models[2])


def test_int8_keeps_the_io_contract_and_provenance(models):
    sessions = [
        ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        for p in models[:2]]
    shapes = [
        [(v.name, v.shape, v.type)
         for v in s.get_inputs() + s.get_outputs()]
        for s in sessions]
    assert shapes[0] == shapes[1]
    meta = [s.get_modelmeta().custom_metadata_map for s in sessions]
    assert meta[1][MD5_KEY] == meta[0][MD5_KEY]
    assert meta[1]["calibration_size"] == "8"


def test_evaluation_adapter_preserves_batch_order(models):
    """benchmark_int8 runs M2's batched evaluator on a batch-1 graph."""
    batch = torch.randn(3, 3, 80, 160, generator=torch.Generator())
    out, _ = OnnxLaneModel(models[0])(batch)
    session = ort.InferenceSession(
        models[0], providers=["CPUExecutionProvider"])
    expected = [
        session.run(None, {INPUT_NAME: x[None].numpy()})[0][0] for x in batch]
    assert np.array_equal(out.numpy(), np.stack(expected))
