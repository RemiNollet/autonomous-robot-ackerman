"""
PyTorch vs ONNX Runtime numerical equivalence on real data (M4, FR-14,
docs/decisions.md ADR-29).

Unlike tests/test_export_onnx.py (structure only, random weights), this
exports the REAL checkpoint and compares both backends on a deterministic
sample of data/dataset_v0 covering near-transition, away-from-transition
and off-lane poses. Checkpoint and dataset are git-ignored, so it skips
where they are absent; it also skips without the ONNX stack (ADR-28).

The full-dataset measurement behind the tolerance is
perception/model/verify_onnx_equivalence.py.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "carsim_bridge"))

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from carsim_bridge.perception_inference import load_model  # noqa: E402
from perception.model.dataset import LABELS_CSV  # noqa: E402
from perception.model.export_onnx import (  # noqa: E402
    CHECKPOINT_PATH, export_onnx,
)
from perception.model.verify_onnx_equivalence import (  # noqa: E402
    BUCKETS, OUTPUT_NAMES, TOLERANCE, bucket_of, load_inputs, load_rows,
    make_session, onnx_outputs, torch_outputs,
)

pytestmark = pytest.mark.skipif(
    not (os.path.exists(CHECKPOINT_PATH) and os.path.exists(LABELS_CSV)),
    reason="real checkpoint or dataset not present locally")

PER_BUCKET = 100


@pytest.fixture(scope="module")
def comparison(tmp_path_factory):
    """(bucket per sample, |ONNX - PyTorch| per sample and output). The
    PyTorch side uses perception_node's own loader."""
    path = str(tmp_path_factory.mktemp("onnx") / "lane_cnn.onnx")
    export_onnx(CHECKPOINT_PATH, path)  # md5-gated against ADR-28
    rows = load_rows(PER_BUCKET)
    inputs = load_inputs(rows)
    model = load_model(CHECKPOINT_PATH, torch.device("cpu"))
    diff = np.abs(
        onnx_outputs(make_session(path), inputs)
        - torch_outputs(model, inputs))
    return np.array([bucket_of(r) for r in rows]), diff


def test_sample_covers_every_bucket(comparison):
    buckets, _ = comparison
    for name in BUCKETS:
        assert (buckets == name).sum() == PER_BUCKET, name


@pytest.mark.parametrize("index,name", list(enumerate(OUTPUT_NAMES)))
def test_output_matches_pytorch_within_tolerance(comparison, index, name):
    buckets, diff = comparison
    worst = int(diff[:, index].argmax())
    assert diff[worst, index] <= TOLERANCE[index], (
        f"{name}: |ONNX - PyTorch| = {diff[worst, index]:.2e} on a "
        f"'{buckets[worst]}' sample, tolerance {TOLERANCE[index]:.1e}")
