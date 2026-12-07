"""
Tests for perception/model/export_onnx.py (M4, ADR-28).

Structural only: the export runs, the graph is valid ONNX, ONNX Runtime
accepts it with the expected I/O contract, and the checkpoint md5 is
embedded. Output VALUES are deliberately not compared against PyTorch --
that is the separate numerical-equivalence task.

Uses a random-init LaneCNN saved to tmp_path, never the real (git-ignored)
checkpoint, same pattern as tests/test_perception_node.py. Skipped on any
machine without the ONNX stack (e.g. the VM has onnxruntime but not onnx --
export and validation are Mac-only, ADR-28).
"""

import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from perception.model.export_onnx import (  # noqa: E402
    INPUT_NAME, MD5_KEY, OPSET_VERSION, OUTPUT_NAME, export_onnx,
)
from perception.model.lane_cnn import LaneCNN  # noqa: E402


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """One export shared by the tests below: (ckpt_path, onnx_path, md5)."""
    root = tmp_path_factory.mktemp("export")
    ckpt_path = str(root / "test_checkpoint.pt")
    torch.manual_seed(0)
    torch.save({"state_dict": LaneCNN(width_mult=1.0).state_dict(),
                "width_mult": 1.0}, ckpt_path)
    onnx_path = str(root / "out" / "lane_cnn.onnx")
    md5 = export_onnx(ckpt_path, onnx_path, expected_md5=_md5(ckpt_path))
    return ckpt_path, onnx_path, md5


def test_export_produces_a_valid_onnx_graph(exported):
    _, onnx_path, _ = exported
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    default_domain = [
        o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]
    assert default_domain == [OPSET_VERSION]


def test_output_is_a_single_file_without_external_data(exported):
    _, onnx_path, _ = exported
    assert os.listdir(os.path.dirname(onnx_path)) == ["lane_cnn.onnx"]


def test_onnxruntime_loads_it_with_the_expected_io_contract(exported):
    _, onnx_path, _ = exported
    sess = ort.InferenceSession(
        onnx_path, providers=["CPUExecutionProvider"])
    inputs, outputs = sess.get_inputs(), sess.get_outputs()
    assert len(inputs) == 1 and len(outputs) == 1
    assert inputs[0].name == INPUT_NAME
    assert inputs[0].shape == [1, 3, 80, 160]
    assert inputs[0].type == "tensor(float)"
    assert outputs[0].name == OUTPUT_NAME
    assert outputs[0].shape == [1, 4]
    assert outputs[0].type == "tensor(float)"


def test_checkpoint_md5_is_embedded_and_matches(exported):
    ckpt_path, onnx_path, returned_md5 = exported
    props = {p.key: p.value for p in onnx.load(onnx_path).metadata_props}
    assert props[MD5_KEY] == _md5(ckpt_path) == returned_md5


def test_md5_mismatch_fails_loudly_and_writes_nothing(exported, tmp_path):
    ckpt_path, _, _ = exported
    out = tmp_path / "should_not_exist.onnx"
    with pytest.raises(RuntimeError, match="expected"):
        export_onnx(ckpt_path, str(out), expected_md5="0" * 32)
    assert not out.exists()
