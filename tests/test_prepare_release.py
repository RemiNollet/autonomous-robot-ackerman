"""tools/prepare_release.py: release copies must not carry local paths."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

onnx = pytest.importorskip("onnx")

from onnx import TensorProto, helper  # noqa: E402

from tools.prepare_release import strip_node_metadata  # noqa: E402


def model_with_exporter_metadata():
    node = helper.make_node("Relu", ["x"], ["y"])
    entry = node.metadata_props.add()
    entry.key = "pkg.torch.onnx.stack_trace"
    entry.value = "/Users/someone/a.py"
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])])
    model = helper.make_model(graph)
    helper.set_model_props(model, {"checkpoint_md5": "abc"})
    return model


def test_node_metadata_is_removed_and_provenance_is_kept():
    model = model_with_exporter_metadata()
    assert b"/Users/" in model.SerializeToString()

    strip_node_metadata(model)

    assert b"/Users/" not in model.SerializeToString()
    assert {p.key: p.value for p in model.metadata_props} == {
        "checkpoint_md5": "abc"}
    onnx.checker.check_model(model)
