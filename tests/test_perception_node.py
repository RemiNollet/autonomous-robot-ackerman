"""
Tests for carsim_bridge/perception_node.py -- the rclpy Node wrapper.

This machine has no rclpy (ROS2 runs only in the VM -- docs/decisions.md
ADR-1): the whole module is skipped here via pytest.importorskip and runs
in the VM instead. Node/preprocessing-independent tests (that don't need a
live ROS2 graph) are in tests/test_perception_inference.py and DO run here
-- importorskip at module level skips the entire file, so anything that
should run on this machine cannot share a file with these.
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# carsim_bridge is a nested ament_python package, so importing
# carsim_bridge.X also needs its outer directory on sys.path.
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "carsim_bridge"))

torch = pytest.importorskip("torch")
rclpy = pytest.importorskip("rclpy")
pytest.importorskip("carsim_msgs.msg")

from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

import carsim_bridge.perception_node as pn  # noqa: E402
from perception.model.lane_cnn import LaneCNN  # noqa: E402

INT8_MODEL = os.path.join(
    os.path.dirname(__file__), "..", "perception", "model", "onnx",
    "lane_cnn_width1.0_best_int8.onnx")


@pytest.fixture
def tmp_checkpoint(tmp_path):
    """A random (untrained) checkpoint, matching train.py's save_checkpoint
    format -- node construction shouldn't require a real trained model."""
    model = LaneCNN(width_mult=1.0)
    path = tmp_path / "test_checkpoint.pt"
    torch.save({"state_dict": model.state_dict(), "width_mult": 1.0}, path)
    return str(path)


@pytest.fixture(autouse=True)
def ros_context():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def test_node_constructs_without_a_live_graph(tmp_checkpoint):
    """No publisher/subscriber on the other end, no rclpy.spin() -- just
    construction, matching the task's 'constructs without a live graph'."""
    node = pn.PerceptionNode(parameter_overrides=[
        Parameter('checkpoint_path', value=tmp_checkpoint),
        Parameter('device', value='cpu'),
    ])
    try:
        assert node.get_name() == 'perception_node'
        assert node.model is not None
    finally:
        node.destroy_node()


def test_publishes_lane_state_with_propagated_stamp_from_synthetic_image(
        tmp_checkpoint):
    node = pn.PerceptionNode(parameter_overrides=[
        Parameter('checkpoint_path', value=tmp_checkpoint),
        Parameter('device', value='cpu'),
    ])
    try:
        published = []
        node.pub.publish = published.append  # capture, no live graph

        rng = np.random.default_rng(1)
        img_arr = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        msg = Image()
        msg.header.stamp.sec = 123
        msg.header.stamp.nanosec = 456789
        msg.header.frame_id = 'base_link'
        msg.height, msg.width = 240, 320
        msg.encoding = 'rgb8'
        msg.is_bigendian = 0
        msg.step = 320 * 3
        msg.data = img_arr.tobytes()

        node.on_image(msg)

        assert len(published) == 1
        out = published[0]
        # Propagated, not re-stamped: must equal the SOURCE image's stamp
        # exactly, not "close to now" -- the M1 contract's whole point.
        assert out.header.stamp.sec == 123
        assert out.header.stamp.nanosec == 456789
        assert out.header.frame_id == 'base_link'
        # ADR-23: curvature is now the model's real (denormalized) output,
        # not a hardcoded 0.0 -- this fixture is a randomly-initialized,
        # untrained checkpoint (see tmp_checkpoint above), so there's no
        # specific value to assert, only that it's a real finite float
        # flowing through, same standard as the confidence check below.
        assert math.isfinite(out.curvature)
        assert 0.0 <= out.confidence <= 1.0
        assert out.valid == (out.confidence >= node.confidence_threshold)
    finally:
        node.destroy_node()


def test_stats_report_fires_after_window_and_resets_buffers(
        tmp_checkpoint, tmp_path):
    """Regression test for a real pitfall: get_clock().now() and
    Time.from_msg(msg.header.stamp) don't share a clock_type by default, and
    subtracting two rclpy Time objects directly raises when they don't
    match. stamp is set via the node's own wall clock here -- NOT
    bridge_node.py's real sim-clock-relative stamp (ADR-13), which has its
    own dedicated regression test below -- this one only needs SOME
    clock_type-correct stamp to exercise the age-at-publish code path and
    confirm the stats report/reset machinery around it."""
    stats_path = tmp_path / "stats.md"
    node = pn.PerceptionNode(parameter_overrides=[
        Parameter('checkpoint_path', value=tmp_checkpoint),
        Parameter('device', value='cpu'),
        Parameter('stats_window_frames', value=5),
        Parameter('stats_output_path', value=str(stats_path)),
    ])
    try:
        node.pub.publish = lambda msg: None

        rng = np.random.default_rng(2)
        for _ in range(5):
            img_arr = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
            msg = Image()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.header.frame_id = 'base_link'
            msg.height, msg.width = 240, 320
            msg.encoding = 'rgb8'
            msg.is_bigendian = 0
            msg.step = 320 * 3
            msg.data = img_arr.tobytes()
            node.on_image(msg)

        # _report_distribution() now runs on a background thread (spawned
        # by _spawn_distribution_report()) so on_image() itself never
        # blocks on it -- join here to make the file/log assertions below
        # deterministic instead of racing that thread.
        node._report_thread.join(timeout=5.0)

        assert stats_path.exists()
        content = stats_path.read_text()
        assert 'preprocess' in content
        assert 'publish interval' in content
        assert 'age at publish' in content

        # Window reset after the report -- next frame starts a fresh window,
        # not an ever-growing list.
        assert node._t_pre_samples == []
        assert node._age_samples == []
    finally:
        node.destroy_node()


def test_age_calibration_handles_sim_clock_vs_wall_clock_offset(
        tmp_checkpoint):
    """header.stamp is t_sim (sim-clock-relative, small numbers -- ADR-13),
    NOT wall-clock epoch time; self.get_clock().now() IS wall-clock epoch
    (no node in this graph sets use_sim_time). Directly subtracting them --
    what this node's age telemetry used to do -- gives an astronomically
    large "age" instead of a millisecond-scale one; this was silently live
    from ADR-13 until ADR-25 ported mpc_node.py's calibration
    (tests/test_mpc_node.py's test_age_calibration_handles_sim_clock_vs_
    wall_clock_offset, this test's template) back into this node. Confirm
    the shared AgeCalibrator corrects for it here too, not just that
    on_image runs."""
    node = pn.PerceptionNode(parameter_overrides=[
        Parameter('checkpoint_path', value=tmp_checkpoint),
        Parameter('device', value='cpu'),
    ])
    try:
        node.pub.publish = lambda msg: None

        def make_image(sec, nanosec):
            rng = np.random.default_rng(3)
            img_arr = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
            msg = Image()
            msg.header.stamp.sec = sec
            msg.header.stamp.nanosec = nanosec
            msg.header.frame_id = 'base_link'
            msg.height, msg.width = 240, 320
            msg.encoding = 'rgb8'
            msg.is_bigendian = 0
            msg.step = 320 * 3
            msg.data = img_arr.tobytes()
            return msg

        # sec=5: a plausible t_sim value, nowhere near wall-clock epoch
        # time (north of 1.7 billion) -- exactly the mismatch ADR-13
        # introduced between header.stamp and self.get_clock().now().
        node.on_image(make_image(sec=5, nanosec=0))
        node.on_image(make_image(sec=5, nanosec=0))

        assert len(node._age_samples) == 2
        # First observation calibrates the offset -- always reads as
        # age=0 by construction (the module's own documented cold-start
        # artifact), not "wrong", just the first sample defining the
        # baseline.
        assert node._age_samples[0] == pytest.approx(0.0, abs=1e-3)
        # A later call against the same stamp must not explode into a
        # multi-decade number just because sec=5 is nowhere near actual
        # epoch time -- it should stay a small, sane age.
        assert 0.0 <= node._age_samples[1] < 1.0
    finally:
        node.destroy_node()


def test_default_backend_is_the_torch_model(tmp_checkpoint):
    node = pn.PerceptionNode(parameter_overrides=[
        Parameter('checkpoint_path', value=tmp_checkpoint),
    ])
    try:
        assert node.get_parameter('backend').value == 'torch'
        assert isinstance(node.model, LaneCNN)
    finally:
        node.destroy_node()


@pytest.mark.parametrize('overrides,error', [
    ({'backend': 'tensorrt'}, ValueError),
    ({'backend': 'onnx'}, FileNotFoundError),
])
def test_bad_backend_choice_refuses_to_start(
        tmp_checkpoint, overrides, error):
    """Never fall back silently: an unknown backend, or onnx without a
    model path, must stop the node."""
    params = {'checkpoint_path': tmp_checkpoint, **overrides}
    with pytest.raises(error):
        pn.PerceptionNode(parameter_overrides=[
            Parameter(k, value=v) for k, v in params.items()])


@pytest.mark.skipif(not os.path.exists(INT8_MODEL),
                    reason="INT8 model not deployed on this machine")
def test_onnx_backend_publishes_lane_state():
    node = pn.PerceptionNode(parameter_overrides=[
        Parameter('backend', value='onnx'),
        Parameter('onnx_path', value=INT8_MODEL),
    ])
    try:
        published = []
        node.pub.publish = published.append  # capture, no live graph
        rng = np.random.default_rng(1)
        msg = Image()
        msg.height, msg.width = 240, 320
        msg.encoding, msg.step = 'rgb8', 320 * 3
        msg.data = rng.integers(
            0, 256, size=(240, 320, 3), dtype=np.uint8).tobytes()
        node.on_image(msg)

        assert len(published) == 1
        out = published[0]
        assert all(math.isfinite(v) for v in (
            out.lateral_error, out.heading_error, out.curvature))
        assert 0.0 <= out.confidence <= 1.0
    finally:
        node.destroy_node()
