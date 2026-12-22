"""
Tests for carsim_bridge/perception_inference.py -- the rclpy-independent
half of perception_node.py. See that module's docstring for why the split
exists: this project's ROS2 stack only runs in the VM (docs/decisions.md
ADR-1), so keeping the model/preprocessing logic free of an rclpy
dependency is what makes it testable here, on any machine, rather than only
where a full ROS2 graph is buildable. Node-level tests (construction,
publishing) are in tests/test_perception_node.py and are VM-only.
"""

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image as PILImage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# carsim_bridge is a nested ament_python package, so importing
# carsim_bridge.X also needs its outer directory on sys.path.
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "carsim_bridge"))

torch = pytest.importorskip("torch")

from carsim_bridge import protocol as P  # noqa: E402
from carsim_bridge.perception_inference import (  # noqa: E402
    distribution_stats, load_model, load_onnx_model, ros_image_to_pil,
    run_inference,
)
from perception.model.export_onnx import export_onnx  # noqa: E402
from perception.model.lane_cnn import LaneCNN  # noqa: E402
from perception.model.preprocess import preprocess  # noqa: E402

SAMPLE_IMAGE = os.path.join(
    os.path.dirname(__file__), "..", "data", "dataset_v0",
    "images", "img_00000.png")


def _make_test_image():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    return PILImage.fromarray(arr, mode="RGB")


def test_ros_image_to_pil_roundtrips_pixels():
    img = _make_test_image()
    raw = np.asarray(img, dtype=np.uint8).tobytes()
    recovered = ros_image_to_pil(
        width=320, height=240, encoding="rgb8", data=raw)
    assert np.array_equal(np.asarray(img), np.asarray(recovered))


def test_ros_image_to_pil_rejects_wrong_encoding():
    with pytest.raises(ValueError):
        ros_image_to_pil(width=320, height=240, encoding="bgr8",
                         data=b"\x00" * (320 * 240 * 3))


def test_preprocessing_is_byte_for_byte_identical_to_training_path():
    """The specific guarantee the task requires: an image that goes through
    the node's ROS-message-decoding path and then preprocess.preprocess()
    must produce EXACTLY the same array as loading the same pixels directly
    through the training dataset's path -- not close, not correlated,
    identical, since this is what makes the crop/resize/standardization
    genuinely shared code rather than two implementations that happen to
    agree on today's test image."""
    img = _make_test_image()
    direct = preprocess(img)

    raw_bytes = np.asarray(img, dtype=np.uint8).tobytes()
    via_node = preprocess(ros_image_to_pil(
        width=320, height=240, encoding="rgb8", data=raw_bytes))

    assert np.array_equal(direct, via_node)


@pytest.mark.skipif(not os.path.exists(SAMPLE_IMAGE),
                    reason="dataset not generated locally")
def test_preprocessing_matches_on_a_real_dataset_image():
    img = PILImage.open(SAMPLE_IMAGE)
    direct = preprocess(img)
    raw_bytes = np.asarray(img.convert("RGB"), dtype=np.uint8).tobytes()
    via_node = preprocess(ros_image_to_pil(
        width=img.width, height=img.height,
        encoding="rgb8", data=raw_bytes))
    assert np.array_equal(direct, via_node)


def test_wire_protocol_roundtrip_is_byte_for_byte_identical_to_direct_load():
    """The two tests above build BOTH branches from the same already-opened
    PIL object -- 'raw bytes' there is really 'this object's own pixels,
    re-serialized', so a PNG-decode quirk affecting both equally would stay
    invisible. This drives the actual carsim_bridge/protocol.py wire
    functions end to end -- the exact JSON-header-plus-raw-buffer encode/
    decode sim_server.py and bridge_node.py use in production, not a
    hand-rolled equivalent -- so the two branches share no in-memory state:
    only a numpy array goes in on one side, only bytes come out the other."""
    img = _make_test_image()
    direct = preprocess(img)

    arr = np.asarray(img, dtype=np.uint8)
    frames = P.encode_state(seq=0, t_sim=0.0, pose=(0.0, 0.0, 0.0),
                            twist=(0.0, 0.0, 0.0), img=arr)
    header, payload = P.decode_state(frames)
    via_wire = preprocess(ros_image_to_pil(
        width=header["img"]["w"], height=header["img"]["h"],
        encoding=header["img"]["encoding"], data=payload))

    assert np.array_equal(direct, via_wire)


@pytest.mark.skipif(not os.path.exists(SAMPLE_IMAGE),
                    reason="dataset not generated locally")
def test_wire_protocol_roundtrip_matches_a_real_dataset_image():
    """Same independence guarantee as the synthetic version above, on an
    actual rendered dataset PNG -- two separate PILImage.open calls, so
    the 'direct' and 'via_wire' branches don't even share the decoded PNG
    object, only the file path."""
    direct = preprocess(PILImage.open(SAMPLE_IMAGE).convert("RGB"))

    arr = np.asarray(
        PILImage.open(SAMPLE_IMAGE).convert("RGB"), dtype=np.uint8)
    frames = P.encode_state(seq=0, t_sim=0.0, pose=(0.0, 0.0, 0.0),
                            twist=(0.0, 0.0, 0.0), img=arr)
    header, payload = P.decode_state(frames)
    via_wire = preprocess(ros_image_to_pil(
        width=header["img"]["w"], height=header["img"]["h"],
        encoding=header["img"]["encoding"], data=payload))

    assert np.array_equal(direct, via_wire)


def test_run_inference_shapes_and_finiteness():
    """Doesn't need a trained checkpoint -- a freshly-initialized model is
    enough to check run_inference's contract: four finite floats out
    (e_y, e_psi, kappa, confidence -- kappa returned since ADR-23, no
    longer hidden behind a 0.0 placeholder now that ADR-18 gives it a
    real trained target), confidence in [0, 1] (kappa has no such bound
    on a randomly-initialized model, so it's checked for finiteness only,
    not range), and that it returns separate preprocess/forward timings
    (both >= 0) rather than a single combined number."""
    torch.manual_seed(0)
    model = LaneCNN(width_mult=1.0)
    model.eval()
    img = _make_test_image()

    e_y, e_psi, kappa, confidence, t_pre, t_fwd = run_inference(
        model, img, torch.device("cpu"))

    assert all(np.isfinite(v) for v in (e_y, e_psi, kappa, confidence))
    assert 0.0 <= confidence <= 1.0
    assert t_pre >= 0.0 and t_fwd >= 0.0


def test_load_model_raises_on_a_nonexistent_checkpoint_path():
    """The safety property Part 4 requires: a perception node without its
    trained weights must refuse to start, not silently construct a
    randomly-initialised model and publish /lane_state from it. Uses a
    path that is guaranteed not to exist rather than a tmp_path fixture,
    since the whole point is that load_model must reject it before ever
    touching torch.load()."""
    with pytest.raises(FileNotFoundError):
        load_model(
            "/definitely/does/not/exist/lane_cnn.pt", torch.device("cpu"))


def test_distribution_stats_empty_is_none():
    assert distribution_stats([]) is None


def test_distribution_stats_matches_hand_computed_values():
    # 1..100 ms in seconds: mean 50.5, p50 (numpy linear interp, 50th
    # percentile of 1..100) 50.5, p95 95.05, max 100, std = pstdev(1..100).
    samples_s = [i / 1000.0 for i in range(1, 101)]
    stats = distribution_stats(samples_s, scale=1000.0)

    assert stats["n"] == 100
    assert stats["mean"] == pytest.approx(50.5)
    assert stats["p50"] == pytest.approx(50.5)
    assert stats["p95"] == pytest.approx(95.05)
    assert stats["max"] == pytest.approx(100.0)
    assert stats["std"] == pytest.approx(np.std(np.arange(1, 101)))


def test_onnx_backend_gives_the_torch_answer_through_the_same_path(tmp_path):
    """ADR-31's opt-in backend must differ from the default only in the
    forward pass: same run_inference(), same preprocessing, same output
    handling. Checked with a random-init network exported to ONNX."""
    for name in ("onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(name)
    ckpt = str(tmp_path / "ckpt.pt")
    torch.manual_seed(0)
    torch.save({"state_dict": LaneCNN(width_mult=1.0).state_dict(),
                "width_mult": 1.0}, ckpt)
    with open(ckpt, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    onnx_path = str(tmp_path / "model.onnx")
    export_onnx(ckpt, onnx_path, expected_md5=md5)

    img = _make_test_image()
    device = torch.device("cpu")
    reference = run_inference(load_model(ckpt, device), img, device)[:4]
    other = run_inference(load_onnx_model(onnx_path), img, device)[:4]

    assert other == pytest.approx(reference, abs=1e-5)


def test_load_onnx_model_raises_on_a_missing_file():
    with pytest.raises(FileNotFoundError):
        load_onnx_model("/definitely/does/not/exist/model.onnx")


def test_default_backend_does_not_load_onnxruntime():
    """The default node must start exactly as before ADR-31, including on a
    machine without ONNX Runtime. Needs a fresh interpreter: other tests in
    this run have already imported it."""
    root = os.path.join(os.path.dirname(__file__), "..")
    code = (
        "import sys; sys.path[:0] = [sys.argv[1], sys.argv[1] + "
        "'/carsim_bridge']; import carsim_bridge.perception_inference; "
        "assert 'onnxruntime' not in sys.modules")
    subprocess.run([sys.executable, "-c", code, root], check=True)
