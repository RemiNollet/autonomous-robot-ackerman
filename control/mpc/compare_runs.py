"""Compare chain_monitor.py logs of the same closed-loop run made with
different perception backends (M4, docs/decisions.md ADR-31).

RUN_DIR holds one sub-directory per arm, each with {arm}_log.npz and,
optionally, that run's perception.log and mpc.log. Tracking error is the
true e_y/e_psi from odometry; "perception error" is /lane_state against
that truth. "near"/"away" is ADR-18's split, applied to the logged track
position s.

--replay ARM re-renders the poses logged in that run and feeds the FP32
and INT8 ONNX models identical frames: the difference between the models
on poses the car actually visited, free of trajectory drift. Mac only
(mujoco, onnxruntime). Pass the scene the run was made with.

Usage:
    python3 control/mpc/compare_runs.py RUN_DIR
    python3 control/mpc/compare_runs.py RUN_DIR --replay torch_a \\
        --scene car_m3.xml
"""

import argparse
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from perception.dataset.track_definitions import (  # noqa: E402
    REFERENCE_TRACK,
)
from perception.model.analyze_adr18_retrain import (  # noqa: E402
    L_USABLE, dist_to_next_transition,
)
from perception.model.preprocess import preprocess  # noqa: E402

ONNX_DIR = "perception/model/onnx"
FP32_ONNX = f"{ONNX_DIR}/lane_cnn_width1.0_best.onnx"
INT8_ONNX = f"{ONNX_DIR}/lane_cnn_width1.0_best_int8.onnx"
WINDOW_S = 120.0
# name, log key of the truth, log key of the published value, unit factor
CHANNELS = (
    ("e_y mm", "lateral_error", "perception_lateral_error", 1000.0),
    ("e_psi deg", "heading_error", "perception_heading_error",
     180.0 / math.pi),
    ("curv 1/m", "kappa", "perception_kappa", 1.0),
)


def near_mask(s: np.ndarray) -> np.ndarray:
    return np.array([dist_to_next_transition(v) <= L_USABLE for v in s])


def laps_driven(s: np.ndarray) -> float:
    length = REFERENCE_TRACK.total_length
    steps = (np.diff(s) + length / 2) % length - length / 2
    return float(steps.sum() / length)


def summarize(log: dict) -> dict:
    """{row label: value} for one run."""
    ey = np.abs(log["lateral_error"]) * 1000.0
    epsi = np.degrees(np.abs(log["heading_error"]))
    near = near_mask(log["s"])
    out = {
        "messages": len(ey), "laps": laps_driven(log["s"]),
        "minutes": (log["t"][-1] - log["t"][0]) / 60.0,
    }
    for label, mask in (("all", slice(None)), ("near", near),
                        ("away", ~near)):
        part = ey[mask]
        out[f"|e_y| {label} mean mm"] = part.mean()
        out[f"|e_y| {label} rms mm"] = np.sqrt((part ** 2).mean())
        out[f"|e_y| {label} p99 mm"] = np.percentile(part, 99)
        out[f"|e_y| {label} max mm"] = part.max()
    out["|e_psi| mean deg"] = epsi.mean()
    out["|e_psi| max deg"] = epsi.max()
    window = ((log["t"] - log["t"][0]) // WINDOW_S).astype(int)
    rms = [np.sqrt((ey[window == w] ** 2).mean())
           for w in range(window.max()) if (window == w).sum() > 100]
    if rms:
        out["2-min e_y rms, lowest"] = min(rms)
        out["2-min e_y rms, highest"] = max(rms)
    for name, truth, pred, unit in CHANNELS:
        err = np.abs(log[pred] - log[truth]) * unit
        out[f"perception {name} MAE near"] = err[near].mean()
        out[f"perception {name} MAE away"] = err[~near].mean()
    out["invalid frames"] = int((~log["perception_valid"].astype(bool)).sum())
    return out


def node_logs(arm_dir: str) -> dict:
    """Solver totals, fallback count and timing from the node logs."""
    out = {}

    def read(name):
        path = os.path.join(arm_dir, name)
        if not os.path.exists(path):
            return ""
        with open(path) as f:
            return f.read()

    mpc, perception = read("mpc.log"), read("perception.log")
    totals = re.findall(r"(\d+) solves \((\d+) failures\)", mpc)
    if totals:
        out["mpc solves"], out["solve failures"] = map(int, totals[-1])
        out["fallback warnings"] = mpc.count("unhealthy")
    # mpc_node logs one window of solve times every 2 s.
    windows = np.array(re.findall(
        r"mean=([0-9.]+) p95=([0-9.]+) max=([0-9.]+)", mpc), dtype=float)
    if len(windows):
        out["mpc solve ms (mean of windows)"] = float(windows[:, 0].mean())
        out["mpc solve ms p95 (median window)"] = float(
            np.median(windows[:, 1]))
        out["mpc solve ms (max)"] = float(windows[:, 2].max())
    for stage in ("preprocess", "forward"):
        values = [float(v) for v in re.findall(
            rf"{stage} ([0-9.]+) ms \|", perception)]
        if values:
            out[f"{stage} ms (median)"] = float(np.median(values))
    return out


def load_log(run_dir: str, arm: str) -> dict:
    with np.load(os.path.join(run_dir, arm, f"{arm}_log.npz")) as data:
        return dict(data)


def report(run_dir: str, arms: list):
    results = {
        arm: {**summarize(load_log(run_dir, arm)),
              **node_logs(os.path.join(run_dir, arm))}
        for arm in arms}
    print(f"{'':30s}" + "".join(f"{a:>12s}" for a in arms))
    for key in next(iter(results.values())):
        cells = []
        for arm in arms:
            v = results[arm].get(key, float("nan"))
            if isinstance(v, int):
                cells.append(f"{v:12d}")
            else:
                cells.append(f"{v:12.4f}" if "curv" in key else f"{v:12.2f}")
        print(f"{key:30s}" + "".join(cells))


def render_poses(log: dict, scene: str) -> list:
    """Preprocessed network inputs for the logged poses."""
    import mujoco  # Mac only, so not imported for the plain report
    from PIL import Image

    model = mujoco.MjModel.from_xml_path(scene)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=240, width=320)
    qadr = model.jnt_qposadr[model.joint("root").id]
    inputs = []
    for x, y, yaw in zip(log["x"], log["y"], log["yaw"]):
        data.qpos[qadr:qadr + 7] = [
            x, y, 0.075, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="cam_front")
        inputs.append(preprocess(Image.fromarray(renderer.render()))[None])
    renderer.close()
    return inputs


def replay(log: dict, scene: str):
    import onnxruntime as ort  # not needed for the plain report

    inputs = render_poses(log, scene)
    scales = np.array([400.0, 0.5 * 180.0 / math.pi, 1.0 / 3.0])
    out = {}
    for name, path in (("FP32", FP32_ONNX), ("INT8", INT8_ONNX)):
        session = ort.InferenceSession(
            path, providers=["CPUExecutionProvider"])
        raw = np.array(
            [session.run(None, {"input": x})[0][0] for x in inputs])
        out[name] = (raw[:, :3] * scales, raw[:, 3] >= 0.0)
    truth = np.stack(
        [log[key] * unit for _, key, _, unit in CHANNELS], axis=1)
    near = near_mask(log["s"])
    print(f"\nreplay of {len(inputs)} logged poses, identical frames")
    logged = np.stack(
        [log[key] * unit for _, _, key, unit in CHANNELS], axis=1)
    for name, (pred, _) in out.items():
        gap = np.median(np.abs(pred - logged), axis=0)
        print(f"  fidelity: replayed {name} vs what the node published, "
              f"median |diff| e_y {gap[0]:.2f} mm, e_psi {gap[1]:.3f} deg, "
              f"curvature {gap[2]:.4f} 1/m")
    flips = int((out["FP32"][1] != out["INT8"][1]).sum())
    print(f"  valid-flag disagreements: {flips}")
    for label, mask in (("near", near), ("away", ~near)):
        diff = (out["INT8"][0] - out["FP32"][0])[mask]
        for i, (name, *_) in enumerate(CHANNELS):
            a = np.abs(diff[:, i])
            mae = [np.abs(out[m][0] - truth)[mask, i].mean()
                   for m in ("FP32", "INT8")]
            print(f"  {label} {name:10s} |INT8-FP32| mean {a.mean():.4f} "
                  f"p99 {np.percentile(a, 99):.4f} max {a.max():.4f} | "
                  f"signed mean {diff[:, i].mean():+.4f} | MAE vs truth "
                  f"FP32 {mae[0]:.4f} INT8 {mae[1]:.4f}")
        big = int((np.abs(diff[:, 0]) > 20.0).sum())
        print(f"  {label} frames with |INT8-FP32| e_y > 20 mm: {big} of "
              f"{len(diff)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument(
        "--arms", nargs="+", help="column order (default: all found)")
    ap.add_argument("--replay", metavar="ARM")
    ap.add_argument("--scene", default="sim/models/car.xml")
    args = ap.parse_args()

    if args.replay:
        replay(load_log(args.run_dir, args.replay), args.scene)
        return
    arms = args.arms or sorted(
        d for d in os.listdir(args.run_dir)
        if os.path.isfile(os.path.join(args.run_dir, d, f"{d}_log.npz")))
    report(args.run_dir, arms)


if __name__ == "__main__":
    main()
