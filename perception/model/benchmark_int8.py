"""FP32 vs INT8 benchmark of the exported LaneCNN (M4, FR-16,
docs/decisions.md ADR-30).

Accuracy is measured against ground truth with M2's own code:
physical_metrics() for e_y, e_psi and confidence, and ADR-18's mae() for
curvature. Latency is single-frame ONNX Runtime inference, preprocessing
excluded, on whatever machine runs this -- numbers from an Apple Silicon
Mac are not Raspberry Pi 5 numbers.

Usage (after export_onnx.py and quantize_onnx.py):
    python3 perception/model/benchmark_int8.py                # all three
    python3 perception/model/benchmark_int8.py --convergence  # the sweep
                                                              # behind the
                                                              # calibration
"""

import argparse
import os
import platform
import sys
import tempfile
import time

import numpy as np
import torch
from onnxruntime.quantization import CalibrationMethod, QuantType
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from perception.model.analyze_adr18_retrain import mae  # noqa: E402
from perception.model.dataset import LaneDataset  # noqa: E402
from perception.model.export_onnx import INPUT_NAME, ONNX_PATH  # noqa: E402
from perception.model.physical_metrics import (  # noqa: E402
    physical_metrics,
)
from perception.model.quantize_onnx import (  # noqa: E402
    CALIBRATION_SEED, CALIBRATION_SIZE, INT8_PATH, calibration_rows,
    partition, quantize,
)
from perception.model.targets import (  # noqa: E402
    E_PSI_SCALE, E_Y_SCALE, KAPPA_SCALE,
)
from perception.model.verify_onnx_equivalence import (  # noqa: E402
    bucket_of, load_inputs, load_rows, make_session,
)

SCALES = np.array([E_Y_SCALE, E_PSI_SCALE, KAPPA_SCALE])
# printed units: e_y in mm, e_psi in deg, curvature in 1/m
UNITS = np.array([1000.0, 180.0 / np.pi, 1.0])


class OnnxLaneModel(torch.nn.Module):
    """Presents an ONNX Runtime session as LaneCNN, so M2's evaluator runs
    on it unchanged. Evaluates one frame at a time, as exported."""

    def __init__(self, path: str):
        super().__init__()
        self.session = make_session(path)

    def forward(self, batch):
        out = [
            self.session.run(None, {INPUT_NAME: x[None].numpy()})[0][0]
            for x in batch]
        return torch.from_numpy(np.stack(out)), None


def dataset_for(rows: list) -> TensorDataset:
    """LaneDataset's own (image, target, valid) items for these rows."""
    ds = LaneDataset(augment=False)
    ds.rows = rows
    items = [ds[i] for i in range(len(ds))]
    return TensorDataset(*(torch.stack(column) for column in zip(*items)))


def evaluate(model: torch.nn.Module, data: TensorDataset) -> dict:
    """M2 metrics plus the raw predictions, in physical units."""
    loader = DataLoader(data, batch_size=64)
    metrics = physical_metrics(model, loader, torch.device("cpu"))
    with torch.no_grad():
        raw = torch.cat([model(img)[0] for img, _, _ in loader]).numpy()
    _, target, valid = data.tensors
    valid = valid.numpy().astype(bool)
    pred = raw[:, :3].astype(np.float64) * SCALES
    truth = target.numpy().astype(np.float64) * SCALES
    kappa = mae(pred[valid, 2], truth[valid, 2]) if valid.any() else np.nan
    return {
        "metrics": metrics, "pred": pred, "truth": truth, "valid": valid,
        "kappa_mae": kappa, "flag": raw[:, 3] >= 0.0}


def errors(result: dict) -> np.ndarray:
    """(e_y MAE, e_psi MAE, curvature MAE) in printed units."""
    m = result["metrics"]
    return np.array(
        [m["e_y"]["mae"], m["e_psi"]["mae"], result["kappa_mae"]]) * UNITS


def accuracy(paths: dict, report_rows: list):
    """paths: {label: model path}, the first one being the baseline."""
    models = {k: OnnxLaneModel(p) for k, p in paths.items()}
    base = next(iter(models))
    test = [r for r in report_rows if r["split"] == "test"]
    groups = (
        ("test split (M2's evaluation set)", test),
        ("near transition (test)",
         [r for r in test if bucket_of(r) == "near"]),
        ("away from transition (train, held back)",
         [r for r in report_rows
          if r["split"] == "train" and bucket_of(r) == "away"]),
        ("off-lane (test)", [r for r in test if bucket_of(r) == "invalid"]),
    )
    for title, rows in groups:
        data = dataset_for(rows)
        res = {k: evaluate(m, data) for k, m in models.items()}
        valid = res[base]["valid"]
        print(f"\n== {title}: n={len(rows)}, valid={valid.sum()}")
        for name, r in res.items():
            c = r["metrics"]["confidence"]
            line = f"  {name:8s}: "
            if valid.any():
                e = errors(r)
                y = np.abs(r["pred"] - r["truth"])[valid, 0] * 1000.0
                line += (
                    f"e_y MAE {e[0]:.2f} mm (p95 "
                    f"{r['metrics']['e_y']['p95'] * 1000:.2f}, p99 "
                    f"{np.percentile(y, 99):.1f}, max {y.max():.1f}), "
                    f"e_psi MAE "
                    f"{e[1]:.3f} deg (p95 "
                    f"{np.degrees(r['metrics']['e_psi']['p95']):.3f}), "
                    f"curvature MAE {e[2]:.4f} 1/m, ")
            print(line + (
                f"conf acc {c['accuracy']:.4f} (valid recall "
                f"{c['valid_recall']:.4f}, invalid recall "
                f"{c['invalid_recall']:.4f})"))
        for other in list(models)[1:]:
            flips = int((res[base]["flag"] != res[other]["flag"]).sum())
            print(f"  {other}-{base} valid-flag disagreements: {flips}")
            if valid.any():
                _print_shift(other, base, res[other], res[base], valid)


def _print_shift(name: str, base: str, res: dict, ref: dict, valid):
    """Signed per-sample difference: a mean far from 0 relative to its
    standard error (t) is a systematic shift, not just extra spread."""
    shift = (res["pred"] - ref["pred"])[valid] * UNITS
    sem = shift.std(0, ddof=1) / np.sqrt(len(shift))
    for i, unit in enumerate(("e_y mm", "e_psi deg", "curv 1/m")):
        size = np.abs(shift[:, i])
        print(f"  {name}-{base} {unit:9s} mean {shift[:, i].mean():+.4f} "
              f"(t={shift[:, i].mean() / sem[i]:+.1f}), std "
              f"{shift[:, i].std():.4f}, |.| p50 {np.median(size):.4f} p95 "
              f"{np.percentile(size, 95):.4f} max {size.max():.4f}")


def latency(
        paths: dict, frames: list, threads: int, rounds: int = 5,
        per_round: int = 200, warmup: int = 50) -> dict:
    """Seconds per session.run(). Sessions are measured one at a time (an
    idle session's spinning threads would disturb the other), alternating
    over `rounds` to spread any drift over both."""
    times = {name: [] for name in paths}
    for i in range(rounds):
        names = list(paths) if i % 2 == 0 else list(paths)[::-1]
        for name in names:
            session = make_session(paths[name], threads=threads)
            for j in range(warmup + per_round):
                feed = {INPUT_NAME: frames[j % len(frames)]}
                start = time.perf_counter()
                session.run(None, feed)
                if j >= warmup:
                    times[name].append(time.perf_counter() - start)
            del session
    return {k: np.array(v) for k, v in times.items()}


def latency_report(paths: dict, frames: list):
    print(f"\n== latency on {platform.platform()} ({platform.machine()}), "
          f"ONNX Runtime CPU, batch 1 -- NOT a Raspberry Pi 5 figure")
    for threads, label in ((0, "default threads"), (1, "1 thread")):
        times = latency(paths, frames, threads)
        for name, t in times.items():
            ms = t * 1000.0
            rounds = ms.reshape(5, -1).mean(1)
            print(f"  {label:15s} {name}: mean {ms.mean():.3f} ms, std "
                  f"{ms.std():.3f}, p50 {np.median(ms):.3f}, p95 "
                  f"{np.percentile(ms, 95):.3f}, n={len(ms)}, round means "
                  f"{rounds.min():.3f}-{rounds.max():.3f}")
        base = next(iter(times))
        for name in list(times)[1:]:
            ratio = np.median(times[base]) / np.median(times[name])
            print(f"  {label:15s} median speed-up {name} vs {base}: "
                  f"{ratio:.2f}x")


def convergence(
        fp32_path: str, parts: dict, sizes, seeds, methods, activations,
        quantize_output_layer: bool = False):
    """Accuracy delta (INT8 - FP32) on the selection set, per calibration
    method, activation type and size, over several draws of the images."""
    data = dataset_for(parts["select"])
    base = evaluate(OnnxLaneModel(fp32_path), data)
    base_err = errors(base)
    valid = base["valid"]
    print(f"selection set: n={len(parts['select'])}, valid={valid.sum()}; "
          f"FP32 e_y {base_err[0]:.3f} mm, e_psi {base_err[1]:.3f} deg, "
          f"curvature {base_err[2]:.4f} 1/m")
    print("delta = INT8 - FP32, mean +- std over seeds | dev = mean "
          "|INT8 - FP32| | flips = valid-flag disagreements")
    inputs = {}
    for method in methods:
        for activation in activations:
            for size in sizes:
                delta, dev, flips = [], [], []
                for seed in seeds:
                    if (size, seed) not in inputs:
                        inputs[size, seed] = load_inputs(
                            calibration_rows(parts["pool"], size, seed))
                    with tempfile.TemporaryDirectory() as tmp:
                        path = os.path.join(tmp, "int8.onnx")
                        quantize(fp32_path, path, inputs[size, seed],
                                 method, activation, quantize_output_layer)
                        res = evaluate(OnnxLaneModel(path), data)
                    delta.append(errors(res) - base_err)
                    dev.append(np.abs(
                        res["pred"] - base["pred"])[valid].mean(0) * UNITS)
                    flips.append(int((res["flag"] != base["flag"]).sum()))
                d, s = np.mean(delta, 0), np.std(delta, 0)
                v = np.mean(dev, 0)
                print(
                    f"{method.name:10s} {activation.name:5s} n={size:<5d}"
                    f"delta e_y {d[0]:+.3f}+-{s[0]:.3f} mm, e_psi "
                    f"{d[1]:+.4f}+-{s[1]:.4f} deg, curv {d[2]:+.5f}+-"
                    f"{s[2]:.5f} | dev {v[0]:.3f} mm {v[1]:.4f} deg "
                    f"{v[2]:.5f} | flips {np.mean(flips):.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fp32", default=ONNX_PATH)
    ap.add_argument("--int8", default=INT8_PATH)
    ap.add_argument("--convergence", action="store_true")
    ap.add_argument(
        "--sizes", type=int, nargs="+", default=[50, 100, 200, 500, 1000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--methods", nargs="+", default=["Percentile"])
    ap.add_argument("--activations", nargs="+", default=["QInt8"])
    ap.add_argument(
        "--quantize-output-layer", action="store_true",
        help="sweep the all-layers-INT8 variant instead")
    args = ap.parse_args()

    parts = partition(load_rows())
    if args.convergence:
        convergence(
            args.fp32, parts, args.sizes, args.seeds,
            [CalibrationMethod[m] for m in args.methods],
            [QuantType[a] for a in args.activations],
            args.quantize_output_layer)
        return

    with tempfile.TemporaryDirectory() as tmp:
        # every layer quantized, same calibration images: for comparison only
        full = os.path.join(tmp, "int8_all_layers.onnx")
        quantize(
            args.fp32, full, load_inputs(calibration_rows(
                parts["pool"], CALIBRATION_SIZE, CALIBRATION_SEED)),
            quantize_output_layer=True)
        paths = {"FP32": args.fp32, "INT8": args.int8, "INT8-all": full}
        accuracy(paths, parts["report"])
        latency_report(paths, load_inputs(parts["report"][:50]))
        sizes = {k: os.path.getsize(p) for k, p in paths.items()}
    print("\n== size on disk")
    for name, size in sizes.items():
        print(f"  {name:8s} {size:8d} bytes, FP32 / this = "
              f"{sizes['FP32'] / size:.2f}x")


if __name__ == "__main__":
    main()
