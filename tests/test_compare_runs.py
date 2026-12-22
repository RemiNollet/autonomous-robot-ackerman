"""
Tests for control/mpc/compare_runs.py (M4, ADR-31): the statistics on a
synthetic chain_monitor log. No simulator, ROS2 or model needed.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytest.importorskip("torch")  # ADR-18's split is imported from a torch module

from control.mpc.compare_runs import (  # noqa: E402
    laps_driven, near_mask, node_logs, summarize,
)
from perception.dataset.track_definitions import (  # noqa: E402
    REFERENCE_TRACK,
)


def _log(n=4000, laps=2.0, hz=25.0):
    """A run with 10 mm of lateral error near transitions, 20 mm away."""
    length = REFERENCE_TRACK.total_length
    s = np.linspace(0.0, laps * length, n, endpoint=False) % length
    near = near_mask(s)
    zero = np.zeros(n)
    return {
        "t": np.arange(n) / hz, "s": s,
        "lateral_error": np.where(near, 0.01, -0.02),
        "heading_error": zero, "kappa": zero,
        "perception_lateral_error": np.where(near, 0.013, -0.02),
        "perception_heading_error": zero, "perception_kappa": zero,
        "perception_valid": np.r_[np.zeros(3), np.ones(n - 3)].astype(bool),
    }


def test_laps_are_counted_across_the_wrap():
    assert laps_driven(_log(laps=2.0)["s"]) == pytest.approx(2.0, abs=0.01)


def test_near_share_matches_the_loop():
    """ADR-18: about 42% of the loop is within L_usable of a transition."""
    assert near_mask(_log()["s"]).mean() == pytest.approx(0.418, abs=0.01)


def test_tracking_and_perception_errors_are_split_by_bucket():
    out = summarize(_log())
    assert out["|e_y| near max mm"] == pytest.approx(10.0)
    assert out["|e_y| away max mm"] == pytest.approx(20.0)
    assert out["perception e_y mm MAE near"] == pytest.approx(3.0)
    assert out["perception e_y mm MAE away"] == pytest.approx(0.0, abs=1e-9)
    assert out["invalid frames"] == 3


def test_node_logs_give_totals_fallbacks_and_timing(tmp_path):
    (tmp_path / "mpc.log").write_text(
        "50 solves (0 failures) | solve+callback (ms) mean=1.000 "
        "p95=1.500 max=2.000\n"
        "/lane_state unhealthy (stale, age=200.0 ms)\n"
        "900 solves (2 failures) | solve+callback (ms) mean=2.000 "
        "p95=2.500 max=6.000\n")
    (tmp_path / "perception.log").write_text(
        "50 msgs | preprocess 0.50 ms | forward 2.00 ms | publish 0.1 ms\n"
        "50 msgs | preprocess 0.70 ms | forward 4.00 ms | publish 0.1 ms\n")
    out = node_logs(str(tmp_path))
    assert (out["mpc solves"], out["solve failures"]) == (900, 2)
    assert out["fallback warnings"] == 1
    assert out["forward ms (median)"] == pytest.approx(3.0)
    assert out["preprocess ms (median)"] == pytest.approx(0.6)
    assert out["mpc solve ms (mean of windows)"] == pytest.approx(1.5)
    assert out["mpc solve ms p95 (median window)"] == pytest.approx(2.0)
    assert out["mpc solve ms (max)"] == pytest.approx(6.0)
