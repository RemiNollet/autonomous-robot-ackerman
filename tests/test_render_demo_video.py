"""Pure parts of tools/render_demo_video.py: log lookup and scene lighting."""

import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "sim"))

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("PIL")
pytest.importorskip("zmq")

from tools.render_demo_video import (  # noqa: E402
    SCENE, add_fill_light, held_index, pose_at, status_lines,
)


def test_held_index_keeps_the_last_sample_until_the_next_one():
    stamps = np.array([1.0, 1.04, 1.12])
    assert held_index(stamps, 0.5) == 0
    assert held_index(stamps, 1.04) == 1
    assert held_index(stamps, 1.10) == 1
    assert held_index(stamps, 9.0) == 2


def test_pose_at_interpolates_heading_across_the_wrap():
    # columns: t, x, y, yaw, v
    odom = np.array([[0.0, 0.0, 0.0, math.radians(179), 1.0],
                     [1.0, 2.0, 4.0, math.radians(-179), 3.0]])
    x, y, yaw, v = pose_at(odom, 0.5)
    assert (x, y, v) == pytest.approx((1.0, 2.0, 2.0))
    assert abs(yaw) == pytest.approx(math.pi)


def test_fill_light_is_added_without_touching_the_scene_light():
    with open(SCENE) as f:
        xml = f.read()
    plain = mujoco.MjModel.from_xml_string(xml)
    lit = mujoco.MjModel.from_xml_string(add_fill_light(xml))
    assert (plain.nlight, lit.nlight) == (1, 2)
    assert np.array_equal(plain.light_diffuse[0], lit.light_diffuse[0])
    assert plain.light_type[0] == lit.light_type[0]


def test_status_lines_show_estimate_truth_and_command():
    # columns: t, e_y, e_psi, kappa, confidence, valid / t, steering
    run = {"lane": np.array([[0.0, 0.05, 0.0, 0.2, 0.99, 1.0]]),
           "cmd": np.array([[0.0, math.radians(10)]])}
    # 2 cm right of the centerline on the first straight: centerline at +2.
    lines = status_lines(run, 0.0, x=1.0, y=-0.02, yaw=0.0, v=1.0)
    assert "+5.0 cm" in lines[0] and "true  +2.0 cm" in lines[0]
    assert "+0.20 1/m" in lines[2]
    assert "+10.0 deg" in lines[3] and "1.00 m/s" in lines[3]
