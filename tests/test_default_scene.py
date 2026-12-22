"""
The simulator's default scene must render what the perception model was
trained on (docs/decisions.md ADR-32): lighting is part of the training
distribution, so changing it in sim/models/car.xml means regenerating the
dataset and retraining.

The light check needs only mujoco. The render check also needs the
git-ignored dataset and an OpenGL context, and skips without them.
"""

import csv
import math
import os
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "sim"))

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("zmq")

from perception.dataset.render_dataset_images import (  # noqa: E402
    IMG_DIR, IMG_HEIGHT, IMG_WIDTH, LABELS_CSV, VEHICLE_XML,
    quat_from_heading,
)
from sim_server import DEFAULT_MODEL  # noqa: E402

LABELS = os.path.join(ROOT, LABELS_CSV)


def test_sim_and_dataset_renderer_use_the_same_scene():
    assert os.path.samefile(DEFAULT_MODEL, os.path.join(ROOT, VEHICLE_XML))


def test_default_scene_lighting_is_the_dataset_lighting():
    """One spotlight with no ambient term, plus MuJoCo's default
    headlight."""
    model = mujoco.MjModel.from_xml_path(DEFAULT_MODEL)
    assert model.nlight == 1
    assert model.light_type[0] == mujoco.mjtLightType.mjLIGHT_SPOT
    assert model.light_ambient[0] == pytest.approx([0.0, 0.0, 0.0])
    assert model.light_diffuse[0] == pytest.approx([0.9, 0.9, 0.9])
    assert model.light_specular[0] == pytest.approx([0.1, 0.1, 0.1])
    headlight = model.vis.headlight
    assert headlight.active == 1
    assert headlight.ambient == pytest.approx([0.1, 0.1, 0.1])
    assert headlight.diffuse == pytest.approx([0.4, 0.4, 0.4])


@pytest.mark.skipif(not os.path.exists(LABELS),
                    reason="dataset not generated locally")
def test_default_scene_renders_the_dataset_frames():
    """40 poses spread from the track's centre to its far end, where a
    lighting change shows most. Measured mean pixel difference: 0.00 with
    the dataset's scene, 33 with a directional light."""
    with open(LABELS) as f:
        rows = [r for r in csv.DictReader(f) if r["mirrored"] != "True"]
    rows.sort(key=lambda r: math.hypot(float(r["x"]), float(r["y"])))
    picked = [rows[int(i)] for i in np.linspace(0, len(rows) - 1, 40)]

    model = mujoco.MjModel.from_xml_path(DEFAULT_MODEL)
    data = mujoco.MjData(model)
    try:
        renderer = mujoco.Renderer(model, IMG_HEIGHT, IMG_WIDTH)
    except mujoco.FatalError as error:
        pytest.skip(f"no OpenGL context: {error}")
    qadr = model.jnt_qposadr[model.joint("root").id]
    for row in picked:
        data.qpos[qadr:qadr + 7] = [
            float(row["x"]), float(row["y"]), 0.075,
            *quat_from_heading(float(row["heading"]))]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="cam_front")
        stored = np.asarray(Image.open(
            os.path.join(ROOT, IMG_DIR, row["filename"])), dtype=int)
        difference = np.abs(renderer.render() - stored).mean()
        assert difference < 1.0, (
            f"{row['filename']}: default scene differs from the dataset by "
            f"{difference:.1f} of 255")
    renderer.close()
