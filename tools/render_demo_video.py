#!/usr/bin/env python3
"""
Render the demo video from a run recorded by tools/record_run.py.

Two views, synchronized on simulation time:
- inset: the recorded camera frames, i.e. what perception_node received,
  under the lighting the model was trained on (ADR-32). The box marks the
  rows the CNN keeps.
- main view: a chase camera re-rendered offline from the logged poses,
  with one extra light so the far end of the track is visible. That light
  is never part of sim/models/car.xml.

Text values are the logged /lane_state and command, and the true lateral
offset computed from odometry. The caption is burned into every frame.

Usage (Mac, needs ffmpeg):
    python3 tools/render_demo_video.py run.npz --video demo_lap.mp4 \\
        --gif demo.gif --gif-start 8 --gif-seconds 10
"""

import argparse
import math
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "sim"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from perception.dataset.geometry import compute_lane_state  # noqa: E402
from perception.dataset.track_definitions import (  # noqa: E402
    REFERENCE_TRACK,
)
from perception.model.preprocess import CROP  # noqa: E402
from sim_server import ackermann  # noqa: E402

SCENE = os.path.join(ROOT, "sim", "models", "car.xml")
FILL_LIGHT = ('<light directional="true" dir="0.3 0.2 -1" '
              'ambient="0.25 0.25 0.25" diffuse="0.55 0.55 0.55" '
              'specular="0 0 0"/>\n    ')
WIDTH, HEIGHT, FPS = 960, 540, 25
CAPTION = ("Chase view: re-rendered offline from logged poses, extra light "
           "added. Inset: frames perception received, training light.")


def held_index(stamps: np.ndarray, t: float) -> int:
    """Index of the last sample at or before t (the first one before it)."""
    return max(int(np.searchsorted(stamps, t + 1e-9, side="right")) - 1, 0)


def pose_at(odom: np.ndarray, t: float):
    """(x, y, yaw, v) at time t, from rows of (t, x, y, yaw, v)."""
    stamps = odom[:, 0]
    x, y, v = (np.interp(t, stamps, odom[:, i]) for i in (1, 2, 4))
    yaw = np.interp(t, stamps, np.unwrap(odom[:, 3]))
    return float(x), float(y), math.remainder(yaw, math.tau), float(v)


def add_fill_light(xml: str) -> str:
    """The scene plus one light, after the scene's own."""
    marker = '<geom name="floor"'
    assert marker in xml, "car.xml has no floor geom"
    return xml.replace(marker, FILL_LIGHT + marker, 1)


def font(size: int):
    return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)


class Scene:
    """The lit model, its renderer and a chase camera."""

    def __init__(self):
        with open(SCENE) as f:
            self.model = mujoco.MjModel.from_xml_string(
                add_fill_light(f.read()))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = 2.4
        self.camera.elevation = -24
        self.root = self.model.jnt_qposadr[self.model.joint("root").id]
        self.steer = [self.model.jnt_qposadr[self.model.joint(n).id]
                      for n in ("steer_fl", "steer_fr")]
        self.heading = None

    def render(self, x, y, yaw, delta) -> np.ndarray:
        self.data.qpos[self.root:self.root + 7] = [
            x, y, 0.075, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        for adr, angle in zip(self.steer, ackermann(delta)):
            self.data.qpos[adr] = angle
        mujoco.mj_forward(self.model, self.data)
        # Low-pass the camera heading so it does not snap at curve entries.
        if self.heading is None:
            self.heading = yaw
        self.heading += 0.08 * math.remainder(yaw - self.heading, math.tau)
        self.camera.azimuth = math.degrees(self.heading)
        self.camera.lookat[:] = [x + 0.5 * math.cos(self.heading),
                                 y + 0.5 * math.sin(self.heading), 0.0]
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render()


def draw_map(draw: ImageDraw.ImageDraw, track_xy: np.ndarray, x, y, yaw):
    """Top-down track with the car, in the top-left corner."""
    low, high = track_xy.min(axis=0), track_xy.max(axis=0)
    scale = 180 / max(high - low)

    def to_px(px, py):
        return (22 + (px - low[0]) * scale, 22 + (high[1] - py) * scale)

    width, height = (high - low) * scale
    draw.rectangle([10, 10, 34 + width, 34 + height], fill=(0, 0, 0, 160))
    draw.line([to_px(*p) for p in track_xy], fill=(220, 220, 220), width=2)
    cx, cy = to_px(x, y)
    draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(255, 90, 80))
    draw.line([cx, cy, cx + 12 * math.cos(yaw), cy - 12 * math.sin(yaw)],
              fill=(255, 90, 80), width=2)


def compose(chase, camera_frame, lines, track_xy, pose) -> Image.Image:
    image = Image.fromarray(chase)
    draw = ImageDraw.Draw(image, "RGBA")
    draw_map(draw, track_xy, *pose)

    inset = Image.fromarray(camera_frame)
    left, top = WIDTH - inset.width - 12, 34
    draw.rectangle([left - 2, 10, left + inset.width + 1,
                    top + inset.height + 1], fill=(0, 0, 0, 200))
    draw.text((left + 4, 14), "Camera input (box: CNN crop)", font=font(14),
              fill=(255, 255, 255))
    image.paste(inset, (left, top))
    crop_top = top + CROP["top"]
    draw.rectangle([left + CROP["left"], crop_top,
                    left + CROP["left"] + CROP["width"] - 1,
                    crop_top + CROP["height"] - 1],
                   outline=(255, 200, 60), width=1)

    panel_top = HEIGHT - 58 - 22 * len(lines)
    draw.rectangle([10, panel_top, 420, HEIGHT - 42], fill=(0, 0, 0, 170))
    for i, line in enumerate(lines):
        draw.text((20, panel_top + 7 + 22 * i), line, font=font(16),
                  fill=(255, 255, 255))
    draw.rectangle([0, HEIGHT - 30, WIDTH, HEIGHT], fill=(0, 0, 0, 200))
    draw.text((12, HEIGHT - 23), CAPTION, font=font(14), fill=(230, 230, 230))
    return image


def status_lines(run: dict, t: float, x, y, yaw, v) -> list:
    lane = run["lane"][held_index(run["lane"][:, 0], t)]
    delta = run["cmd"][held_index(run["cmd"][:, 0], t), 1]
    _, e_y, e_psi, kappa, confidence, _ = lane
    truth = compute_lane_state(
        REFERENCE_TRACK, x, y, yaw).lateral_error
    return [
        f"CNN lateral offset  {100 * e_y:+5.1f} cm   "
        f"(true {100 * truth:+5.1f} cm)",
        f"CNN heading error  {math.degrees(e_psi):+5.1f} deg",
        f"CNN curvature  {kappa:+.2f} 1/m   confidence {confidence:.2f}",
        f"MPC steering  {math.degrees(delta):+5.1f} deg   "
        f"speed {v:.2f} m/s",
    ]


def render_video(run: dict, path: str):
    scene = Scene()
    s = np.linspace(0, REFERENCE_TRACK.total_length, 400)
    track_xy = np.array([REFERENCE_TRACK.point_at(v) for v in s])
    stamps = run["frame_t"]
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v",
         "libx264", "-preset", "slow", "-crf", "26", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    count = int((stamps[-1] - stamps[0]) * FPS) + 1
    for k in range(count):
        i = held_index(stamps, stamps[0] + k / FPS)
        t = stamps[i]
        x, y, yaw, v = pose_at(run["odom"], t)
        delta = run["cmd"][held_index(run["cmd"][:, 0], t), 1]
        frame = compose(scene.render(x, y, yaw, delta), run["frames"][i],
                        status_lines(run, t, x, y, yaw, v), track_xy,
                        (x, y, yaw))
        ffmpeg.stdin.write(np.asarray(frame.convert("RGB")).tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")
    scene.renderer.close()
    print(f"{path}: {count} frames, {count / FPS:.1f} s")


def make_gif(video: str, path: str, start: float, duration: float):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t",
         str(duration), "-i", video, "-vf",
         "fps=10,scale=720:-1:flags=lanczos,split[a][b];"
         "[a]palettegen=max_colors=96:stats_mode=diff[p];"
         "[b][p]paletteuse=dither=none:diff_mode=rectangle", path],
        check=True)
    print(f"{path}: {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help=".npz from tools/record_run.py")
    ap.add_argument("--video", default="demo_lap.mp4")
    ap.add_argument("--gif")
    ap.add_argument("--gif-start", type=float, default=8.0)
    ap.add_argument("--gif-seconds", type=float, default=10.0)
    args = ap.parse_args()

    with np.load(args.run) as data:
        run = dict(data)
    render_video(run, args.video)
    if args.gif:
        make_gif(args.video, args.gif, args.gif_start, args.gif_seconds)


if __name__ == "__main__":
    main()
