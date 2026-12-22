# Autonomous Ackermann robot

A simulated car with Ackermann steering that drives itself around a closed
lane. A small CNN estimates the lane from one front camera, and a model
predictive controller turns that estimate into steering. Both run as ROS2
nodes in a Linux VM, while MuJoCo on the host stands in for the robot, so the
control stack only reads sensor messages and writes commands, as it would on
hardware. Everything here is simulation: nothing has run on a physical
vehicle.

![One lap: chase view, with the camera frames the CNN received](docs/media/demo.gif)

The inset is what `perception_node` received, under the lighting the model
was trained on. The chase view was re-rendered offline from the logged poses
with one extra light, so the far end of the track is visible. The pale band
at the bottom of the inset is sky seen through the renderer's near-clipping
plane; the CNN crop (boxed) leaves it out (ADR-12).
[Full lap (MP4)](docs/media/demo_lap.mp4).

## Architecture

```mermaid
flowchart LR
    subgraph mac["macOS host"]
        sim["sim_server.py<br>MuJoCo: physics and camera"]
    end
    subgraph vm["Ubuntu VM, ROS2 Kilted"]
        bridge["bridge_node"]
        per["perception_node<br>CNN"]
        mpc["mpc_node<br>acados MPC"]
    end
    sim -- "ZeroMQ: state, camera" --> bridge
    bridge -- "/carsim/image_raw" --> per
    per -- "/lane_state" --> mpc
    bridge -- "/carsim/odom" --> mpc
    mpc -- "/carsim/cmd" --> bridge
    bridge -- "ZeroMQ: commands" --> sim
```

Odometry runs at 50 Hz and the camera at 25 Hz. The controller solves once
per `/lane_state` message, so also at 25 Hz. Latency between the two machines
is about 5 ms each way, measured as a two-way sum to cancel clock skew
([ADR-4](docs/decisions.md)). Messages are stamped with simulation time, and
the controller straightens and stops if lane estimates are older than 150 ms
or invalid three times in a row (ADR-13, ADR-27).

## Control

`/lane_state` carries the lateral offset, the heading offset and the curvature
of the lane. Together they define a reference path in the vehicle frame,
`y(x) = c0 + c1 x + c2 x²`, and the MPC tracks that path over its horizon.

| Element | Choice |
|---|---|
| State | `[X, Y, ψ, δ]`, in the vehicle frame at the start of the horizon |
| Input | steering rate `δ̇` |
| Model | kinematic bicycle, wheelbase 0.26 m |
| Stage cost | lateral error, heading error, `δ - atan(Lκ)`, `δ̇` |
| Terminal cost | first three terms, weight from a Riccati equation |
| Hard limits | `\|δ\| ≤ 0.6 rad`, `\|δ̇\| ≤ 5.2 rad/s` |
| Soft limit | lateral error within the lane half-width, 0.4 m |
| Horizon | 30 steps of 40 ms (1.2 s) |
| Solver | acados, SQP |

Speed is held at 1 m/s by a separate PI loop. The MPC steers only.

Three results shaped the formulation:

- It was first built as error regulation, because the network's curvature
  output was not usable yet. Once relabeling fixed that, it was rebuilt as
  path tracking, which sees the shape of the road ahead (ADR-15, then ADR-18
  and ADR-19).
- The terminal cost originally aimed at zero steering. The solver reported
  success on every case, but the predicted steering unwound toward zero at the
  end of each horizon in curves. The target is now `atan(Lκ)` (ADR-21).
- A longer horizon made tracking worse. The quadratic reference truncates the
  circular arc, and the error grows with distance (ADR-22).

Solve time, measured in the live chain on the VM over ADR-31's four 24-lap
runs (solve plus callback): 1.1 to 1.4 ms mean, 1.4 to 1.8 ms at p95 in a
typical 2 s window. The worst single cycle was 28.4 ms in one run, against a
40 ms period. These come from `control/mpc/compare_runs.py`.

Details and derivations: [control/README.md](control/README.md).

## Perception and quantization

The CNN takes a 3x80x160 crop of the camera frame and returns lateral error,
heading error, curvature and a confidence value. It has 417,940 parameters
and 33.2 M multiply-accumulates, and was trained on 4000 synthetic images
(2000 rendered poses and their mirror images).

The trained model is exported to ONNX and checked against PyTorch on all 4000
images (ADR-28, ADR-29), then quantized to INT8 with static post-training
quantization, calibrated on 500 training images (ADR-30).

The last layer stays in float. Its single output tensor holds both the
regression values (about ±1.2) and the confidence logit (-9 to +19), so one
INT8 scale would give the lateral error a 44 mm step (ADR-30). Pruning was
not used: the model is small, INT8 already gave about 3x in speed and 3.7x in
size, and inference is far from the limiting factor. No pruning experiment
was run (ADR-33).

Details: [docs/quantization.md](docs/quantization.md) for export and
quantization, [perception/README.md](perception/README.md) for the network
and dataset.

## Results

All results are from the simulator, on the single track it contains.

### Closed-loop tracking

Full chain, 24 laps per arm, about 18 minutes each (ADR-31). The error is the
true distance from the lane center, from simulator odometry.

| 24 laps each | FP32 PyTorch | FP32 ONNX | INT8 ONNX | FP32 PyTorch again |
|---|---|---|---|---|
| mean (mm) | 17.11 | 17.04 | 17.22 | 17.27 |
| p99 (mm) | 65.5 | 65.1 | 65.0 | 66.3 |
| max (mm) | 68.1 | 67.8 | 67.5 | 68.7 |
| solve failures | 0 | 0 | 0 | 0 |
| invalid frames | 0 | 0 | 0 | 0 |

The two PyTorch arms are identical configurations, so they show run-to-run
noise. INT8 falls within it. The largest error is 17% of the lane half-width.

In a scripted perception-dropout test (27 trials), FP32 behaved as expected
in 26 and INT8 in 25. Every miss was the 140 ms delay trial crossing the
150 ms threshold once pipeline lag was added (ADR-31).

### FP32 and INT8 accuracy

Static images on the Mac, against ground truth (ADR-30). "Near" means close
to a change of curvature.

| Set | Model | Lateral MAE (mm) | Heading MAE (deg) | Curvature MAE (1/m) |
|---|---|---|---|---|
| near (348 images) | FP32 | 21.59 | 3.319 | 0.0214 |
| | INT8 | 22.09 | 3.271 | 0.0219 |
| away (522 images) | FP32 | 15.11 | 0.989 | 0.0136 |
| | INT8 | 15.47 | 1.025 | 0.0136 |

The averages barely move, but the tail does: the worst lateral error on the
away set grows from 113 to 145 mm.

### Latency and size

Model alone, on an Apple M1, ONNX Runtime CPU, batch 1 (ADR-30):

| | FP32 | INT8 |
|---|---|---|
| inference, default threads (ms) | 0.463 | 0.160 |
| inference, one thread (ms) | 1.121 | 0.376 |
| file size (bytes) | 1,707,307 | 461,704 |

Inside the running chain on the VM, median forward pass (ADR-31):

| FP32 PyTorch | FP32 ONNX | INT8 ONNX |
|---|---|---|
| 3.3 to 3.7 ms | 2.0 ms | 0.63 ms |

The two tables measure different things on different setups and should not
be compared with each other. The released ONNX files are slightly smaller
than in the first table (1,679,751 and 445,445 bytes) because exporter
metadata is stripped (ADR-34).

## Limits

- Simulation only. No physical vehicle and no Raspberry Pi measurement.
- The track has only left turns. Right turns appear in training as mirrored
  images and were never driven in closed loop (ADR-10, ADR-31).
- One track. The test images come from the same arcs as the training images,
  so no figure here measures generalization (ADR-11).
- INT8 differs most from FP32 at large offsets from the lane center. The
  closed loop never went there, so that tail is untested (ADR-31).
- The model is sensitive to lighting. A brighter scene raised off-lane views
  accepted as valid from 1 in 200 to 25 in 200 (ADR-32).
- Confidence is an easy signal here: off-lane views are uniform dark ground.
  The 0.5 threshold was never tuned (ADR-11, ADR-23).
- Curvature error is about 1.8 times larger near a change of curvature
  (ADR-18).
- The quadratic reference leaves about 2 cm of bias on the tightest turn
  (ADR-22).
- The steering-rate limit comes from a simulated servo with unlimited torque,
  so it is an upper bound (ADR-20). There is no steering-angle feedback
  (ADR-24).
- The stale and invalid thresholds are first guesses (ADR-27).
- The VM is not a real-time system. Late lane estimates and slow controller
  cycles happen occasionally; the stale-data fallback absorbed the ones seen
  (ADR-27).
- Docker and CI are not done yet.

## Reproduce

Two machines: the simulator, training and ONNX tools run on a Mac; ROS2 and
the controller run in a VM on it.

Tested with:

- Mac: Apple Silicon, Python 3.10.
- VM: Ubuntu 24.04 ARM64 under UTM with shared networking, ROS2 Kilted
  (`ros-kilted-desktop`), and the apt packages `python3-venv`, `python3-zmq`,
  `python3-numpy`, `python3-scipy`, `python3-pil`, `python3-yaml`,
  `python3-colcon-common-extensions` and `cmake`.
- `ffmpeg`, only to render the demo video.

The commands assume the repository is at
`~/ros2_ws/src/autonomous-robot-ackerman` in the VM. Clone it on both
machines:

```bash
git clone https://github.com/RemiNollet/autonomous-robot-ackerman.git
```

### 1. Mac environment

From the repository root:

```bash
python3.10 -m venv venv
```

```bash
source venv/bin/activate
```

```bash
pip install -r requirements-sim.txt
```

### 2. Dataset

Not in git. On the reference Mac these three commands rebuild it exactly:
identical label files and identical pixels in all 4000 images.

```bash
python3 perception/dataset/generate_dataset.py
```

```bash
python3 perception/dataset/render_dataset_images.py
```

```bash
python3 perception/dataset/relabel_curvature.py
```

### 3. Model checkpoint

Not in git either. Download the released files (ADR-34). The second one is
the older model that `analyze_adr18_retrain.py` compares against; the chain
does not need it.

```bash
mkdir -p perception/model/checkpoints perception/model/onnx
```

```bash
base=https://github.com/RemiNollet/autonomous-robot-ackerman/releases/download/models-v1
curl -fL -o perception/model/checkpoints/lane_cnn_width1.0_best.pt $base/lane_cnn_width1.0_best.pt
curl -fL -o perception/model/checkpoints/lane_cnn_width1.0_best_ADR14_kappa0_baseline.pt $base/lane_cnn_width1.0_best_ADR14_kappa0_baseline.pt
curl -fL -o perception/model/onnx/lane_cnn_width1.0_best.onnx $base/lane_cnn_width1.0_best.onnx
curl -fL -o perception/model/onnx/lane_cnn_width1.0_best_int8.onnx $base/lane_cnn_width1.0_best_int8.onnx
```

```bash
shasum -a 256 -c docs/models.sha256
```

Or train the current model yourself, about 8 minutes on an M1. On the
reference Mac this reproduced the released checkpoint bit for bit; other
hardware may differ.

```bash
python3 perception/model/train.py --skip-ablation
```

It overwrites the tracked `results.md` with a shorter report, and
`loss_curves.png`. `git checkout perception/model/` restores them.

### 4. Tests, ONNX and INT8

```bash
python3 -m pytest tests/
```

To rebuild the ONNX files from the checkpoint instead of downloading them,
and to repeat the measurements (the checksums above apply to the downloaded
files only):

```bash
python3 perception/model/export_onnx.py
```

```bash
python3 perception/model/verify_onnx_equivalence.py
```

```bash
python3 perception/model/quantize_onnx.py
```

```bash
python3 perception/model/benchmark_int8.py
```

If you trained a checkpoint whose MD5 differs from the released one,
`export_onnx.py` needs
`--expected-md5 "$(md5 -q perception/model/checkpoints/lane_cnn_width1.0_best.pt)"`.

### 5. acados in the VM

```bash
git clone https://github.com/acados/acados.git ~/acados
```

```bash
cd ~/acados && git checkout 15d566dc3 && git submodule update --init --recursive
```

```bash
mkdir -p ~/acados/build && cd ~/acados/build && cmake -DACADOS_WITH_QPOASES=ON -DBLASFEO_TARGET=ARMV8A_ARM_CORTEX_A57 .. && make install -j4
```

The `BLASFEO_TARGET` value is for ARM64. The first solver build also
downloads `tera_renderer` from the acados releases, so it needs network
access.

### 6. ROS2 workspace in the VM

```bash
python3 -m venv --system-site-packages ~/venvs/ackerman_ros2
```

```bash
source ~/venvs/ackerman_ros2/bin/activate
```

Install the CPU build of PyTorch first. The default ARM64 package pulls
several gigabytes of CUDA libraries.

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
cd ~/ros2_ws/src/autonomous-robot-ackerman && pip install -r requirements_vm.txt && pip install -e ~/acados/interfaces/acados_template
```

Build the two ROS packages by name. A plain `colcon build` also picks up the
standalone C++ solver check in `control/mpc/cpp`, which fails on a fresh
clone.

```bash
source /opt/ros/kilted/setup.bash && cd ~/ros2_ws && colcon build --symlink-install --packages-select carsim_msgs carsim_bridge
```

Copy the checkpoint from the Mac, from the repository root (`vm` is your VM's
SSH name):

```bash
ssh vm mkdir -p ros2_ws/src/autonomous-robot-ackerman/perception/model/checkpoints ros2_ws/src/autonomous-robot-ackerman/perception/model/onnx
```

```bash
scp perception/model/checkpoints/lane_cnn_width1.0_best.pt vm:ros2_ws/src/autonomous-robot-ackerman/perception/model/checkpoints/
```

### 7. Drive

On the Mac:

```bash
python3 sim/sim_server.py --bind 0.0.0.0
```

In every VM terminal:

```bash
source /opt/ros/kilted/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/venvs/ackerman_ros2/bin/activate
export ACADOS_SOURCE_DIR=$HOME/acados
export LD_LIBRARY_PATH=$HOME/acados/lib:$LD_LIBRARY_PATH
cd ~/ros2_ws/src/autonomous-robot-ackerman
mkdir -p /tmp/runs/torch
```

Then one node per terminal. `bridge_node` expects the Mac at `192.168.64.1`;
add `--ros-args -p sim_host:=<ip>` otherwise.

```bash
ros2 run carsim_bridge bridge_node
```

```bash
ros2 run carsim_bridge perception_node 2>&1 | tee /tmp/runs/torch/perception.log
```

```bash
ros2 run carsim_bridge mpc_node 2>&1 | tee /tmp/runs/torch/mpc.log
```

In a fourth terminal, log three laps against ground truth, then summarize:

```bash
python3 control/mpc/chain_monitor.py --laps 3 --out-dir /tmp/runs/torch --tag torch
```

```bash
python3 control/mpc/compare_runs.py /tmp/runs --arms torch
```

For the INT8 model, copy `lane_cnn_width1.0_best_int8.onnx` to the VM's
`perception/model/onnx/`, restart the sim and nodes, and start perception
with:

```bash
ros2 run carsim_bridge perception_node --ros-args -p backend:=onnx -p onnx_path:=$HOME/ros2_ws/src/autonomous-robot-ackerman/perception/model/onnx/lane_cnn_width1.0_best_int8.onnx
```

### 8. Tests in the VM

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/
```

The variable matters: with ROS2's pytest plugins loaded, a skipped module
makes pytest collect nothing. Without an OpenGL context in the VM, one
rendering test fails.

### 9. Demo video

With the chain running, in the VM:

```bash
python3 tools/record_run.py --laps 1.05 --out /tmp/run.npz
```

Copy `run.npz` to the Mac, then:

```bash
python3 tools/render_demo_video.py run.npz --video docs/media/demo_lap.mp4 --gif docs/media/demo.gif
```

## Documentation

[docs/decisions.md](docs/decisions.md) is the decision log, written as the
project went, including what failed. Entries worth reading first:

- ADR-1: why the simulator runs outside the VM.
- ADR-4: a latency measurement that turned out to be clock skew.
- ADR-11: what the camera and the dataset can and cannot support.
- ADR-18: making the curvature output usable.
- ADR-19 and ADR-21: the MPC formulation and its terminal-cost bug.
- ADR-28 to ADR-31: export, equivalence, INT8 and closed loop.
- ADR-32: a demo lighting change that put the model out of distribution.

Also: [requirements](docs/srs.md), [roadmap](docs/roadmap.md),
[lane-state contract](docs/lane-state-contract.md) and the
[task board](https://app.asana.com/1/1217051674470772/project/1217061963308639/list/1217061965185436).

## Contact

Rémi Nollet, [LinkedIn](https://www.linkedin.com/in/remi-nollet/)
