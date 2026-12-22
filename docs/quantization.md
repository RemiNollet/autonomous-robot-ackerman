# Perception model: from PyTorch checkpoint to INT8

How the lane-state CNN goes from a PyTorch checkpoint to an INT8 ONNX model,
what was checked at each step, and what it cost. Every figure cites the
decision record it comes from ([decisions.md](decisions.md)) or a script in
this repository.

Figures come from three places, and they are not interchangeable:

- Mac: Apple M1, isolated benchmarks of the model alone.
- VM: Ubuntu 24.04 (ARM64) on the same Mac, inside the live ROS2 chain.
- Sim: MuJoCo, which is where all camera images and all driving come from.

Nothing here was measured on a Raspberry Pi or on a physical vehicle.

## Pipeline

```mermaid
flowchart LR
    ck["FP32 checkpoint (.pt)"] -->|export_onnx.py| fp32["FP32 ONNX"]
    ck -.->|verify_onnx_equivalence.py| fp32
    fp32 -->|quantize_onnx.py| int8["INT8 ONNX"]
    train["train split<br>(calibration)"] --> int8
    fp32 --> bench["benchmark_int8.py<br>accuracy, latency, size"]
    int8 --> bench
    fp32 --> loop["perception_node<br>backend:=onnx"]
    int8 --> loop
```

| File | Made by | Size (bytes) | In git |
|---|---|---|---|
| `perception/model/checkpoints/lane_cnn_width1.0_best.pt` | `train.py` | 1,692,781 | no |
| `perception/model/onnx/lane_cnn_width1.0_best.onnx` | `export_onnx.py` | 1,707,307 (ADR-30) | no |
| `perception/model/onnx/lane_cnn_width1.0_best_int8.onnx` | `quantize_onnx.py` | 461,704 (ADR-30) | no |

The exporter records source file paths in the ONNX node metadata, so these
sizes move by a few kB with the location of the checkout. The released files
have that metadata removed, give bit-identical outputs, and are 1,679,751
and 445,445 bytes (ADR-34).

## The model

The network takes one camera frame, cropped to the ground it can use and
resized to 3x80x160, and returns four numbers: lateral error, heading error,
curvature and a confidence logit. It is a plain strided-convolution network
with 417,940 parameters and 33.2 M multiply-accumulates (`count_params` and
`count_macs` in [lane_cnn.py](../perception/model/lane_cnn.py)).
Architecture and training are described in
[perception/README.md](../perception/README.md).

Cropping, resizing and per-image standardization stay outside the ONNX graph.
Training and inference call the same function,
[preprocess.py](../perception/model/preprocess.py).

## Step 1: export to ONNX (ADR-28)

[export_onnx.py](../perception/model/export_onnx.py) uses PyTorch's dynamo
exporter at opset 20, with a fixed batch of 1 and only the four-value head as
output. The script refuses to export a checkpoint whose md5 is not the one on
record, and writes that md5 into the ONNX metadata. ONNX Runtime 1.23.2 is
pinned on both machines. Export runs on the Mac only, because the `onnx`
package would upgrade the NumPy shared with ROS2 on the VM.

## Step 2: check PyTorch against ONNX Runtime (ADR-29)

Both runtimes were given the same input tensor for all 4000 dataset images.

| Output | Largest difference | Tolerance kept in the test |
|---|---|---|
| lateral error | 6.6e-7 (normalized) | 4e-6 |
| heading error | 3.2e-7 (normalized) | 5e-6 |
| curvature | 3.6e-7 (normalized) | 4e-6 |
| confidence logit | 7.2e-6 | 7e-5 |

No `valid` flag changed. The difference is float32 rounding: changing the
thread count alone moves ONNX Runtime's output by a similar amount, so
bit-exactness is not a usable criterion. Each tolerance sits between that
noise and the smallest export defect that was injected on purpose, with at
least a factor of 6 on each side. `tests/test_onnx_equivalence.py` enforces
it, and `verify_onnx_equivalence.py` repeats the full measurement.

The VM builds the same input tensor as the Mac: byte-identical on 4000 of
4000 frames despite different Pillow and NumPy builds (ADR-29, update).

## Step 3: INT8 static post-training quantization (ADR-30)

[quantize_onnx.py](../perception/model/quantize_onnx.py) calls ONNX Runtime's
`quantize_static` with the QDQ format, per-channel weights, `QInt8`
activations and percentile calibration at 99.999. The quantized graph has 8
`QLinearConv`, 1 `QGemm` and 1 float `Gemm`.

### Why the last layer stays float

The network's single output tensor holds three regression values, roughly
within ±1.2, and the confidence logit, roughly -9 to +19. One INT8 scale has
to cover all four, so the logit sets the step size for the others. With
calibration on 1000 images that step was 0.11 normalized units, which is
44 mm of lateral error and 3.2° of heading.

Leaving only that 128-to-4 layer in float cut the mean INT8-to-FP32 lateral
difference by 75% (12.2 mm to 3.1 mm). Excluding any other single layer
changed it by a few percent at most. Quantizing the last layer too would save
under 1 kB.

### Calibration data

500 images from the train split only, seed 0: 188 near a curvature
transition, 262 away from one and 50 off the lane. The sample is stratified
because a uniform draw would contain about 18% near-transition poses while
the track has 41.8%.

| Calibration images | Lateral error, INT8 minus FP32 MAE (mm) |
|---|---|
| 50 | +0.07 ± 0.12 |
| 100 | +0.14 ± 0.15 |
| 200 | +0.16 ± 0.08 |
| 500 | +0.26 ± 0.08 |
| 1000 | +0.25 ± 0.08 |

Calibration size matters far less than which layers are quantized: the whole
effect is under 1% of the FP32 error.

## Accuracy against ground truth (ADR-30, static images, Mac)

The calibration images never appear in these sets. "Near" and "away" refer to
the distance to the next curvature transition. The validation and test splits
contain no pose away from a transition, so that set is made of train images
held back from calibration, which the FP32 model did see in training. All
figures are interpolation on one track, not generalization.

| Set | Model | Lateral MAE / p95 (mm) | Heading MAE / p95 (deg) | Curvature MAE (1/m) |
|---|---|---|---|---|
| near (test, 348) | FP32 | 21.59 / 53.05 | 3.319 / 7.538 | 0.0214 |
| | INT8 | 22.09 / 55.56 | 3.271 / 7.438 | 0.0219 |
| | INT8, every layer | 24.49 / 63.60 | 3.382 / 7.638 | 0.0227 |
| away (held back, 522) | FP32 | 15.11 / 40.47 | 0.989 / 2.511 | 0.0136 |
| | INT8 | 15.47 / 39.50 | 1.025 / 2.569 | 0.0136 |
| | INT8, every layer | 19.25 / 46.63 | 1.221 / 3.005 | 0.0146 |

Confidence accuracy was 1.000 on every set for all three models, and no
`valid` flag differed between FP32 and INT8.

The average cost is small. The tail is not. Frame by frame, INT8 differs from
FP32 in lateral error by 2 mm at the median and about 10 mm at p95, but by up
to 45 mm near transitions and 70 mm away from them. The worst lateral error
on the away set grows from 113 mm to 145 mm.

## Latency and size, isolated (ADR-30, Mac M1)

ONNX Runtime CPU provider, batch 1, inference only, 1000 runs after warm-up.

| Threads | FP32 (ms) | INT8 (ms) | Median speed-up |
|---|---|---|---|
| default | 0.463 ± 0.046 | 0.160 ± 0.016 | 2.87x |
| 1 | 1.121 ± 0.019 | 0.376 ± 0.009 | 2.99x |

Across four runs the speed-up was 2.87x to 3.09x with default threads, so
read it as about 3x. The file goes from 1,707,307 to 461,704 bytes, 3.70x
smaller.

## Closed loop, in the live chain (ADR-31, VM and sim)

`perception_node` takes two parameters, `backend` (`torch` by default, or
`onnx`) and `onnx_path`. Each arm drove 24 laps with the same controller.

| 24 laps each | FP32 torch | FP32 ONNX | INT8 ONNX | FP32 torch again |
|---|---|---|---|---|
| tracking error, mean (mm) | 17.11 | 17.04 | 17.22 | 17.27 |
| tracking error, p99 (mm) | 65.5 | 65.1 | 65.0 | 66.3 |
| tracking error, max (mm) | 68.1 | 67.8 | 67.5 | 68.7 |
| solve failures | 0 | 0 | 0 | 0 |
| forward pass, median on VM (ms) | 3.71 | 2.00 | 0.63 | 3.30 |

INT8 tracking falls within the spread of the two identical FP32 runs. Its
perception error is slightly worse (31.70 / 13.40 mm near and away, against
31.43 to 31.51 / 13.12 to 13.16), too little to show in tracking. ONNX
Runtime's INT8 output on the VM is bit-identical to the Mac's (200 frames).

Replaying the poses of those runs through both models on identical frames
gives a difference of 1.8 mm on average and 14.9 mm at most.

### What this does not show

The 21 dataset poses (of 1414 checked) where INT8 and FP32 differ by more
than 20 mm all sit at 133 mm or more from the lane center. The closed loop
never exceeded 69 mm. The tail above was therefore never exercised: it
belongs to disturbance and recovery situations that no harness in this
repository produces. It is an open item, not a passed test.

## Why no pruning (ADR-33)

No pruning experiment was run. The model is already small, INT8 alone gave
3.70x in size and about 3x in speed with no measured closed-loop cost, and
inference takes under 1 ms of a 40 ms camera period. Zeroing weights would not
speed up dense convolutions, and removing channels would mean retraining and
repeating every check above.

## Run it

All commands run on the Mac from the repository root, with the dataset and the
checkpoint in place (see the [README](../README.md#reproduce)).

```bash
python3 perception/model/export_onnx.py
python3 perception/model/verify_onnx_equivalence.py
python3 perception/model/quantize_onnx.py
python3 perception/model/benchmark_int8.py
python3 perception/model/benchmark_int8.py --convergence
```

`export_onnx.py` expects the released checkpoint. For a checkpoint you
trained yourself, pass its md5:

```bash
python3 perception/model/export_onnx.py --expected-md5 "$(md5 -q perception/model/checkpoints/lane_cnn_width1.0_best.pt)"
```

`control/mpc/compare_runs.py` rebuilds the closed-loop table from run logs.
The ADR-31 logs are not in git.

## Open items

- The large-offset INT8 tail is untested in closed loop (ADR-31).
- No Raspberry Pi 5 latency or accuracy figure exists (ADR-30).
- The percentile values, the leave-one-layer-out test and the `QUInt8` timing
  behind ADR-30 were one-off runs, not kept as scripts.
- ONNX Runtime's FP32 output on the VM has not been compared with the Mac's.
  INT8 has (ADR-31).
