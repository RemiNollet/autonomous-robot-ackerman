# Architecture Decision Log

Recorded at the time each decision was made, not reconstructed afterward. Format: context, options considered, decision, consequence.

---

## ADR-1 — Simulator: Gazebo → MuJoCo

**Context:** Gazebo was the initial choice for physics and camera simulation, run inside the Ubuntu VM alongside ROS2.

**Problem:** Gazebo's camera rendering requires OpenGL 3.3, which proved unworkable in the UTM/virgl graphics stack without GPU passthrough — not available on this hardware setup.

**Options considered:**
- Force software rendering in Gazebo (too slow, unreliable in early testing)
- Move the whole stack to a different VM/hypervisor with passthrough support (large scope increase, uncertain payoff)
- Split the simulator out from ROS2 entirely, run it natively on macOS instead

**Decision:** Run MuJoCo natively on macOS (Apple Silicon, no rendering constraint), ROS2 stays in the VM, connected by a network bridge.

**Consequence:** Forces a simulator/control-stack separation that mirrors real robot architecture — the simulator is a "plant" the control stack talks to over a hardware-like interface, not a component inside the ROS2 graph. This became a structural strength (see ADR-2) rather than a workaround. Cost: a bridge had to be designed and validated (M0), and macOS/VM clock skew became a real problem to solve (ADR-4).

---

## ADR-2 — Bridge transport: ZeroMQ over ROS2-on-macOS or raw sockets

**Context:** With MuJoCo on macOS and ROS2 in the VM, something has to move sensor state and commands across that boundary.

**Options considered:**
- Run ROS2 on macOS too (re-creates the exact problem the split was meant to avoid)
- Raw TCP sockets (works, but message framing — knowing where one message ends and the next begins — is left entirely to hand-rolled code)
- ZeroMQ (message-oriented, not stream-oriented; PUB/SUB pattern fits a one-to-one state/command link)

**Decision:** ZeroMQ, one PUB socket for state (Mac → VM), one SUB for commands (VM → Mac).

**Consequence:** No message-framing code to maintain. Automatic reconnection. The PUB/SUB pattern immediately raised the "slow joiner" problem (a subscriber's connection isn't instantaneous, so frames queue before it's ready) — surfaced early during M0 latency testing rather than as a mystery bug later.

---

## ADR-3 — Wire serialization: JSON + raw buffer, not pickle

**Context:** The bridge crosses a Python runtime boundary — historically also a version boundary (3.10 on macOS, 3.12 in the VM), though the environments were later aligned.

**Decision:** Serialize scalar state as JSON, image data as a raw byte buffer with a small header. No `pickle`, no Python-object-specific format.

**Consequence:** The protocol makes no assumption about what's on the other end of the wire. This matters beyond the Python-version issue that originally motivated it: it's what makes the bridge a genuine hardware-interface contract (FR-7) rather than an RPC mechanism tied to this specific codebase — the same property that makes a future physical-robot port a substitution of the plant, not a rewrite of the protocol.

---

## ADR-4 — Latency measurement: two-way sum, not one-way delta

**Context:** Initial one-way latency measurements (VM-side, comparing a Mac-stamped publish time to VM receive time) showed ~30–40 ms, with a slow but steady upward drift over each run.

**Investigation:** Three signals pointed away from "real network latency": the standard deviation (~0.5 ms) was far too tight for genuine network jitter over a VM boundary; the drift was monotonic over tens of seconds, the signature of two independent clocks slowly diverging rather than of network conditions changing; and a single-process reference test (no VM boundary at all) measured sub-millisecond latency with the same code path.

**Decision:** Measure latency as the sum of both transmission directions (VM→Mac plus Mac→VM), which cancels clock offset exactly regardless of its magnitude, rather than as a one-way difference (which requires synchronized clocks to be valid at all).

**Consequence:** True one-way latency characterized honestly at ~5 ms, not the ~30 ms artifact. A real, separate bug was found alongside this investigation: the camera publish rate was quantized to 25 Hz instead of the intended 30 Hz, because a render check was only evaluated on discretized control ticks. Fixed with an exact integer tick divisor rather than a floating-point rate threshold.

---

## ADR-5 — Freshness over completeness on the bridge

**Context:** ZeroMQ sockets buffer internally. If a consumer is briefly slow or just connecting, frames queue up and are served oldest-first by default.

**Decision:** Drain the socket to the newest frame only, every cycle, rather than processing every frame in order.

**Consequence:** A closed-loop controller acting on a 400ms-old state is acting on a state the simulation has already moved past — a pure delay injected into the loop, which eats stability margin. Dropped-frame counts in the bridge logs are expected and intentional, not a sign of a problem.

---

## ADR-6 — Milestone ordering: control validated before quantization

**Context:** Original milestone order had quantization (INT8) before MPC/control integration.

**Reasoning:** Developing and tuning a controller against a quantized perception model risks conflating two different error sources — control tuning error and quantization-induced perception error — with no clean way to separate them if something behaves badly in closed loop.

**Decision:** Validate the full closed loop (perception + MPC) against the FP32 model first. Quantize afterward, and benchmark INT8 against that known-good FP32 baseline, including closed-loop tracking behavior, not offline accuracy alone.

**Consequence:** A functional unquantized system is worth more than a quantized system that doesn't drive. If INT8 degrades tracking, that's a reportable result against a trusted reference, not a confound.

---

## ADR-7 — `/lane_state` sign convention, and a bug it caught

**Context:** Designing the perception→control contract (see `docs/lane-state-contract.md`), the sign conventions for `lateral_error`, `heading_error`, and `curvature` were fixed before any dataset generation, specifically to avoid a class of bug that's hard to spot once a controller is tuned around it.

**What happened:** Writing the acceptance tests for the projection routine caught two separate issues before any code shipped. First, the design doc's own written acceptance-test description was ambiguous about which of the vehicle or the lane tangent was being rotated — worth fixing in the doc even though the formal sign table was correct throughout. Second, and more substantively, the arc-projection implementation had a genuine sign bug: an angle-wrapping calculation applied the direction-of-travel sign twice for clockwise arcs, which silently zeroed the projection instead of raising an error. A left-turning-arc test passed by coincidence; a right-turning-arc test caught it immediately.

**Decision:** Keep the convention as specified in `docs/lane-state-contract.md` §2 (`lateral_error` centerline-relative-to-vehicle, `heading_error = tangent − vehicle heading`, both positive-left). Fix the projection code, not the convention — the bug was in the arc math, not in the sign choice.

**Consequence:** This is the reason the SRS risk register flags dataset labeling as the milestone-1 risk with the highest downstream cost (invisible until closed-loop testing at M3). It also argues for the value of writing the acceptance tests before the dataset generator, not after: this exact bug would have silently mislabeled every clockwise-turn sample in the dataset.

---

## ADR-8 — Dataset sample validity is defined by camera geometry, not by envelope tuning

**Context:** The first dataset generation pass sampled poses from hand-chosen envelopes: positives within ±0.7 m lateral of the centerline, negatives 1–4 m off. Both numbers were picked by judgement, not derived from anything.

**What visual inspection caught:** rendering ~50 sample images (rather than the full 2000) surfaced that several `valid=True` samples had the vehicle sitting fully outside the painted lane. The lane half-width is 0.4 m; the positive envelope allowed 0.7 m. The labels themselves were arithmetically correct — verified independently, since on a straight segment the projection reduces to `s = x`, `lateral_error = −y`, `heading_error = −heading`, which the data matched exactly. The defect was in the sampling envelope, not the labeling maths.

**What the first fix attempt got wrong:** the initial hypothesis was that the camera had lost sight of the lane. Building a geometric visibility check and running it against the flagged samples disproved this — all of them had 90+ lane boundary points inside the image. Visibility was never the issue; the vehicle simply being outside the lane was.

**What the visibility check found instead:** turning the same tool on the *negative* samples showed that roughly half of them still had lane markings clearly in frame. On a 45 m closed loop, a vehicle even 5–12 m off course usually has some other part of the loop in view — sweeping the envelope showed no offset/heading combination that reliably hides the track. Those samples would have trained the confidence head to output zero on perfectly readable images. A 50-image spot check would not have caught this: only ~5 of those images are negatives.

**Decision:**
1. The positive lateral envelope is derived from `LANE_HALF_WIDTH`, not set independently, so the two cannot drift apart.
2. Sample validity is decided by rejection sampling against the actual camera frustum: a positive must have the lane it should follow visible ahead; a negative must have no lane marking anywhere in frame. Rejection sampling replaces envelope tuning as the mechanism for correctness.
3. The analytic camera model used by the filter is pinned to MuJoCo's own computed extrinsics by a unit test, agreeing to 1e-9 m. This keeps the generator headless and fast (1.7 s for 2000 labels including rejection) without the model silently diverging from the MJCF.

**Consequence:** Negatives on this track are necessarily "vehicle far off in empty space" cases (mean 6.1 m off centerline). That is a somewhat easy negative — the confidence head will learn "no markings visible" rather than anything subtler about ambiguous perception. Worth stating plainly in the perception write-up rather than implying the confidence signal is more sophisticated than it is. The alternative, negatives with markings visible but mislabeled, would be actively harmful.

**Method note:** both defects were found by checking properties over the whole dataset programmatically, not by looking at rendered images. Visual inspection found the first one and pointed in the wrong direction as to its cause; the sweep found the second, which was the more damaging and was invisible to sampling by eye.

---

## ADR-9 — Train/val/test split: per-primitive stratification, not a single loop-wide cut

**Context:** The M1 no-leakage requirement was implemented as a single 70/20/10 cut across 10 equal-length zones spanning the whole 45 m loop (`SPLIT_ASSIGNMENT`, contiguous arc-length blocks — see the design note in `generate_dataset.py`). This correctly prevents near-duplicate poses from straddling splits, which was the property it was built to guarantee.

**What checking split composition programmatically caught:** writing `perception/dataset/plot_label_distributions.py` (the M1 histogram deliverable) and printing split × curvature-bin counts, rather than just plotting them, showed the test split contained **zero** straight-line samples and **zero** R=3 m samples — every test sample was an R=5 m left turn. The val split had zero R=3 m samples. Only train ever saw the tight radius.

**Root cause:** `REFERENCE_TRACK` is built from 8 primitives (2 identical halves, each straight–arc(R=3)–straight–arc(R=5)). A single global 70/20/10 cut puts val and test entirely in whichever primitives happen to fall at the end of the loop — on this track, that window landed inside one straight and one R=5 m arc, and never touched the R=3 m arcs at all. The zone width (4.5 m) was large enough to prevent leakage but was never checked against "does every split see every curvature value," which is a different property than leakage.

**Consequence if shipped as-is:** M2's exit criterion is validation error "documented in physical units" — but a test set containing only one curvature value cannot measure tracking error on straights or tight turns at all. This would have been invisible until M3 closed-loop testing exposed a model that never learned to generalize past R=5 m curves, exactly the failure mode the SRS risk register flags dataset imbalance for.

**Decision:** Apply the 70/20/10 split independently **within each track primitive** (`zone_for_s` in `generate_dataset.py`), rather than once across the whole loop. Every primitive — and therefore every curvature value on the track — now contributes its own 70/20/10 to train/val/test, guaranteed by construction rather than by luck of where the loop-wide cut happens to fall.

**Trade-off accepted:** this raises the number of train/val/test boundary points around the loop from 2 to 16 (one pair per primitive instead of one pair total), which is more opportunities for a train sample and a val/test sample to land close together in arc length `s`. Checked directly on the generated seed-42 dataset: the closest cross-split pair in `s` is ~6 mm, but every such close-in-`s` pair differs substantially in `lateral_error` and/or `heading_error` (sampled independently per pose), so none are near-duplicate images — the leakage property the original design protected still holds in practice, not just in theory. Regression tests: `test_split_has_no_leakage_across_track_zones` (split is a pure function of `zone_for_s(s)`) and `test_every_curvature_bin_present_in_every_split` (the defect this ADR documents, made permanent).

---

## ADR-10 — Mirror augmentation: the dataset had zero right turns

**Context:** `REFERENCE_TRACK` is a closed loop traversed in one direction, built entirely from LEFT turns — two identical halves, each a straight followed by a 90° left arc (`track_definitions.py`). This is a property of the track geometry, not of the sampling code.

**What looking at `label_distributions.png` caught:** the curvature-bin bar chart (`perception/dataset/plot_label_distributions.py`, the M1 histogram deliverable) has three bins — `κ ∈ {0, 1/5, 1/3}` — and every one of them is non-negative. All 1800 valid samples in the 2000-sample dataset had `curvature >= 0`. Every check written so far (ADR-8's visibility filter, ADR-9's per-split curvature coverage) operates on curvature *magnitude* or on visibility, both of which hold identically whether curvature can go negative or not — so nothing in the existing test suite could have caught this. It took literally looking at the bar chart to see that three bins meant three *magnitudes*, not five signed values.

**Consequence if shipped as-is:** a CNN trained on this data would learn "curvature is non-negative" as a hard prior, not something inferred from the image, and would never predict a right turn regardless of what the camera sees. Worse, this would be invisible in validation, since val/test are drawn from the exact same left-only distribution as train (per ADR-9, correctly stratified — but stratified over a distribution that itself only contains one sign).

**Decision:** Mirror-augment every sample. For each rendered pose, add a second row (`mirror_row()` in `generate_dataset.py`) with the image horizontally flipped and `lateral_error`, `heading_error`, `curvature` all negated; `x`/`y`/`heading`/`s`/`confidence`/`valid`/`split` are copied unchanged from the source (there is no "mirrored world pose" to invent — mirroring is a label-and-image-space transformation applied to the same rendered pose, not a new place to put the vehicle). A mirror is never assigned a different split than its source, since split is a pure function of the unchanged `s`.

**Why the mirror is geometrically exact, not approximate:** `cam_front` has zero lateral offset in `sim/models/car.xml` (`pos="0.16 0 0.05"`, forward-only) and zero yaw/roll in its mount. Verified directly against `point_in_camera_frame`: negating `(vehicle_y, vehicle_heading)` negates the camera-frame `x`-coordinate exactly and leaves camera-frame `y` (image row) and depth exactly unchanged — i.e. mirroring the world across the vehicle's forward axis is *identical* to flipping the rendered image left-right, to floating-point precision, not an approximation that degrades off-axis.

**Rendering:** mirrors are never re-rendered through MuJoCo — `render_dataset_images.py` renders every base pose once, then produces each mirror by loading the corresponding source PNG and flipping it (`Image.FLIP_LEFT_RIGHT`). Cheaper than re-rendering and removes any risk of the analytic mirror and the renderer's own left/right convention silently disagreeing.

**Consequence:** dataset size doubles, 2000 → 4000 (1800 → 3600 valid), with curvature now exactly symmetric: 403 samples at each of `κ=±1/3`, 599 at each of `κ=±1/5`, per split as well as overall (`test_dataset_doubles_and_covers_both_curvature_signs`, `test_mirror_row_negates_lane_state_and_preserves_everything_else`). Per-channel normalization statistics (`perception/dataset/normalization_stats.json`) are numerically unchanged by this — a horizontal flip doesn't change a pixel value's distribution, only its position — which is itself a useful sanity check that mirroring didn't silently corrupt anything.

**Method note:** same pattern as ADR-8 and ADR-9 — a property of the *whole dataset* (every sample sharing one sign) that is invisible in any single sample, any per-sample unit test, or any check phrased in terms of magnitude. The histogram deliverable that M1's own risk register calls for (SRS: "Mandatory visual inspection of labels before training") is what caught it, not the rejection-sampling tests, which is exactly the failure mode that requirement exists for.

---

## ADR-11 — Camera resolvability limits, and what v0 does and doesn't support

**Context:** `camera_visibility.py`'s extrinsics were verified against MuJoCo to 1e-9, but its projection — fovy-to-pixel mapping, aspect handling, axis conventions — had never been checked against an actual render, and `LOOKAHEAD_M = 6.0` was set by intuition with no measurement behind it. A verification pass added `project_to_pixel` (exposing pixel coordinates the module was already computing internally), an independent numeric test against MuJoCo's own scene-camera frustum (agrees to <4e-5 px), an end-to-end render check using injected colour markers (agrees to <1.2 px, against a 2 px budget), a coverage contact sheet, and a resolvability report (`tools/camera_resolvability.py`, `docs/camera-resolvability.md`).

**What was measured — the camera can usefully see 2.36 m ahead, not 6 m:**

| Limit | Value | Meaning |
|---|---|---|
| `L_resolvable` | 13.25 m | projected lane width falls below 10 px at CNN input resolution |
| `L_separable` | 2.44 m | two points 0.5 m apart stop being more than 2 image rows apart |
| `L_representable` | 2.36 m | `tan(s/R_min) > 1` at `R_min = 3 m` — where the quadratic preview path stops fitting a circular arc |

`L_usable = min(...) = 2.36 m`. The binding constraints are depth resolution and path-representation validity, not pixel width — lane width stays resolvable out to 13 m, so that was never the bottleneck. Depth resolution collapses fast: by `docs/camera-resolvability.md`'s own table, a ground point at row 236.7 (0.25 m out) is at row 75.0 by 5 m and row 72.0 (essentially the 71.7-row horizon) by 16 m — almost the entire usable row range is spent on the first couple of metres.

**Findings:**

1. **`LOOKAHEAD_M = 6.0` exceeds `L_usable` by 2.5x.** Points counted as visible beyond 2.36 m carry little to no usable information, so the rejection filter is weaker than its constants suggest. Left unchanged for v0 — tightening it now would invalidate the already-generated dataset — revisit when the track is regenerated (see finding 5).

2. **`MIN_VISIBLE_POINTS = 6` is not satisfied by far-field clusters, but the boundary is visually fragile.** The "far-field sub-pixel points" concern is refuted on real data: at the acceptance boundary, surviving points are near-field (0–0.5 m) and 29–64 px apart, because heading error displaces distant points more than near ones, so far points leave the frame first. But the contact sheet (`docs/dataset/camera_coverage_contact_sheet.png`) shows `straight/near-reject` (4/120) and `R=5m/near-reject` (5/120) both still show a clearly visible road band, not meaningfully different by eye from `straight/near-accept` (6/120) — confirmed by direct inspection of those three tiles. The point count is a proxy for usability, not a measurement of it. Distance-weighting the count is a reasonable future robustness improvement; not implemented.

3. **Labels are exact at the projection point, and invalid across a curvature transition inside the preview window.** `compute_lane_state` evaluates `(lateral_error, heading_error, curvature)` exactly at the single projection point — there is no windowed fit anywhere in the labeling pipeline (confirmed by reading the function), so this is not the ADR-8/ADR-9 failure mode again. The real gap: when the vehicle is within `L_usable` of a curvature change, the true path over the preview window spans two curvatures while the label carries only the one at the projection point. `REFERENCE_TRACK` has exactly 8 primitive boundaries (every straight↔arc join, all 8 confirmed to be genuine curvature discontinuities), so `T=8` transitions around the 45.13 m loop — the affected fraction is `T · L_usable / total_length = 8 × 2.36 / 45.13 ≈ 42%` of the loop's arc-length. Not a corner case. Not fixable by augmentation; needs either a windowed fit over the visible arc or continuous track curvature (clothoid transitions). Deferred to a v1 track.

4. **Curvature is 5 discrete signed values (0, ±1/5, ±1/3), not a continuous target.** Regressing curvature on v0 is a 5-class classification problem in disguise: near-zero error is achievable by memorizing five constants, and no metric distinguishes that from reading road geometry. This is unrelated to, and not fixed by, ADR-10's mirror augmentation (which fixed the *sign* imbalance, not the discreteness). Consistent with the contract's existing decision to omit a cubic (`dκ/ds`) term (`docs/lane-state-contract.md` §1) — `dκ/ds` is zero everywhere on this track except at the same 8 discontinuities, so a cubic would be over-parameterized here regardless.

5. **No split of v0 measures generalization.** Both R=3 m arcs are geometrically identical to each other (same radius, same construction), and likewise both R=5 m arcs — under identical lighting and texture. A random split measures interpolation between near neighbours in arc-length; ADR-9's per-primitive split (correctly) reserves val/test poses from the *same* physical arcs the model trains on, since there are no other arcs to hold out. No partition of v0 tests whether the model generalizes to unseen geometry, only whether it interpolates within seen geometry. Validation/test metrics on v0 must be reported as measuring interpolation, not generalization, wherever they're written up.

6. **Negative samples are structurally easy, and the mechanism needs correcting from what was assumed.** ADR-8 already flagged that v0 negatives are "somewhat easy" (mean 6.1 m off centerline, markings absent by construction). Measured directly here: 100 sampled negative images have mean luminance 119.1 (± 1.0, a strikingly tight range) versus 122.7 (± 5.6) for positives — off-track ground is unlit and untextured, exactly as uniform as ADR-8 predicted. But a single global mean-luminance threshold does *not* cleanly separate them on this data (positive minimum 119.1 falls inside the negative range) — "solvable by a luminance threshold" is not quite right; "structurally homogeneous regardless of where off-track the vehicle is" is the accurate framing, and still means the confidence head can learn a shortcut rather than genuine perceptual ambiguity.

7. **The visibility filter runs on the full 320×240 frame; the CNN-input-crop gap is currently zero, but latent.** `perception/dataset/cnn_input_config.json` is an explicit no-op placeholder (full frame) since M2 hasn't designed the input pipeline yet. The moment a real crop is defined, `lane_is_visible`/`any_lane_visible` need to be recomputed against it, or visibility counts will be systematically inflated relative to what the network actually receives.

**Decision:** Proceed to M2 on the v0 track and dataset, with these limitations recorded rather than corrected now — the first priority is a working perception→control loop end to end, not track complexity. `L_usable = 2.36 m` is treated as a hard constraint on the M3 MPC preview horizon. The CNN is dimensioned against the eventual degraded-domain case (varied lighting, worn markings, real texture), not against v0 — on v0 it is deliberately over-capacity, so that adding domain variation later means regenerating data and retraining, not redesigning the architecture.

**Consequence:** `perception/README.md` and `control/README.md` (per the naming already set in `docs/portfolio-page-plan.md`) must carry findings 3, 4, 5, and 6 when written, and `control/README.md` inherits `L_usable = 2.36 m` as a measured, justified horizon bound rather than a tuned one. A v1 track — continuous curvature via clothoid transitions, varied radii, both turn directions built into the geometry itself rather than mirrored — is what addresses findings 3, 4, and 5; domain variation (lighting, texture) is what addresses finding 6. Both out of scope for M2, both scoped here for later.

**Artifacts:** `docs/camera-resolvability.md` / `.png`, `docs/dataset/camera_coverage_contact_sheet.png`, `tools/camera_resolvability.py`, `tools/visualize_camera_coverage.py`, `tests/test_camera_visibility.py` (`test_project_to_pixel_matches_mujoco_frustum`, `test_project_to_pixel_matches_rendered_markers`).

---

## ADR-12 — The bottom of every render is skybox, not ground: MuJoCo's near-clipping plane, not the vehicle or the floor's extent

**Context:** Building the M2 preprocessing contact sheet (`perception/model/preprocessing_contact_sheet.png`) surfaced a light-blue band filling the bottom of every cropped training image. Two hypotheses were raised and checked directly rather than assumed:

1. *The vehicle's own roof/hood.* Checked `sim/models/car.xml`: the chassis body has exactly one geom (`type="box"`, red `rgba="0.75 0.2 0.2 1"`) — no roof, hood, or windshield geom exists. `cam_front` sits at local `x=0.16`, almost exactly the chassis box's front face (`half-length 0.17`), facing forward — geometrically there is nothing of the vehicle's own body ahead of it to see. Ruled out.
2. *The 80x80 m floor plane doesn't extend far enough.* Ray-cast from the camera through the artifact rows (`mujoco.mj_ray`) hit geom `"floor"` at every single row tested, including the closest (row 239, ray distance 0.153 m) — the floor geometry genuinely extends there. Ruled out.

A third hypothesis (low `reflectance="0.05"` on the floor's `grid` material picking up the sky via a Fresnel-like effect at the shallow near-camera viewing angle) was tested directly: re-rendering with reflectance forced to 0 left the band completely unchanged. Ruled out.

**Diagnosis:** MuJoCo's near-clipping plane. `model.stat.extent` (auto-computed from the scene's overall bounding size, dominated by the floor's `size="40 40"`, i.e. 80x80 m against a ~45 m track) = 18.51. `vis.map.znear` (unset in the MJCF, so MuJoCo's default) = 0.01. The absolute near-clip distance is their product: `18.51 x 0.01 = 0.1851 m`, matching `frustum_near` read directly from `mjvGLCamera` to 8 significant figures. Any ground point closer than this along the camera's view axis cannot be rasterized and falls through to the skybox. Swept the ray-cast row by row: the crossing from real-ground to past-near-clip lands at row 182, one pixel from the empirically measured artifact boundary (row 181, identical across 25 poses spanning every curvature bin and lateral/heading offset in the sampling envelope — a fixed camera-geometry effect, not pose-dependent). Rows 182-239 — **37% of the M1 crop's kept height (rows 80-240)** — are skybox in every one of the 4000 rendered training images.

**Why the fix is not the floor's `size`:** shrinking the floor to something proportionate to the track (e.g. `15 15`) would shrink `stat.extent` and the near-clip proportionally, appearing to fix this — but only as a side effect of the floor's size feeding MuJoCo's auto-computed extent. It would silently regress the moment the floor is resized again for any other reason (a wider track, added scenery, a different loop), with no error or warning, since nothing ties the fix to the actual cause. The direct fix is `<visual><map znear="..."/></visual>` (or an explicit `<statistic extent="..."/>`), which decouples the near-clip from scene scale entirely and states the real constraint (how close the camera needs to see) rather than an indirect one (how big the floor happens to be).

**Verified, not assumed, how much this actually buys back:** rendering with `znear="0.002"` (`near = 0.002 x 18.51 = 0.037 m`) removes the artifact completely within the visible frame, not partially — real, lit ground renders all the way to the bottom row (row 239, ray distance 0.153 m, comfortably beyond the new 0.037 m near-clip). This is a stronger result than initially assumed when this ADR was scoped (a rough estimate of "~5 cm of near-field ground recovered" turned out to undersell it substantially once actually measured) — a one-line MJCF change fully eliminates a defect present in 100% of rendered images, not a partial mitigation.

**Decision:** Do not apply the fix now. `data/dataset_v0`'s 4000 images are already rendered; changing the MJCF and re-rendering is worth bundling with the v1 track work (ADR-11's finding 5 already calls for a v1 track with continuous curvature), not spending a second full render pass on the v0 geometry that's being replaced anyway. M2's crop was moved to rows 80:182 instead (`perception/dataset/cnn_input_config.json`) to exclude the artifact from the current dataset without touching the MJCF or re-rendering.

**Consequence:** the crop fix (rows 80:182, not 80:240) is a stopgap specific to v0; it does not carry forward automatically if v0 is regenerated with different camera parameters. When the v1 track forces a re-render, apply `<visual><map znear="0.002"/></visual>` (or a value derived the same way, verified the same way — don't reuse this number without re-measuring against v1's own `stat.extent`, which will differ from 18.51 once the floor/track size changes) to the MJCF directly, and the crop can revert to using the full available row range.

---

## ADR-13 — `bridge_node.py` stamps with wall-clock time, not simulation render time: a contract §3 conformance fix

**Context:** `docs/lane-state-contract.md` §3 specified render-time semantics for `header.stamp` at M1, before any dataset generation started — *"header.stamp is the simulation time at which the camera frame was rendered, propagated end to end... Not the publish time, and not VM wall-clock time"*, precisely to make message age computable without the Mac/VM clock-skew error ADR-3/ADR-4 already found once. The M3 kickoff investigation (contract audit + loop timing prerequisites) checked whether the implementation actually does this and found it does not: `bridge_node.py`'s `_process_frame` stamped every outgoing message with `self.get_clock().now().to_msg()` — the VM's own wall clock at ZeroMQ-receipt time — while `protocol.py`'s wire format already carries `t_sim` (`sim_server.py`'s `data.time`, MuJoCo's own simulation clock, encoded via `encode_state(seq, t_sim, ...)`), decoded into `header['t_sim']` on the VM side but never read for the stamp. This was not a new design question; it was un-implemented §3.

**Diagnosis, why this stayed unnoticed:** the bug doesn't produce an obviously wrong age — VM-receipt time is only a few milliseconds behind true render time under normal operation (the Mac→VM transit is short), so age computed from the wrong clock still *looks* small and plausible. It systematically drops the Mac→VM ZeroMQ transit time from every age estimate, silently, with no error — exactly the failure mode §4's staleness fallback exists to prevent, and exactly the kind of clock confusion §3 was written to rule out by construction.

**Decision:** Convert `t_sim` into a ROS `Time` and use it as `msg.header.stamp` in both `make_odom` and `make_image` (`carsim_bridge/carsim_bridge/bridge_node.py`), via a shared module-level `sim_time_to_stamp(t_sim)` — pure function of the decoded value, independently testable without a live node. `_process_frame` no longer computes a stamp itself; both message builders derive it from the `header` dict they already receive. Added `tests/test_bridge_node.py` asserting `make_odom`/`make_image`'s stamps derive from `header['t_sim']` and are *not* wall-clock-shaped (an epoch-time regression would produce a `sec` field north of 1.7 billion; a sim-time-correct one stays under 10,000 for any realistic sim run), so a future regression back to `self.get_clock().now()` fails a test rather than silently drifting the age computation again.

**Consequence:** every downstream consumer of `header.stamp` — `/carsim/odom`, `/carsim/image_raw`, and transitively `/lane_state` (`perception_node.py` propagates the image's stamp unchanged) — now carries true render time, matching §3 for the first time. `/carsim/latency_ms` (ADR-4's round-trip-sum figure) is unaffected — it was already computed from `t_pub`, not the message stamp. M3's delay-compensation and staleness-fallback logic can now trust `header.stamp` age as specified, not as approximated by VM-receipt time. Not verified live on the VM this session (no SSH access at the time of this fix — verified independently earlier in the M2 closing work, but that VM session has since ended); the regression test and a direct read of the fixed code are what this decision rests on until the next live run confirms it.

---

## ADR-14 — kappa's loss weight is 0, and `curvature` publishes as a hardcoded `0.0`

**Context:** this decision was made and shipped during M2 (the CNN training loss config, and `perception_node.py`'s publish logic), but was never recorded as an ADR — `results.md` and code comments cite "ADR-12" for it, and ADR-12 is entirely about the near-clipping/skybox crop artifact and never mentions kappa. Caught during the M3 kickoff investigation (`grep -n "kappa" docs/decisions.md` returns nothing) and corrected here: this entry documents the decision that already exists in the code, timestamped at the point the gap was found and closed, not backdated to when the decision was originally made.

**Reason (ADR-11 finding 3, `perception/model/kappa_transition_proximity.png`):** the point-wise Frenet `curvature` label is exact only at the vehicle's projection point; the preview window the camera can actually see (`L_usable = 2.36 m`, ADR-11) frequently spans a curvature discontinuity the label doesn't know about. `REFERENCE_TRACK` has 8 primitive joins around its 45.13 m loop, so `T · L_usable / total_length ≈ 42%` of the loop's arc-length carries a label that describes the vehicle's exact position, not what the camera sees ahead of it. Measured, not inferred: on straight samples, mean `|kappa_pred|` correlates at `r = -0.67` with distance to the next transition (0.023 beyond `L_usable`, 0.115 within it — a 5x gap), and per-component loss curves show kappa's *training* loss converging normally while its *validation* loss flatlines from ~epoch 5 — the network reads the road correctly and memorizes training-specific mappings that don't generalize, not a failure to learn at all.

**Options considered:**
1. *Train kappa anyway, publish its raw output.* Rejected: a kappa output that predicts curvature correctly on straights approaching a bend and near-zero once the bend actually starts would actively steer an MPC feedforward term off a straight line at exactly the point curvature is most needed — worse than publishing nothing, not merely unusable.
2. *Zero the loss weight, drop the kappa head entirely.* Rejected: the head costs nothing to keep in the architecture (the flatten→fc layers already exist for e_y/e_psi/confidence), and a future windowed-fit relabeling (item 3 of the M3 kickoff investigation — feasible without re-rendering, flagged in `control/README.md` open questions, not decided here) could retrain the same head without an architecture change.
3. *Zero the loss weight, publish a hardcoded `0.0`.* **Chosen.**

**Decision:** `training_config.yaml`'s `component_weights.kappa = 0.0` (the head trains on nothing, `component_losses` still logs its raw unweighted loss for monitoring only). `perception_node.py`'s `on_image` publishes `out.curvature = 0.0` unconditionally, never the model's raw head output, regardless of what that output happens to be for a given frame.

**Consequence:** `/lane_state`'s `curvature` field is a known constant on v0, not a signal — every downstream consumer (control, ADR-15) must treat it as absent rather than zero-valued-but-real, which is exactly what ADR-15 records for the MPC formulation. `perception_node.py`'s comments, `perception/model/results.md`, and `perception/README.md` cited "ADR-12" for this decision; corrected to cite ADR-14 (this entry) in the same pass that added it, since leaving a live mis-citation next to a newly-written correct one would be worse than the original gap.

---

## ADR-15 — MPC problem formulation: Frenet vs. body-frame tracking, and the cost of no curvature feedforward

**Context:** `/lane_state` publishes three scalars — `lateral_error`, `heading_error`, `curvature` — reconstructed by the contract (`docs/lane-state-contract.md` §1) into `y(x) = c0 + c1 x + c2 x^2`, `c0 = lateral_error`, `c1 = tan(heading_error)`, `c2 = curvature/2`. With `curvature` hardcoded to `0.0` (ADR-14), `c2 = 0` always: the reconstructed preview path is a straight line regardless of the vehicle's true position on the track.

**Options considered — Frenet error regulation vs. body-frame path tracking:**
1. *Frenet-frame error regulation* (drive `lateral_error`/`heading_error` to zero directly, curvature entering as a feedforward correction to the steering command).
2. *Body-frame path tracking* (reconstruct `y(x)` and track the quadratic as an explicit reference path in vehicle coordinates, curvature entering as a term in the path itself).

With `c2 = 0` on v0, these two formulations are **numerically identical** — the quadratic degenerates to `y(x) = c0 + c1 x`, a straight preview line either representation reduces to the same tracking problem. This is therefore not a performance decision (there is no performance difference to measure on v0) but an **evolvability** one: which formulation is cheaper to extend if a real curvature signal arrives later (ADR-14's item-3-flagged windowed relabeling, or a v1 continuous-curvature track).

**Decision:** Frenet-frame error regulation. Reason: it consumes `lateral_error`/`heading_error`/`curvature` directly as the three physical scalars the contract already guarantees (§1, §6 — "the message is always in SI units," no lookahead-point convention needed), with curvature entering the cost/dynamics as a feedforward term that's a no-op exactly when it's `0.0`. Body-frame path tracking would require re-deriving the quadratic's coefficients back out of the three scalars inside the controller (undoing the contract's own §1 "equivalence" transform) for no benefit while curvature stays zero, and would need re-deriving again the day it stops being zero. Frenet regulation changes by exactly one term (curvature feedforward going from a hardcoded no-op to a real value) when that day comes; body-frame tracking would need its reference-path reconstruction revisited.

**Cost of running without feedforward, computed:** the standard steady-state cross-track error of a proportional-only lateral steering law `delta = -K1 * e_y` (no curvature feedforward) tracking a path of constant curvature `kappa`, kinematic bicycle, wheelbase `L`: `e_y_ss = -L * kappa / K1`. At `R_min = 3 m` (`kappa = 1/3 = 0.333 1/m`) and `L = 0.26 m` (`sim/models/car.xml`, item 6 of the M3 kickoff investigation — front axle at `x=0.13`, rear at `x=-0.13`, cross-checked against `sim_server.py`'s hardcoded `WHEELBASE = 0.26`): `L * kappa = 0.0867 m`. No lateral-error gain has been tuned yet (M3 controller design not started), so `K1` is not a real number yet either — stating the formula with an illustrative `K1 = 1.0 (rad/m)` as a placeholder gives `e_y_ss ≈ -8.7 cm`, comparable to the lane's own half-width (`LANE_HALF_WIDTH = 0.4 m`, i.e. ~22% of it) on the tightest turn on this track. Because `e_y_ss` scales as `1/K1`, this number moves once a real gain exists; the formula and the `L * kappa = 0.0867 m` product are what should be recomputed against the tuned `K1`, not this illustrative figure re-cited as final.

**Consequence:** the MPC cost function and constraints should be written against Frenet-frame errors directly. `control/README.md` inherits `L_usable = 2.36 m` (ADR-11, re-derived against the actual crop in the M3 kickoff investigation) as the preview horizon bound this formulation's curvature feedforward term must never be evaluated beyond.

---

## ADR-16 — Kinematic, not dynamic, bicycle model

**Context:** the MPC's prediction model needs a vehicle model. A kinematic bicycle (no tire slip, geometric Ackermann relation between steering angle and turn radius) is simpler to formulate and solve in real time than a dynamic bicycle model (tire forces, slip angles, requires a tire friction model). The kinematic assumption is valid only while lateral acceleration stays well below the point tire slip angles become significant — an assumption that needs justifying against this vehicle's actual operating envelope, not assumed by default.

**Measured:** at `v = 1.0 m/s`, `R_min = 3 m` (the tightest turn on the track): `a_lat = v^2 / R_min = 1.0^2 / 3.0 = 0.333 m/s^2 = 0.034 g`. `sim/models/car.xml`'s wheel geoms declare `friction="1.5 0.005 0.0001"` (sliding coefficient `mu = 1.5`), giving a theoretical grip ceiling around `1.5 g` in the simulator — `0.034 g` is roughly 2% of that ceiling, not a binding constraint at this operating point.

**Decision:** kinematic bicycle model, for the operating envelope measured so far (`v <= 1.0 m/s` at `R_min = 3 m`). The relevant threshold for when this stops holding is not the simulator's tire-friction ceiling (`1.5 g` is far above any speed this vehicle scale would actually reach) but the standard engineering rule of thumb for kinematic-model validity — small tire slip angles, conventionally taken as holding up to roughly `0.3-0.4 g` lateral acceleration for a road vehicle, independent of surface `mu`, since the assumption being protected is geometric (no-slip steering) rather than a grip-limit test. At `R_min = 3 m`, `0.3 g` is reached at `v = sqrt(0.3 * 9.81 * 3) ≈ 2.97 m/s` — **roughly 3x the currently measured operating speed.**

**Consequence:** kinematic bicycle is justified for the speeds M3 is targeting. If later testing pushes speeds toward ~3 m/s on the `R_min = 3 m` turn (or a tighter turn is added), re-measure `a_lat` against this same `0.3-0.4 g` threshold before continuing to assume no-slip steering — this ADR's justification is speed-and-radius-specific, not a permanent property of the vehicle.

---

## ADR-17 — Cubic term rejected: window asymmetry makes `c3` unreliable on v0, independent of the kappa relabeling question

**Context:** `docs/lane-state-contract.md` §1 already rejected a cubic (`dkappa/ds`) term at M1, on the grounds that it "adds a noisy, low-value term to the path the MPC sees." The M3 kickoff investigation ran the numeric experiment that decision anticipated but hadn't yet measured: does `c3`, fit over the camera's actual visible window, carry real transition geometry, or is it a fit artifact?

**Measured (`REFERENCE_TRACK`, no CNN, no rendering):** fit quadratic and cubic `y(x)` in the vehicle frame over the item-4 visible window (ground distance 0.32-2.42 m, the actual crop's near/far bound, not a theoretical symmetric window) at 96 poses positioned so a primitive join falls inside the window, and 48 poses positioned so the window stays within a single primitive. Near-join mean `|c3| = 0.0232`; away-from-join baseline mean `|c3| = 0.0126` — a real difference (~1.8x), and the absolute RMSE improvement from adding `c3` is ~2x larger near joins (2.8 mm vs 1.4 mm).

**That baseline is not clean, and this is the deciding evidence:** an isolating check on a single pure arc (constant curvature, zero discontinuity anywhere in range) gives `c3 = 0.0439` fit over the actual camera window — comparable to or larger than several near-join samples — versus `c3 ≈ 0.0001` (numerically zero) for the identical pose fit over a window centered on the vehicle. The cause is geometric, not a bug: a circular arc's `y(x)` is an even function (zero odd-order coefficients) only when the fit window straddles the frame's own origin. The camera's actual visible window never does — the vehicle cannot see the ground directly under or near itself (ADR-12's near-clip), so the window is permanently offset from `x = 0`. Any smooth arc, join or no join, produces a nonzero `c3` under this windowing; the join signal (1.8x) sits inside a noise floor of comparable magnitude that is a fixed property of the camera geometry, not something a different track or sampling strategy on v0 can avoid.

**Decision:** do not add a cubic term to the `/lane_state` contract, and do not attempt cubic relabeling of the existing dataset. This is independent of, and should not be conflated with, the separate question of whether a *quadratic* (kappa) windowed relabeling is worth doing (item 3 of the M3 kickoff investigation, feasible without re-rendering) — that decision is flagged, not made, in `control/README.md`'s open questions.

**Consequence:** confirms `docs/lane-state-contract.md` §1's original quadratic-only design under a direct measurement, rather than leaving it as an untested assumption. If a v1 track someday changes the camera mount (height/pitch) such that the visible window can be made more symmetric about the vehicle origin, this specific finding would need re-measuring against the new geometry — it is a property of this camera's window, not a permanent property of cubic fits in general.

---

## ADR-18 — Windowed-relabeled curvature is usable; supersedes ADR-15's "curvature unavailable" premise

**Context:** item 3 of the M3 kickoff investigation found `compute_lane_state`'s dependencies (`Track.point_at`/`heading_at`/`project`, `perception/dataset/geometry.py`, zero MuJoCo dependency) plus each sample's already-stored `x`/`y` are sufficient to relabel curvature for all 4000 samples without re-rendering. This ADR is that experiment, run to completion: relabel, retrain, measure, decide.

**Two mechanisms were tried; the task's own validation gate rejected the first before any dataset was touched.**

1. *Cartesian windowed quadratic fit* — `y(x) = c0 + c1 x + c2 x^2` fit to the true centerline in vehicle-frame coordinates over the camera's actual visible window (`[0.32, 2.42]` m ahead, item 4's re-derivation, not the theoretical `L_usable` bound). Validated away from any primitive join, where it should agree closely with `compute_lane_state`'s point-projection kappa (both describe the same constant-curvature ground truth there) — and did not: `41%` relative error on the `R=3m` arc, `13%` on `R=5m`, both with zero discontinuity present (a dead-straight segment fit exactly, `0%` — confirming the bias is specific to true curvature, not the off-center window in general). Cause: degree-4 (quartic) content in a circular arc's `y(x)` expansion leaks into the fitted quadratic coefficient over a window this size, worse for tighter curves. A weighting scheme was checked before concluding: it reduces the bias only by concentrating weight so heavily near the window's near edge that the fit degenerates into a point-curvature estimate there, at which point evaluating `track.curvature_at` directly at a forward-shifted `s` is simpler and more accurate than fitting anything. Per the investigation's own stop condition ("if they don't [agree], stop and report rather than proceeding, since it means the fit itself is wrong"), this was not carried further. Kept in `perception/dataset/windowed_relabel.py` as `windowed_lane_state`, a real, tested, documented negative result (`tests/test_windowed_relabel.py`, `xfail(strict=True)` on the two arc cases, not silently dropped) — not the method used.

2. *Curvature-space windowed averaging* — `windowed_curvature_average`: a weighted average of `track.curvature_at(s)` itself over the arc-length actually visible in the same window, no polynomial fit on position at all. This mechanism cannot inherit the failure above by construction: curvature is exactly constant along a pure arc, so averaging a constant (any weighting) recovers it exactly, not approximately. Validated: `0.00000000` diff away from any join, all three primitive types (straight, `R=3m`, `R=5m`) — a mathematical certainty for this method on a piecewise-constant-curvature track, not a favorable measurement. Near a join, the average is a convex combination of the two adjacent curvatures, and is therefore bounded by them by construction — checked at 4 offsets across all 8 joins (32 cases), holds unconditionally. This is the method used.

**Relabeled:** `perception/dataset/relabel_curvature.py` — all 4000 rows of `data/dataset_v0/labels.csv`. Base rows relabeled directly from their stored `x`/`y`; mirrored rows derived by negating the *new* source row's value, matching `generate_dataset.mirror_row`'s existing sign convention — not recomputed independently, since mirrored rows share `x`/`y`/`heading` exactly with their source (`mirror_row`'s own docstring), so an independent recomputation would silently drop the sign flip. Original point-wise labels preserved at `data/dataset_v0/labels_v0_pointwise.csv` before any overwrite. Verified: mirror sign relationship exact on all 2000 mirrored rows (`|new + source| < 1e-9`); all 11 non-curvature fields byte-identical on a 200-row spot check; kappa distribution went from 5 discrete values (ADR-11 finding 4) to 217 unique values as a side effect, still bounded within `[-1/R_1, 1/R_1]`.

**Retrained:** kappa's loss weight restored to `1.0` — the original, pre-ADR-14 value, confirmed via git history (`loss.py`'s first version, commit `d2d81b5`, had no per-component weighting at all: an unweighted mean over `e_y`/`e_psi`/`kappa`, i.e. implicit weight `1.0` each) rather than guessed. Otherwise identical config to the ADR-14 baseline (60 epochs, `training_config.yaml` `config_hash=4ba7402eaef9`).

**Measured** (`perception/model/analyze_adr18_retrain.py`, full dataset — not test alone; ADR-9's per-primitive stratification puts every test sample within ~0.6 m of a transition by construction, so test alone cannot represent "away from any join" — `n=3600` valid samples, `1508` near-join / `2092` away-from-join, `dist_to_next_transition <= L_usable=2.356 m`):

| Method | Near-join MAE (1/m) | Away-from-join MAE (1/m) | Ratio |
|---|---|---|---|
| Published today (hardcoded `0.0`) | `0.1317` | `0.1379` | `0.96` |
| ADR-14 checkpoint's own raw kappa (untrained) | `0.7228` | `0.7120` | `1.02` |
| **ADR-18 retrain (kappa weight `1.0`)** | **`0.0247`** | **`0.0137`** | **`1.80`** |

`81.3%` improvement over the published-today (zero) baseline at the near-join zone; near/away ratio `1.80`, under the `~2x` usability bar this investigation set going in. Both criteria met clearly, not marginally. (The ADR-14 checkpoint's own raw kappa is shown only to make explicit why it isn't a fair "before" — an untrained head is worse than publishing zero, which is exactly why ADR-14 hardcoded zero in the first place, not a baseline to beat.)

**Corroborated by training dynamics, independent of the final-MAE comparison:** kappa's validation loss converges smoothly across all 60 epochs (`0.1097` at epoch 1 to `0.0049-0.0051` by epochs 50-60, plateaued) — no flatline, unlike the original point-wise-label training's overfitting signature that motivated ADR-14 (`perception/model/loss_curves_ADR14_pointwise_kappa0.png`, frozen copy; the live `perception/model/loss_curves.png` now reflects this retrain instead).

**No regression on the other three outputs** (test split, in-distribution/interpolation only — ADR-11 finding 5, same caveat as every other test-split number in this project): `e_y` MAE `0.0219` → `0.0216` m, `e_psi` MAE `3.41` → `3.32` deg, confidence accuracy `0.9948` → `1.0000`, confidence invalid recall `0.9444` → `1.0000`. All four moved in the improving direction — plausibly training-run noise rather than a real effect of the added loss term, not claimed as significant, only as "not worse."

**Decision:** kappa is usable via windowed-relabeled curvature. `training_config.yaml`'s default is restored to `kappa: 1.0`. **This supersedes ADR-15's premise that curvature is unavailable.** ADR-15 is not edited (append-only) — its Frenet-vs-body-frame evolvability framing and its no-feedforward cost calculation (`e_y_ss = -L kappa / K1`) should be read as historical context for a premise that no longer holds, not current guidance: curvature feedforward is now available, at the accuracy measured above.

**Not done, deliberately, deferred:** `perception_node.py` still publishes `curvature=0.0` unconditionally — ADR-14's hardcoded output is untouched — and the MPC feedforward term and every file under `control/` are untouched. Flipping the published output and wiring a real feedforward term into the controller is a control-integration decision for a separate, later task, once this ADR has been reviewed. This ADR establishes that the retrained signal is accurate enough to justify that integration work; it does not perform the integration.

**Consequence:** the retrained checkpoint is at `perception/model/checkpoints/lane_cnn_width1.0_best.pt`; the ADR-14 baseline is preserved at `lane_cnn_width1.0_best_ADR14_kappa0_baseline.pt` for comparison. `data/dataset_v0/labels.csv` carries windowed-relabeled curvature going forward; `labels_v0_pointwise.csv` preserves the original point-wise labels. `perception/README.md`'s kappa sections were updated to point at this ADR and at the frozen pre-ADR-18 loss-curve evidence rather than the live `loss_curves.png`, which now shows a different run. `physical_metrics.py`'s `format_physical_report` and `train.py`'s `results.md` boilerplate, both previously hardcoded to assert "kappa untrained, loss weight 0" unconditionally, were made conditional on the run's actual `component_weights` — caught while writing this ADR's results section, not a pre-existing test failure.

**Artifacts:** `perception/dataset/windowed_relabel.py`, `perception/dataset/relabel_curvature.py`, `perception/model/analyze_adr18_retrain.py`, `tests/test_windowed_relabel.py`, `perception/model/loss_curves_ADR14_pointwise_kappa0.png`, `data/dataset_v0/labels_v0_pointwise.csv`, `perception/model/checkpoints/lane_cnn_width1.0_best_ADR14_kappa0_baseline.pt`.

---

## ADR-19 — MPC problem formulation, finalized: body-frame path tracking, NLS cost, DARE terminal cost

**Context:** ADR-15 chose Frenet-frame error regulation over body-frame path tracking specifically because `curvature` was hardcoded to `0.0` (ADR-14) — the two formulations were numerically identical, and Frenet regulation needed no reference-path reconstruction for a benefit that didn't exist yet. ADR-18 removed that premise: curvature is now a real, trained, non-zero signal. This ADR records the formulation decided against that changed premise, with its own verification of what ADR-18 changed.

**Decision: body-frame path tracking**, reversing ADR-15's choice. Reason, not a restatement of ADR-15's: an MPC with a genuine multi-step preview wants the reference path's *shape* evaluated across the whole horizon, not a single feedforward scalar at one instant — which is what Frenet regulation's "curvature as a feedforward correction" would give. Body-frame tracking instead reconstructs `y(x) = c0 + c1 x + c2 x^2` (`docs/lane-state-contract.md` §1) directly from the OCP's own parameters and evaluates it at every predicted point along the horizon, giving the controller the path's curvature *ahead*, not just *now*. With `c2` genuinely non-zero (ADR-18), this is no longer "no benefit" — it's the entire point of having a multi-step horizon at all.

**`L_usable` re-verified, not assumed to carry over:** `L_representable = R_min * atan(1) = 3.0 * atan(1) = 2.356194 m`, unchanged. This depends only on track geometry (`R_min`, untouched by ADR-18) and the camera crop (`cnn_input_config.json`, also untouched — ADR-18 changed training targets, not camera geometry or track radii). `L_resolvable`/`L_separable` are pure functions of the same two things. `L_usable = 2.356 m` holds.

**State, input, parameters** (`control/mpc/model.py`): kinematic bicycle, no slip (justified in ADR-16 for this vehicle's measured operating envelope). State `x = [X, Y, psi, delta]` in a body-fixed frame anchored at the vehicle's own pose at the start of the horizon (`X=Y=psi=0` at `t=0`) — not world coordinates, which is what lets the predicted trajectory and the reference `y(x)` share the same frame with no transform. Control `u = [ddelta]` (steering *rate*, not angle): gives the OCP direct authority over how fast `delta` moves, and makes `delta` a state the cost/constraints act on smoothly. Parameters `p = [c0, c1, c2, v]`, identical across all shooting nodes — one `/lane_state` measurement evaluated at many horizon points, one speed, not per-node values. Dynamics: `Xdot = v cos(psi)`, `Ydot = v sin(psi)`, `psidot = (v/L) tan(delta)`, `deltadot = u`, `L = 0.26 m` (`sim/models/car.xml`, cross-checked against `sim_server.py`'s `WHEELBASE`, M3 kickoff item 6).

**Cost structure** (`control/mpc/ocp.py`): `NONLINEAR_LS`. Stage residual `y = [e_lat, e_psi, delta, ddelta]` in raw physical units, `e_lat = Y - (c0 + c1 X + c2 X^2)`, `e_psi = psi - atan(c1 + 2 c2 X)` evaluated at the predicted `X` — the body-frame-tracking residual this decision exists for. **Weight normalization method:** `W = diag(1/envelope^2)` per term (`1/LANE_HALF_WIDTH^2`, `1/POS_HEADING_RANGE^2`, `1/DELTA_MAX^2`, `1/DELTA_DOT_MAX_PLACEHOLDER^2`) — a residual sitting exactly at its physical envelope boundary contributes unit cost regardless of units, the same normalization *philosophy* as `perception/model/targets.py`'s `E_Y_SCALE`/`E_PSI_SCALE`/`KAPPA_SCALE`, applied to the weight rather than the residual (mathematically equivalent: `(r/s)^2 == r^2 (1/s^2)`; kept this way so the residual expression itself stays simple). **Terminal cost:** DARE (`scipy.linalg.solve_discrete_are`) on the closed-loop error dynamics `[e_lat, e_psi, delta]` linearized about `e_lat=e_psi=0`, small `delta`, at a single nominal speed (`v=1.0 m/s`, matching ADR-16's reference speed) — `e_lat_dot = v e_psi`, `e_psi_dot = (v/L) delta`, `delta_dot = u`, discretized with a first-order Euler hold at `Ts` (an approximation specific to this linearization; the OCP's actual stage dynamics use full nonlinear ERK4 integration, not Euler). `Q`/`R` for the DARE are the same normalized weights as the stage cost. acados does not support a speed-varying terminal cost without a materially more involved parametric-Riccati setup — out of scope here, noted as a limitation, not silently assumed away.

**Constraints:** hard on `delta` (`±0.6 rad`, `car.xml`'s own steering joint range — measured, not guessed). Hard-*placeholder* on `ddelta`: **`±2.0 rad/s`, UNMEASURED.** No steering rate limit exists anywhere in `car.xml` (the position actuators have servo gains `kp`/`kv`, not a hard rate limit — confirmed in the M3 kickoff investigation item 6, which already flagged this needs a bench test). `2.0 rad/s` is a deliberately conservative guess (a full `-0.6`→`+0.6` sweep would take `≥0.6 s`), chosen so a wrong value fails safe (too slow, not too fast) rather than a number that will quietly start looking authoritative. `control/mpc/params.py` carries a `TODO(bench test)` on this constant, and a follow-up task has been flagged separately (not an ADR — this is an implementation detail pending a measurement, not an architecture decision) so it doesn't silently become "the real number" without that bench test. Soft (slacked) on `e_lat` at `±LANE_HALF_WIDTH`: a receding-horizon controller should be able to command its way back toward the lane if briefly pushed past the edge within the horizon, not report infeasible.

**Horizon: `Ts = 40 ms`, `N = 30`** (`T_preview = N Ts = 1.2 s`). Both bounds, with numbers: `v_max = L_usable / (N Ts) = 2.356194 / 1.2 = 1.9635 m/s` — the speed ceiling this horizon choice imposes, given `L_usable`. At the current reference speed (`v = 1.0 m/s`): `N Ts v = 1.2 m`, comfortably under `L_usable = 2.356 m` (≈51% of it) — margin, not a tight fit.

**The static lateral bias formula no longer applies.** ADR-15's `e_y_ss = -L kappa / K1` was a steady-state result for a proportional-only law with *no* curvature feedforward — a constant bias correction for a constant disturbance. With curvature now entering as a genuine parameter feeding a proper preview term evaluated across the whole horizon (this ADR's cost structure, not a single feedforward scalar), that premise — feedback only, no preview — no longer holds. The formula isn't wrong, it's answering a question this formulation doesn't ask anymore; ADR-15's number should be read as historical, same status ADR-18 already gave the rest of ADR-15's premise.

**Verified** (`tests/test_mpc_model.py`, casadi-only, Mac-testable; `tests/test_mpc_ocp.py`, acados_template-only, VM-only — same `pytest.importorskip` skip pattern as `test_perception_node.py`/`test_bridge_node.py`, ADR-1): model integration (RK4, quarter-turn arc reproduces `R = L / tan(delta)` within `rel=1e-3`; straight-line case). OCP builds without error. Solve status `0` on all three required fixed `(c0,c1,c2,v)` cases — straight (`c0=c1=c2=0`), tight arc away-from-join (`kappa=1/R_min`, `windowed_curvature_average` agrees with this exactly per ADR-18), tight arc near-join (`kappa` blended per `windowed_curvature_average` at a pose `0.5 m` before the straight→R=3m join — the exact near-join scenario ADR-18 measured, not an arbitrary blend) — each at `v=1.0 m/s`. **All 6 checks pass**, run live on the VM (acados' compiled core + codegen, ADR-1's VM-only ROS2/heavy-toolchain boundary applies here too). Output plausibility (does the resulting trajectory make physical sense, tuning of the soft-constraint/DARE weights against real closed-loop behavior) is explicitly a separate, later sanity-check task — this ADR only establishes that the formulation is well-posed and solvable, not that it's tuned.

**Consequence:** `control/mpc/model.py`, `control/mpc/params.py`, `control/mpc/ocp.py` are the formulation going forward. `nlp_solver_type = 'SQP'`, not `SQP_RTI` — the RTI preparation/feedback split is a later decision, needing a bench measurement of its own before it goes in this log (this ADR does not make that call). `control/README.md`'s open-questions section, which described the kappa relabeling question as undecided, is now stale against ADR-18 and needs updating separately.

**Artifacts:** `control/mpc/model.py`, `control/mpc/params.py`, `control/mpc/ocp.py`, `tests/test_mpc_model.py`, `tests/test_mpc_ocp.py`.

---

## ADR-20 — `DELTA_DOT_MAX` measured: 5.2 rad/s, replacing ADR-19's unmeasured placeholder

**Context:** ADR-19 hard-constrained the MPC's steering-rate control input (`ddelta`) at `DELTA_DOT_MAX_PLACEHOLDER = 2.0 rad/s` — explicitly flagged there as an unmeasured, deliberately conservative guess, not a real number, with a `TODO(bench test)` on the constant in `control/mpc/params.py` and a follow-up flagged separately rather than blocking the OCP formulation on it. No steering rate limit exists anywhere in `sim/models/car.xml` (the position actuators declare `kp`/`kv` servo gains, a closed-loop tracking behavior, not a hard rate cap) — this gap was first raised in the M3 kickoff investigation (item 6) and carried forward unchanged through ADR-19. This ADR is that follow-up measurement, run to completion.

**No hardware exists to bench-test** (ADR-1: this project is sim-only on the current hardware setup), so the measurement is the next best thing available: the simulated position actuator's own closed-loop step response, using the real `kp=15`/`kv=0.5` gains and `steer` joint `damping=0.4` already in `car.xml` — the actual servo model any sim-tested controller is subject to, not a separately-assumed one.

**Method** (`tools/steering_rate_step_response.py`, deterministic, no randomness): load the full vehicle (not an isolated joint), let it settle under gravity onto the ground first — steering has to work against whatever ground-contact scrubbing resistance a real turn-in-place would also produce, not a frictionless bench rig — command the steering actuators to `-DELTA_MAX`, let that settle, then step the command to `+DELTA_MAX` (car.xml's full `±0.6 rad` range) and record `steer_fl`'s joint position/velocity every simulation timestep (`0.002 s`) until settled. `steer_fl` and `steer_fr` tracked identically throughout (symmetric by construction, confirmed to `<1e-6 rad` at every recorded step) — a cross-check, not an assumption.

**Measured:** using a standard 2%-settling-time criterion, the full sweep (`1.2 rad`) settles in `0.2308 s`, giving `DELTA_DOT_MAX = 1.2 / 0.2308 = 5.1996 rad/s`, rounded to **`5.2 rad/s`** — 2.6x the old placeholder. A 10-90% rise-time-based figure (`7.45 rad/s`) and a half-sweep repeat (`-0.6 -> 0.0`, `t_98% = 0.2255 s` vs. the full sweep's `0.2308 s`, agreeing to ~2%) were both checked as consistency probes: the system behaves close to linear time-invariant, as the PD-servo model predicts, so the settling-based figure isn't an artifact of the particular sweep size chosen.

**Caveat, measured and reported rather than glossed over — and this applies to `5.2 rad/s` itself, not only to the peak figure below:** `car.xml`'s position actuators have no `forcerange` (`actuator_forcelimited` is `False` for `a_steer_fl`/`a_steer_fr`) — the simulated servo has unlimited torque/current. Peak instantaneous `|qvel|` right after the step reaches `18.95 rad/s` at `t=0.006 s`, roughly 3.6x the settling-based figure — an obvious modeling artifact (no real actuator delivers unlimited instantaneous torque), not a usable capability estimate, and explicitly not what `DELTA_DOT_MAX` is set to. But the same unlimited-torque idealization also inflates the 2%-settling figure the constant *is* set to: settling time in a PD-controlled second-order system depends on how much torque is available to arrest the swing, not only on how fast it starts, and this simulated servo has infinite torque available throughout the whole transient, not just at the initial instant. A torque-limited real servo — the kind any actual hardware would be — would settle *more slowly* than this, not just peak lower. **`DELTA_DOT_MAX = 5.2 rad/s` is therefore an upper bound produced by an idealized, torque-unlimited actuator model, not a conservative estimate of what a real servo could sustain.** It replaces a placeholder that was *guessed* conservative; it is not itself measured conservative, and should not be read as such until checked against a torque-limited model or real hardware.

**Decision:** `control/mpc/params.py`'s `DELTA_DOT_MAX_PLACEHOLDER` is renamed `DELTA_DOT_MAX` (dropping the placeholder suffix now that it carries a measured value, matching `DELTA_MAX`'s own naming) and set to `5.2`. `control/mpc/ocp.py` and `control/mpc/model.py` update their references and comments accordingly (`W_U`, the `ddelta` box constraint, and the docstrings that previously flagged this as unmeasured). This is still a **simulated**, not hardware-validated, measurement — same regime-specific status ADR-16's kinematic-model justification carries: valid for what was actually measured (this servo model, this vehicle, ground-contact included), not a permanent property of a real actuator. Unlike ADR-16's case, though, this one is not just unvalidated — it is a known-optimistic upper bound (unlimited actuator torque, see caveat above), so `5.2 rad/s` should not be read as a safe number to use unmargined until either a torque-limited re-measurement or real hardware says otherwise.

**Consequence:** `control/README.md`'s open-questions section, which listed this as a pending measurement alongside the acados RTI preparation/feedback split, is updated to move this item to "Resolved" — only the RTI split remains open. No other formulation change: `DELTA_DOT_MAX`'s new value flows into `W_U` and the `ddelta` constraint bounds exactly as `DELTA_DOT_MAX_PLACEHOLDER` did before, per ADR-19's existing cost/constraint structure — this ADR changes a measured input to that structure, not the structure itself.

**Artifacts:** `tools/steering_rate_step_response.py`, `control/mpc/params.py`, `control/mpc/ocp.py`, `control/mpc/model.py`.

---

## ADR-21 — Terminal cost fix: curvature-aware equilibrium, replacing ADR-19's unconditional `delta=0` target

**Context:** ADR-19's terminal cost residual was `[e_lat, e_psi, delta]` against `yref_e = [0, 0, 0]` — a fixed target of `delta=0` at the end of every horizon, regardless of the reference path's curvature. ADR-19's own verification (6/6 checks) only tested solve status and build correctness on three fixed cases, not the shape of the resulting trajectory. A follow-up sanity-check task (8 fixed lane-state cases, `control/mpc/sanity_check.py`) found the real consequence: on a curved reference, predicted `delta` rose to a correct mid-horizon peak (tracking the path) and then rolled back off toward `0` by the terminal step — because `0` is the wrong terminal target on a curve. The true terminal equilibrium is `delta_eq = atan(L kappa)`: at steady state, `e_psi_dot = (v/L) tan(delta) - v kappa = 0` requires `tan(delta) = L kappa`, not `delta = 0`. Independently reproduced via a standalone C++ executable (`control/mpc/cpp/`) loading the same generated solver outside Python — same numbers, confirming the bug wasn't a Python-side artifact.

**Fix** (`control/mpc/ocp.py`): the terminal residual's third component becomes `delta - atan(L kappa)` with `kappa = 2 c2` (`c2` from `model.p`, the same parameter `e_lat`/`e_psi` already use for their own path reference), `yref_e` stays `[0, 0, 0]`. This is a deliberate implementation choice, not a literal `yref_e = [0, 0, atan(L kappa)]`: acados' `NONLINEAR_LS` cost only accepts a constant numeric `yref`/`yref_e`, never a parameter-dependent one — the symbolic, parameter-dependent side is `cost_y_expr_e`, which is exactly the mechanism `e_lat`/`e_psi` already use for their own `X`-dependent reference. Folding the target into the residual is the only way to realize a curvature-varying target within acados' actual API, and keeps the same pattern already established for the other two residual terms rather than introducing a second one.

**DARE terminal weight matrix `P`: checked, not assumed, and left as-is.** The rigorous linearization about the new equilibrium `delta_eq = atan(L kappa)` (instead of about `delta=0`) changes the `e_psi`/`delta` coupling term in the linearized dynamics from `v/L` to `(v/L)(1 + (L kappa)^2)` (i.e. `sec^2(delta_eq)`, from Taylor-expanding `tan(delta)` about a nonzero point instead of zero). Computed both DAREs directly at this track's tightest curvature (`kappa_max = 1/R_min = 0.333` 1/m, `L kappa_max = 0.0867`): the resulting `P` differs by **0.26% (Frobenius norm) / 0.62% (max entry) / 0.46% (terminal cost value on a representative terminal error)** — smaller than other approximations this same computation already makes (Euler-vs-ERK4 discretization, a single nominal speed regardless of actual `v`). Additionally, acados requires `W_e` to be a fixed numeric matrix; a curvature-varying `P` would need the same parametric-Riccati machinery ADR-19 already ruled out of scope for a speed-varying one. `P` is kept kappa-agnostic (computed once, as before) on that basis — an examined approximation with a measured bound, not an unexamined one.

**Verified** (`control/mpc/sanity_check.py`, all 8 cases, VM, live acados solve): the 3 curvature cases now converge toward `atan(L kappa)` instead of rolling off toward `0` — tight-arc-away-from-join: `delta_end = 0.086479` vs `atan(L kappa) = 0.086451` (0.03% diff); tight-arc-near-join (`windowed_curvature_average` blend): `delta_end = 0.078046` vs `0.077842` (0.26% diff); combined offset+curvature: `delta_end = 0.073749` vs `0.086451` (14.7% diff — larger because this case also carries a `0.1 m`/`0.1 rad` initial disturbance competing for the same `1.2 s` horizon's correction budget, not a formulation defect; the trajectory still moves toward, not away from, the feedforward value). The 5 non-curvature cases are unchanged: `kappa=0` for all of them, so `atan(L * 0) = 0` exactly, making the new residual identical to the old one by construction — not merely assumed, a direct algebraic consequence, and confirmed empirically (the straight case's `delta` stays exactly `0.000000` through the full horizon). No saturation, sign correctness, and left/right symmetry (exact to 8 decimals) all continue to hold. C++ executable (`control/mpc/cpp/`, rebuilt against the new codegen — the content hash changed from `a3fa00e4` to `3d70c8ac` since changing `cost_y_expr_e` changes the OCP's structure) reproduces the tight-arc-away-from-join case exactly: mid-horizon `delta=0.085327`, terminal `delta=0.086479`, matching Python bit-for-bit; first applied `ddelta` matches to solver tolerance (`1.042250` vs `1.042248`).

**Consequence:** `control/mpc/ocp.py`'s terminal cost is the corrected formulation going forward. `control/mpc/cpp/main.cpp` and `CMakeLists.txt` updated to the new content hash; the stale `codegen_ocp_lateral_mpc_kinematic_bicycle_a3fa00e4/` directory removed. Weight/constraint tuning and closed-loop behavior remain explicitly out of scope here, same as ADR-19 — this ADR only fixes what the terminal cost's target *is*, not how strongly it's enforced.

**Artifacts:** `control/mpc/ocp.py`, `control/mpc/cpp/main.cpp`, `control/mpc/cpp/CMakeLists.txt`.

---

## ADR-22 — Cost weight tuning: isotropic `q_y`/`q_psi` scale to S=2, `DELTA_DOT_MAX` kept at the raw 5.2 rad/s

**Context:** ADR-21 fixed the terminal (then stage) cost's `delta` target but explicitly left weight tuning out of scope, on top of physically-normalized baseline weights (`q_y=1/LANE_HALF_WIDTH^2=6.25`, `q_psi=1/POS_HEADING_RANGE^2=4.0`, `r_delta_dot=1/DELTA_DOT_MAX^2`) that had never themselves been tuned against closed-loop behavior. This ADR is that tuning pass, run against `control/mpc/closed_loop_sim.py` (perfect simulator-truth state, no perception) across four read-only diagnostic sweeps, each isolated via its own `code_export_directory` so production stayed untouched until this decision.

**`q_y` and `q_psi` are not independent knobs — they're coupled through the single steering DOF.** A `q_psi`-only sweep (multiplier on `q_psi` alone, `q_y`/`r_delta_dot` fixed) cut transition overshoot cleanly (~24% on peak `e_lat`, ~11% on peak `e_psi`, x1→x3, at both R=3m and R=5m joins) but measurably worsened lateral tracking's own steady-state plateau bias: `e_lat` bias grew +37% at R=3m and +44% at R=5m over the same range, while `e_psi` bias stayed flat. Mechanism: weighting heading-error convergence harder pulls control effort away from lateral convergence, since both residuals are driven by the same control input (steering). A follow-up isotropic sweep (`q_y` and `q_psi` scaled *together* by a common factor S, ratio held at `q_psi/q_y=0.64`) confirmed this is a real coupling, not a `q_psi`-specific artifact, but also that scaling both weights together claws back most of it: `e_lat` bias growth was roughly halved (+17.6% at R=3m, +25.8% at R=5m, S1→S3) for a similar overshoot reduction. Isotropic scaling, not `q_psi` alone, is therefore the right lever.

**`S=2` chosen** (`q_y=12.5`, `q_psi=8.0`, ratio unchanged at 0.64): cuts mean peak overshoot ~20% vs `S=1` at both join types (R=3m `e_lat` 0.0437→0.0349 m, R=5m 0.0246→0.0196 m) with no saturation risk in ordinary closed-loop driving (3-lap max `|ddelta|` stays 15.6% of `DELTA_DOT_MAX`) and no sluggishness (settling time visually unchanged across the whole S sweep — only overshoot *amplitude* changes, confirmed via overlay plots at both join sizes). The binding constraint against going further (`S=3`, or looser `r_delta_dot`) is the worst-case combined-disturbance scenario, not ordinary driving — see below.

**`r_delta_dot` (`W_U`) kept UNCHANGED, not loosened to x0.5.** A separate mini-sweep at baseline `q_y`/`q_psi` found loosening `r_delta_dot` also reduces overshoot (looser rate penalty lets the controller react faster) but trades off against a genuinely *sluggish* — not oscillatory — signature at the tight end: steady-state variance on the plateau grew up to 10x at `r_delta_dot` x4 (`e_psi` std 0.0003→0.0037 at R=3m), and the effect on overshoot runs the *opposite* direction from tighter `r_delta_dot`, which is why loosening looked attractive in isolation. Checked in combination with `S=2` (not assumed additive — verified): `S=2` alone drives case 6 to 83.9% of `DELTA_DOT_MAX`; `r_delta_dot` x0.5 alone (at `S=1`) drives it to 86.9%; combined, the two effects are close to *additive* (predicted 3.643+0.719+0.874=5.236 rad/s vs. observed 5.200, the difference explained by the hard bound clipping the true optimum) and land **exactly at 100% of `DELTA_DOT_MAX`** (5.200 rad/s) — no margin left. `r_delta_dot` stays at its original normalized value on that basis.

**A separate, deeper formulation limit was found during this tuning work, NOT fixed here and not a weight-tuning problem:** the closed-loop plateau bias doesn't come from delta's cost target (ADR-21 already fixed that at every node) — it persists because `ocp.py`'s tracking reference `y(x)=c0+c1x+c2x^2` is a quadratic *truncation* of the true circular arc `y=R-sqrt(R^2-x^2)`, which drops the quartic term. Verified directly: solving from exactly the "correct" equilibrium `[e_lat=0, e_psi=0, delta=delta_eq]` still produces a nonzero optimal `ddelta` (+0.0189 rad/s at R=3m), because the solver's own residual reads as growing across the horizon even when the vehicle is exactly on the true track. Confirmed to scale with horizon reach, not shrink with more preview: at `N=40` (x_max=1.6m) vs `N=30` (x_max=1.2m), the bias grew (R=3m `e_lat` -0.0208→-0.0244), the opposite of what a bug in delta's target would predict. This is bounded (a few cm/hundredths of a rad at this track's curvatures, see `control/mpc/ocp.py`'s own `_terminal_dare_matrix` and stage-cost comments for the full derivation) and out of scope for M3 — fixing it would need a higher-order or exact-geometry reference, a materially bigger formulation change, not a target-value or weight adjustment.

**`DELTA_DOT_MAX` stays at the raw measured `5.2 rad/s`, not margined to a candidate `3.1` (0.6x).** The margin was under consideration to account for the measurement's own idealization (ADR-20: unlimited actuator torque, uncalibrated PD gains) — a concern about the *constant itself*, separate from how hard any particular scenario drives it. Recomputing saturation against `3.1` for the tuning sweep showed it would already be exceeded at `S=1` (117.5%) — i.e. by the *pre-tuning baseline*, not something this tuning pass caused — which is precisely why conflating the margin decision with tuning results would have been the wrong move: it would mean deriving a safety margin from a sweep's worst case instead of from the measurement's actual uncertainty. Decided to keep `DELTA_DOT_MAX` raw and treat case 6's saturation at the chosen weights (83.9% of 5.2, not actually saturating) as acceptable, with the understanding that scenarios *can* legitimately drive it to saturation (as the rejected `r_delta_dot` x0.5 combination did, hitting exactly 100%): acados still returns solve status 0 and the command stays bounded at exactly the limit, not undefined or diverging — safe degradation, not a failure mode. Case 6's scenario (large simultaneous lateral+heading offset plus tight curvature) resembles a perception-dropout-recovery transient, already a separately-scoped future task; saturation there doesn't need to be engineered away by this ADR. `DELTA_DOT_MAX=5.2` remains explicitly a **sim-only idealized ceiling**, not a validated safety bound — re-characterize against real hardware in M4 before relying on it there (unchanged from ADR-20's own caveat, reaffirmed rather than silently carried forward).

**Verified**: all 6 `test_mpc_model.py`/`test_mpc_ocp.py` tests pass; all 8 `sanity_check.py` cases solve (status 0), symmetry exact, no saturation on the small-offset cases, case 6 at 83.9% of `DELTA_DOT_MAX` (matching the sweep's own S=2 prediction exactly); 3-lap closed-loop confirmation run (`control/mpc/closed_loop_sim.py --tag m3_baseline`) — zero solve failures, numbers matching the S=2 sweep point exactly; standalone C++ executable rebuilt against the new codegen hash (`3d70c8ac`→`3eb76065`, since the weight change alters the OCP's cost data) and cross-validated against Python's case 2 bit-for-bit (`delta` mid=0.083489, end=0.084619, first `ddelta`=1.103060 vs Python's 1.103058).

**Consequence:** `control/mpc/params.py`'s `W_E_LAT`/`W_E_PSI` now carry an explicit `_Q_ISOTROPIC_SCALE=2.0` factor over their normalized baseline; `W_U`/`DELTA_DOT_MAX` unchanged. `control/mpc/cpp/main.cpp`/`CMakeLists.txt` updated to the new hash. `control/README.md`'s open-questions section updated to reflect this closed item. Full closed-loop stability testing (sustained run) and ROS2 integration (`mpc_node`) are separately scoped follow-ups, not attempted here.

**Artifacts:** `control/mpc/params.py`, `control/mpc/cpp/main.cpp`, `control/mpc/cpp/CMakeLists.txt`, `control/mpc/closed_loop_sim.py` (steady-state-bias-by-kappa breakdown, `.npz` logging), `control/README.md`.

---

## ADR-23 — `perception_node` publishes real curvature; confidence threshold reviewed, unchanged

**Context:** ADR-14 hardcoded `perception_node.py`'s published `curvature` to `0.0` because kappa's loss weight was 0 — an untrained head's raw output is initialization drift, not a signal, and publishing it would look like real curvature to a downstream MPC feedforward term. ADR-18 retrained the model with a real, windowed-curvature-average-labeled kappa target (81.3% improvement over the published-zero baseline near curvature joins, no regression on the other three outputs) but deliberately deferred the actual publish-side flip as "a control-integration decision for a separate, later task." This is that task.

**Flip:** `perception_inference.py`'s `run_inference()` now denormalizes and returns kappa (previously called with a hardcoded `0.0` placeholder and discarded the head's real output entirely); `perception_node.py` publishes it as `curvature` instead of `0.0`. Verified end-to-end against the actual checkpoint (not just the unit tests' randomly-initialized fixture, which can only check finiteness): on valid, in-lane test-split samples, predicted kappa tracks the label closely (`+0.2` → `+0.159`, `-0.2` → `-0.182`, `0.0` → `+0.005`, all at confidence ≈1.0) — confirms the flip produces real, usable output, not just code that runs. Caught and fixed two stale citations to the wrong ADR number (`ADR-12` instead of `ADR-14`/`ADR-18`) in `perception_inference.py`'s docstring and `tests/test_perception_node.py`'s assertion comment while in this code. Also found and fixed: the VM's deployed checkpoint (`perception/model/checkpoints/lane_cnn_width1.0_best.pt`, git-ignored, a manual-scp deployment step) was still the **pre-ADR-18** file (hash mismatch confirmed, `md5sum` differed from the Mac's copy) — the flip would have published untrained kappa output in practice, despite the code itself being correct, until this was caught and the checkpoint re-synced.

**Confidence threshold (0.5) — reviewed as instructed, left unchanged.** Confidence is architecturally independent of kappa: a separate output head (`pred[:, 3]`), supervised by its own BCE loss against the dataset's own `valid` (in-lane) label (`perception/model/loss.py`), sharing only the backbone/FC-128 layer with kappa, not its gradient or target. ADR-18's own regression check already measured confidence didn't move when kappa was retrained (accuracy `0.9948→1.0000`, invalid recall `0.9444→1.0000`, both improving). No mechanism by which this flip would miscalibrate it, and no evidence found that it did. Separately, though: `0.5` itself has never been justified by any ADR or measurement since it was first set (commit `63c5840`, 2026-08-31, a bare default with no stated reasoning) — a pre-existing gap, not created by and not the task of this flip to close. Left as a flagged open question, not fixed here.

**Verified:** `tests/test_perception_inference.py` (Mac-testable) and `tests/test_perception_node.py`/`tests/test_mpc_ocp.py`/`tests/test_mpc_model.py`/`tests/test_mpc_node.py` (VM) all pass — full `tests/` run on the VM: 112 passed, 2 pre-existing unrelated failures (a camera-rendering test needing an OpenGL/X11 context this VM doesn't have, and a dataset-file-not-present test — both environment gaps, neither touching perception or control code), 7 skipped (missing gitignored dataset files, expected), 2 xfailed (by design, `windowed_relabel`'s documented negative result).

**Consequence:** `perception/README.md` updated (Results table, Limitations' ADR-18 addendum, `perception_node` section, "What v1 changes" section) to stop describing curvature as always-zero. Two pre-existing, unrelated bugs found while doing this work are flagged as separate follow-ups, not fixed here: `perception_node.py`'s own "age at publish" telemetry has been silently computing a meaningless value since ADR-13 (mixes `t_sim`-based `header.stamp` with wall-clock `self.get_clock().now()` with no offset calibration — solved correctly for `mpc_node`'s own needs in ADR-24, not yet ported back here); and `ros2 run` cannot launch either `perception_node` or `mpc_node` directly (colcon's generated console-script shebang is always the system Python, not the `--system-site-packages` venv both nodes actually need) — both nodes have only ever been exercised via pytest's direct-import harness or manual `python3 -m` invocation, never a real `ros2 run`.

**Artifacts:** `carsim_bridge/carsim_bridge/perception_inference.py`, `carsim_bridge/carsim_bridge/perception_node.py`, `tests/test_perception_inference.py`, `tests/test_perception_node.py`, `perception/README.md`, `perception/model/checkpoints/lane_cnn_width1.0_best.pt` (VM re-sync, not tracked in git).

---

## ADR-24 — `mpc_node`: `/lane_state` → acados MPC → `/carsim/cmd`

**Context:** `control/mpc/ocp.py`'s solver has been validated open-loop (`sanity_check.py`, standalone C++) and closed-loop against perfect simulator-truth state (`closed_loop_sim.py`, ADR-21/ADR-22) but had no ROS2 integration — `control/README.md`'s own open questions listed this as the explicit next step. This ADR is that node, built in `carsim_bridge` (not a new package: `control/` has no `package.xml`/`setup.py`, and `dummy_controller_node.py`'s own docstring already says *"il sera remplacé par le noeud MPC"* — this replaces it in the graph, though both remain registered for now).

**Reuses `control/mpc/ocp.py`'s solver as-is** — `build_ocp`/`solve_fixed_reference`, built once at node startup, no parallel OCP construction. `(c0, c1, c2)` from `/lane_state`'s `lateral_error`/`heading_error`/`curvature` directly (the same equivalence transform `docs/lane-state-contract.md` §1 and `reconstruct_local_path` already use); `v` from `/carsim/odom`'s `twist.twist.linear.x` (confirmed body-frame forward speed — MuJoCo's `<velocimeter>` sensor convention, `sim/models/car.xml`'s `imu` site, no transform needed).

**No steering-angle feedback exists anywhere in this ROS2 graph.** Unlike `closed_loop_sim.py` (reads MuJoCo's `qpos` directly), there is no joint-state topic. `delta`'s state estimate is this node's own last-commanded value (updated from the solver's own predicted `x[1]` state each successful solve — the same `x[1]`-not-integrated-`u0` pattern `closed_loop_sim.py` already uses), not a measurement. This ignores real actuator lag (the position servo settles in ~0.23s, ADR-20) — an accepted, flagged simplification for M3, not solved here.

**Delay compensation (ADR-13's `t_sim` fix, used for the first time) needed a clock-offset calibration this project didn't have.** `header.stamp` is `t_sim`-relative (`bridge_node.py`'s `sim_time_to_stamp`, small numbers, not epoch time) and no node in this graph sets `use_sim_time`, so `self.get_clock().now() - header.stamp` — which is exactly what `perception_node.py`'s own existing age telemetry already (silently, wrongly) computes — mixes two incompatible clock domains into a meaningless multi-year number, not a millisecond-scale age. `mpc_node` instead tracks a running minimum of `wall_now_ns - stamp_ns` across all messages seen (a proxy for the clock's constant offset: if the sim runs in realtime, only real pipeline latency should vary message-to-message, never negative) and reports age as the excess over that minimum — offset-agnostic, correct, converges after the first message (which reads `age=0` by construction, a documented cold-start artifact). The compensated `x0` is a forward Euler propagation of `[0,0,0,delta_est]` by the measured age at constant `(v, delta)` (control during the delay window is unknown), landing at the vehicle's estimated current pose in the SAME body frame `(c0,c1,c2)` is expressed in — not a re-zeroed `x0` that implicitly assumes no motion since capture.

**Solve-failure fallback: decay toward `delta=0`, not repeat-last.** Repeating a stale command indefinitely commits to whatever `delta` was in effect when solving broke, for an unknown reason, on an unknown state; decaying toward a straight wheel over a few cycles (`FALLBACK_DECAY=0.7`/cycle) is a universally-safe default regardless of cause, closer to how a real ADAS safe-state degrades. Deliberately minimal — solver-failure only, not stale/invalid-`/lane_state` handling (`docs/lane-state-contract.md` §4's own fallback spec, a separate, already-flagged next ticket).

**Longitudinal command is `closed_loop_sim.py`'s own non-authoritative PI, reused exactly, not reinvented** — ADR-19: this OCP does not control speed.

**Verified:** 6 new tests (`tests/test_mpc_node.py`) — construction (a real acados solver, not mocked, matching `test_mpc_ocp.py`'s own philosophy), a fixed-message smoke test, straight-line zero-steering, curvature feedforward converging toward `atan(L·kappa)`, the fallback decay branch (isolated via monkeypatching `solve_fixed_reference`, since a real solver failure isn't reliably reproducible from a hand-picked input), and the clock-offset calibration. `colcon build --packages-select carsim_bridge` succeeds; the node starts, builds its solver, and spins cleanly when invoked directly (`python3 -m carsim_bridge.mpc_node`, venv sourced) — `ros2 run` itself doesn't work yet, a pre-existing packaging gap unrelated to this node specifically (see Consequence).

**Timing, measured in the actual node, not `closed_loop_sim.py`'s bypass-everything numbers:** 1200 real `on_lane_state()` cycles (real `LaneState` construction, real solve, real delay-compensation math, real `Twist` `publish()` through rclpy/DDS serialization, no live subscriber) sweeping a full lap's worth of `(c0,c1,c2)`: mean `0.367 ms`, p95 `0.722 ms`, p99 `0.876 ms`, max `1.602 ms`. Against the ~50 Hz/20 ms budget: mean uses **1.8%**, worst observed uses **8.0%** — comfortably fits, with large margin, even before the dedicated timing task's own more thorough measurement.

**Consequence:** `carsim_bridge/setup.py`'s `entry_points` and `package.xml`'s description updated; `requirements_vm.txt` backfilled with `casadi`/`mujoco`/`acados_template` (installed during the M3 OCP work and this session's diagnostics, never previously tracked there). `mpc_node` is not yet wired into the live chain (perception → MPC → bridge) — that, plus the two packaging/telemetry gaps found while building this (flagged as separate follow-ups, ADR-23's Consequence), are next.

**Artifacts:** `carsim_bridge/carsim_bridge/mpc_node.py`, `carsim_bridge/setup.py`, `carsim_bridge/package.xml`, `requirements_vm.txt`, `tests/test_mpc_node.py`.

---

## ADR-25 — `perception_node`'s age-at-publish telemetry ported onto `mpc_node`'s clock-offset calibration; extracted into shared `clock_utils.py`

**Context:** ADR-13 changed `bridge_node.py` to stamp `header.stamp` with sim-clock-relative time (`sim_time_to_stamp`), not wall-clock epoch time. `perception_node.py`'s own "age at publish" telemetry (`on_image`, `_report_distribution`) was never updated to match — it kept subtracting `self.get_clock().now()` (wall-clock epoch) from `msg.header.stamp` (sim-clock, small numbers) directly, mixing two incompatible clock domains into a huge, meaningless number instead of a millisecond-scale one. Flagged as a known follow-up in ADR-23's Consequence ("solved correctly for `mpc_node`'s own needs in ADR-24, not yet ported back here") and in ADR-24 itself. Diagnostics-only — it never touched `/lane_state`'s published content — so it stayed low-priority, but had been silently wrong since ADR-13 landed and was never caught live (ADR-13 itself was "not verified live on the VM").

**Decision:** Extracted `mpc_node.py`'s `_age_s` running-minimum offset calibration (ADR-24, point 2) into a shared `AgeCalibrator` class in a new `carsim_bridge/carsim_bridge/clock_utils.py`, and ported both nodes onto it — `mpc_node.py`'s `_age_s` now delegates to it instead of keeping a second, divergent implementation, and `perception_node.py`'s `on_image`/`_report_distribution` use their own `AgeCalibrator` instance the same way. Each node keeps its own instance (`self._age_calibrator`): the running minimum calibrates one stream's own offset and isn't meaningful shared across the two independent `header.stamp` sources (`/carsim/image_raw` for perception, `/lane_state` for MPC). Corrected the stale comments in `perception_node.py` and `tests/test_perception_node.py` that still described the pre-ADR-13 "bridge_node stamps with its own receipt-time wall clock" behavior.

**Verified:** new `tests/test_perception_node.py::test_age_calibration_handles_sim_clock_vs_wall_clock_offset`, a direct port of `tests/test_mpc_node.py`'s equivalent test — confirms a `sec=5`-style sim-relative stamp (nowhere near wall-clock epoch time) no longer produces a huge age, both at first observation (the documented `age=0` cold-start artifact) and after calibration has a baseline. `tests/test_bridge_node.py` needs no equivalent: `bridge_node.py` never mixes clock domains itself — `/carsim/latency_ms` is computed from `P.now() - header['t_pub']`, both ZeroMQ-side timestamps in the same domain, and `header.stamp` is only ever written there (`sim_time_to_stamp`), never diffed against wall-clock time.

**Consequence:** `perception_node.py`'s `/tmp/perception_node_vm_stats.md` age figures and its 2 s heartbeat log are meaningful again. Not yet reverified live on the VM (the same caveat ADR-13 itself carries — no SSH access at the time of this fix). No change to `/lane_state`'s published fields.

**Artifacts:** `carsim_bridge/carsim_bridge/clock_utils.py`, `carsim_bridge/carsim_bridge/perception_node.py`, `carsim_bridge/carsim_bridge/mpc_node.py`, `tests/test_perception_node.py`.

---

## ADR-26 — `ros2 run` fixed for venv-dependent nodes: shell wrapper via `data_files`, not `console_scripts`

**Context:** `ros2 run carsim_bridge mpc_node` and `ros2 run carsim_bridge perception_node` both failed with `ModuleNotFoundError` (`casadi`, `torch` respectively), even with the `ackerman_ros2` venv sourced before `colcon build` and before `ros2 run`. Diagnosed, not guessed: the generated executables at `install/carsim_bridge/lib/carsim_bridge/{mpc_node,perception_node}` both had a hardcoded `#!/usr/bin/python3` shebang, regardless of which interpreter was active at build time. Root cause traced to `colcon` itself: `which colcon` resolves to `/usr/bin/colcon` (apt-installed, own shebang `#!/usr/bin/python3`) — sourcing the venv never shadows it, since `colcon` isn't also installed inside the venv, so every setuptools console-script `colcon build` generates inherits *colcon's own* interpreter, not whatever venv happens to be active in the calling shell. This affects any future node needing venv-only packages, not just these two — `bridge_node`/`dummy_controller_node` were unaffected only because their dependencies (`zmq` via `python3-zmq`, `rclpy`) are all apt-resolvable, needing no venv at all.

**Fix:** `perception_node` and `mpc_node` no longer go through `setup.py`'s `entry_points`/`console_scripts` — removed from there entirely. Instead, two small shell scripts (`carsim_bridge/scripts/{perception_node,mpc_node}`) are installed verbatim via `data_files` to the exact same `lib/carsim_bridge/<name>` path `ros2 run` looks for regardless of build mechanism, each doing `exec "$VENV/bin/python3" -m carsim_bridge.<node> "$@"` (`$VENV` from `CARSIM_BRIDGE_VENV`, defaulting to `~/venvs/ackerman_ros2` — this project's one established VM venv, same single-developer-VM assumption `ACADOS_SOURCE_DIR` and friends already make). Being installed as data rather than generated by setuptools, nothing ever rewrites their shebang — this sidesteps the interpreter-inheritance problem structurally rather than patching the generated script after every `colcon build` (which would silently break again on the next build).

**A second, independent problem found and fixed along the way:** the first working build used `colcon build --packages-select carsim_bridge` without `--symlink-install`, which copies (not symlinks) the Python sources into `install/.../site-packages/`, breaking `perception_inference.py`'s and `mpc_node.py`'s `__file__`-relative "two levels up to the repo root" `sys.path` hack (the copied file's `__file__` no longer points anywhere near the repo root). Confirmed via a live `ros2 run` that reached `import casadi` successfully (proving the shebang fix itself worked) but then failed on `ModuleNotFoundError: No module named 'control'`. `--symlink-install` (already this project's convention for every prior build in this session) keeps the installed executable and the Python sources as symlinks back to the source tree, so the existing `sys.path` hack keeps working unchanged — not a new bug, a pre-existing assumption this fix's testing happened to exercise for the first time under a plain (non-symlink) build.

**Verified:** rebuilt clean (`--symlink-install`), confirmed the installed wrapper's shebang and content are byte-identical to the checked-in source (untouched by the build). Live `ros2 run carsim_bridge mpc_node` and `ros2 run carsim_bridge perception_node`, no venv sourced beforehand (only ROS2 itself) — both start, build/load correctly (`mpc_node`: real acados codegen+compile; `perception_node`: real checkpoint load), and spin cleanly until killed by the test harness's own timeout, not by an import error. Full `tests/` suite re-run on the VM as part of this verification: 112 passed, 2 pre-existing unrelated failures (no OpenGL/X11 context; a missing gitignored dataset file — neither touches this fix or ADR-23/24/25's changes), 7 skipped, 2 xfailed — incidentally also the first live-VM confirmation of ADR-25's clock-offset calibration, which that ADR's own text flagged as not yet reverified live.

**Consequence:** `carsim_bridge/setup.py`'s `entry_points` now lists only `bridge_node`/`dummy_controller_node`; `mpc_node`/`perception_node` come from `data_files` instead. Any future node needing venv-only packages should follow the same `scripts/<name>` + `data_files` pattern, not `console_scripts` — worth a one-line note in `carsim_bridge`'s own setup if a fourth such node ever gets added, not written here since there isn't one yet.

**Artifacts:** `carsim_bridge/scripts/perception_node`, `carsim_bridge/scripts/mpc_node`, `carsim_bridge/setup.py`.

---

## ADR-27 — `mpc_node`'s perception-health fallback: stale/invalid `/lane_state` → safe state, orthogonal to solve-failure

**Context:** ADR-24 built `mpc_node`'s solve-failure fallback (`status != 0` → decay `delta` toward 0) but deliberately scoped it to solver failures only, flagging stale/invalid `/lane_state` handling as "the next, separately-scoped ticket per `docs/lane-state-contract.md` §4." This is that ticket. Confirmed before implementing, not assumed: `mpc_node` is the sole owner of the velocity/accel channel — it already computes `accel_cmd` itself via its own PI loop targeting `self.v_target` (ADR-24 point 4) and publishes it on the same `/carsim/cmd` `Twist` as steering; `bridge_node` only subscribes and forwards to the sim over ZeroMQ, never computes a command itself, and `dummy_controller_node` is the mutually-exclusive alternative controller (its own docstring: *"il sera remplacé par le noeud MPC"*), not a co-running one. So a `v=0` safe-state command has a real, already-existing channel to use — no new authority needed.

**Two independent trigger conditions**, checked every `/lane_state` message, before any solve is attempted:
- **Staleness**: `age_s > STALE_AGE_THRESHOLD_S` (0.15s), using the exact same `AgeCalibrator`-derived age already computed for delay compensation (ADR-24) — not a second age measurement. `/lane_state`'s nominal period is ~40ms (~25 Hz); 0.15s is ~3.75x that, generous enough to absorb ordinary jitter, tight enough to catch a real dropout within a handful of cycles. A starting value, not a measured one — picked at the low end of the task's stated 150-200ms range, consistent with this project's established convention (e.g. `DELTA_DOT_MAX_PLACEHOLDER`'s original reasoning) of failing toward triggering sooner, not later, until a dedicated dropout-scenario task tunes it against real observed behavior.
- **Invalidity**: `msg.valid == False` for `N_INVALID_CONSECUTIVE_THRESHOLD` (3) *consecutive* messages, not a single one. A lone low-confidence frame is expected sensor noise (even the trained model's own invalid-recall isn't 100% on every frame, `perception/README.md`) — reacting to one frame would false-trigger on ordinary operation. 3 consecutive is enough to distinguish a momentary ambiguous frame from an actual dropout while still catching one within ~120ms (comparable to the staleness threshold, so neither trigger dominates the other's response time).

**On trigger: no solve is attempted at all.** The input is already known untrustworthy — a "successful" solve against a stale or persistently-invalid reference would be confidently-computed garbage, worse than skipping it outright, not better. Applies the exact same `_decay_delta()` the solve-failure path uses (refactored into one shared method during this task — previously inline in the solve-failure branch — so there is one implementation of "steer toward straight," not two that could quietly drift apart) plus forces the longitudinal PI's target to `0.0` for that cycle only, reusing the existing PI/gains rather than a second braking mechanism.

**Recovery is deliberately NOT special-cased.** There is no sticky "in safe state" flag: health is evaluated fresh every message from `age_s`/`msg.valid` alone, so the next fresh-and-valid message simply doesn't meet either trigger condition and flows straight back into the normal solve path, using whatever `self.delta_est` decayed to (and whatever `self.v_meas` naturally settled to, via the same PI's own braking effect during the unhealthy period) as `x0` — a stopped, straight-wheeled vehicle is an ordinary MPC initial condition, not a special state needing a ramp back up. Stated explicitly per the task's own instruction, as a documented design choice rather than something that happens to fall out of not having written a ramp.

**Verified**, 5 new tests (`tests/test_mpc_node.py`, 11 total in that file now): a fresh/valid message is unaffected (explicit check, not just inferred from other tests passing); a message stamped a full second "earlier" than an already-calibrated baseline reads as ~1s stale and triggers (decay confirmed, `n_solves` unchanged, and — with odometry seeded nonzero first — the published `linear.x` goes negative, confirming `v_target=0` actually took effect as braking, not just "no acceleration"); a single invalid message does not trigger (still solves normally); `N` consecutive invalid messages does trigger, with the subtlety that the first `N-1` calls solve normally too (the count has to *reach* the threshold, not just be nonzero — a test-writing mistake caught and fixed during this task, not a code bug: my first version of the test wrongly asserted zero solves across all `N` calls); and recovery resumes a real solve on the very next message, immediately. Full suite re-run on the VM: 117 passed (up from 112 — the 5 new tests), same 2 pre-existing unrelated failures, 7 skipped, 2 xfailed.

**Consequence:** `mpc_node.py`'s `on_lane_state` now health-gates before solving; `_decay_delta()` is the one shared fallback primitive both ADR-24 and this ADR call. `STALE_AGE_THRESHOLD_S`/`N_INVALID_CONSECUTIVE_THRESHOLD` are both explicitly flagged first-guess constants, not final — real tuning is the dedicated dropout-scenario task's job, not this one's. The full perception → MPC → bridge chain is still not wired end-to-end; that follows now that both this and ADR-26's `ros2 run` fix are resolved.

**Artifacts:** `carsim_bridge/carsim_bridge/mpc_node.py`, `tests/test_mpc_node.py`.

---

## ADR-28 — ONNX export approach for the perception CNN (M4)

**Context:** M4 requires an ONNX export of the perception CNN ahead of INT8 quantization. A read-only investigation confirmed export feasibility and surfaced blocking dependency gaps on both the Mac and the VM.

**Decision:**
- **Exporter:** the dynamo-based exporter (`torch.onnx.export(dynamo=True)`), not the legacy TorchScript path. It reuses the `torch.export` tracing already verified safe (clean op histogram, eager-vs-exported diff `0.0`), and is PyTorch's forward-supported path.
- **Opset:** pinned explicitly to opset 20 (dynamo's resolved default) rather than left at `None`. Compatibility against the pinned ONNX Runtime version is re-verified in task 3.
- **Axes:** batch fixed at 1, matching the real single-frame deployment path on the robot. H/W is structurally fixed at 80×160 by `fc1.in_features=1600` and cannot be made dynamic.
- **Outputs:** export only the `(N,4)` prediction head. `b3_features` is dropped from the graph — it is not consumed by `perception_node` today.
- **Standardization:** stays outside the graph per NFR-8, unchanged — the export script traces `forward()` as-is.
- **Placement and versions:** export and validation run on the Mac only. `onnxruntime==1.23.2` is pinned on both machines (added to `requirements-sim.txt` and `requirements_vm.txt`); the Mac additionally gets `onnx==1.23.0` and `onnxscript==0.7.2` (added to `requirements-sim.txt` only). This avoids the numpy 1.26.4 → 2.5.3 upgrade the full `onnx` package would force on the ROS2 venv via `ml_dtypes`.
- **Provenance:** the checkpoint md5 (`44d7c52202ba013cd86a7c12b971d402`, independently confirmed by reproducing ADR-18's metrics) is embedded as `metadata_props` in the exported ONNX file and recorded here, since no md5 of record existed anywhere before.
- **Artifact tracking:** `.onnx` files are added to `.gitignore` (only `*.onnx.tmp` was excluded before), consistent with the existing checkpoint exclusion — regeneration is documented in the M4 pipeline write-up (task 7) instead.

**Consequence:** nothing can run yet — `onnx` is absent on both machines; installing the pinned versions above is the first implementation step, not part of this investigation. Pillow differs between Mac (12.3.0) and VM (10.2.0); whether that affects preprocessing output bit-for-bit is unverified and matters for task 3's equivalence tolerance, not this export step.

---

## ADR-29 — ONNX export equivalence: the difference is float32 noise, tolerance set per output

**Context:** FR-14 requires PyTorch and ONNX Runtime outputs to coincide within tolerance; ADR-28 left the check, and the tolerance, to this task. Measured on the real checkpoint (md5 `44d7c52202ba013cd86a7c12b971d402`) over **all 4000 images** of `data/dataset_v0`, not a sample: 1508 near a curvature transition (`dist_to_next_transition <= L_usable`, ADR-18's definition, 41.8% of the loop), 2092 away from one, 400 off-lane. The same preprocessed tensor goes into both backends. Mac (Apple M1), torch 2.13.0, onnxruntime 1.23.2 (CPU provider), opset 20 — which loads and runs, closing ADR-28's compatibility check. Note that every test and val sample is near-transition or off-lane (ADR-9's split): a test-split-only comparison would never have exercised the away-from-transition case.

**Measured** (absolute difference on the network's own outputs: normalized units, confidence as a logit):

| Output | max | mean | max near | max away | max off-lane | max, physical |
|---|---|---|---|---|---|---|
| e_y | `6.56e-7` | `6.07e-8` | `4.17e-7` | `6.56e-7` | `3.80e-7` | `2.6e-7 m` |
| e_psi | `3.24e-7` | `6.81e-8` | `2.98e-7` | `3.24e-7` | `3.20e-7` | `1.6e-7 rad` |
| kappa | `3.58e-7` | `7.04e-8` | `3.58e-7` | `3.58e-7` | `3.28e-7` | `1.2e-7 1/m` |
| conf logit | `7.15e-6` | `9.61e-7` | `4.77e-6` | `4.77e-6` | `7.15e-6` | — |

No dependence on transition proximity, no discrete jumps (max is at most 2.8x the 99th percentile on every output), and no `valid` flag flips at the 0.5 confidence threshold (the closest sample sits 0.15 away from it).

**Source: float32 rounding in general, not BatchNorm fusion specifically.** The expectation going in was that the exporter's BatchNorm-into-Conv fusion would explain most of the difference. It does not. Mean difference on e_y: fusion alone (PyTorch, fused vs unfused) `5.7e-8`; change of runtime alone (an ONNX export that keeps BatchNorm, vs PyTorch) `5.2e-8`; both together (the shipped file) `6.1e-8`. The other outputs behave the same way. Any change to the order of float32 evaluation produces the whole magnitude, so removing fusion would not shrink it. The exporter's fused weights match PyTorch's own fusion to about one float32 rounding step, and the two fully-connected layers' weights are bit-identical to the checkpoint. Against a float64 evaluation of the same network, neither backend is the inaccurate one: ONNX's mean error is slightly lower than PyTorch's on all four outputs (e_y `4.4e-8` vs `4.6e-8`), and their maxima are within about 10% of each other, in both directions. Also measured: ONNX Runtime's output depends on its intra-op thread count (up to `3.0e-7`, logit `2.9e-6`, one thread vs default), while PyTorch's did not (1 vs 4 threads, identical). Bit-exactness is therefore not a usable criterion.

**Decision:** per-output absolute tolerance — **e_y `4e-6`, e_psi `5e-6`, kappa `4e-6`, conf logit `7e-5`** (physically `1.6e-6 m`, `2.5e-6 rad`, `1.3e-6 1/m`). Rule: the geometric mean of two measured bounds, rounded to one significant figure.
- Noise envelope, the largest difference across every legitimate float32 variant measured (ONNX Runtime at 1, 2, 3, 4, 6 and 8 threads, fusion on and off, either runtime): `6.6e-7`, `5.7e-7`, `5.5e-7`, `9.5e-6`. This includes variants measured once during the investigation that the committed script does not repeat.
- Smallest injected export defect, BatchNorm's epsilon dropped in the last conv layer only (250 images): `2.8e-5`, `3.7e-5`, `3.3e-5`, `5.6e-4`.

That leaves at least 6x on each side. With that same defect injected at export time, the committed test fails on all four outputs.

**Preprocessing across machines: not part of this tolerance, and still open.** Both backends receive the identical tensor in one process, so a Pillow or numpy difference cannot reach this comparison; padding the tolerance for it would only blunt the test. The separate question is whether the VM builds the same input tensor as the Mac. Version effect: ruled out on the Mac — Pillow 10.2.0 + numpy 1.26.4 (the VM's versions) against 12.3.0 + 2.2.6 give byte-identical decoded pixels, resized images and float32 tensors on all 4000 frames. Build effect (the VM's own Linux/aarch64 Pillow and numpy): not measured, the VM was unreachable. Open until the same stage-by-stage hash comparison runs there.

**Consequence:** FR-14's equivalence check passes on the Mac. `tests/test_onnx_equivalence.py` enforces the tolerance on 300 images (100 per bucket) and skips without the checkpoint, dataset or ONNX stack; `perception/model/verify_onnx_equivalence.py` repeats the full-dataset measurement. A new checkpoint, or a torch, onnxscript or onnxruntime upgrade, calls for re-running that script. Not covered: ONNX Runtime on the VM (installed per ADR-28, different CPU) has not been compared against anything. This is an FP32 equivalence bound, not an acceptance criterion for INT8.

**Artifacts:** `perception/model/verify_onnx_equivalence.py`, `tests/test_onnx_equivalence.py`.

**Update — VM preprocessing check, closing the open item above.** Run once the VM was reachable. All 4000 dataset frames were streamed from the Mac to the VM, which ran the repository's own `preprocess.py` (byte-identical file on both machines, as is `cnn_input_config.json`) under the Ubuntu apt builds `perception_node` loads (`python3-pil 10.2.0-1ubuntu1.3`, `python3-numpy 1.26.4`, Python 3.12.3, Linux aarch64), compared with Pillow 12.3.0, numpy 2.2.6, Python 3.10.11 on the Mac. **Byte-identical on 4000/4000 frames at every stage:** decoded pixels, resized uint8 image, final float32 tensor. The same run with only the Mac side's standardization epsilon altered (`1e-6` to `1e-5`) reported 4000/4000 tensor mismatches, so the comparison does detect a difference. The node builds its image from raw `rgb8` bytes, not from a PNG: all dataset frames are RGB, and the existing tests asserting that path is byte-identical to the direct one pass on the VM (synthetic frames; the two real-image variants skip there). The VM therefore builds the same input tensor as the Mac, and the tolerance above is unchanged. This holds for these versions: a Pillow or numpy upgrade on either machine calls for repeating the comparison, which was a one-off script, not kept in the repository. Still not covered: ONNX Runtime inference on the VM.

---

## ADR-30 — INT8 static quantization: output layer kept in float, cost measured against ground truth

**Context:** FR-15 and FR-16 require an INT8 version of the perception CNN and a comparison with FP32 on accuracy, latency and size (closed-loop behaviour is a separate task). Decided before this entry: static post-training quantization with `onnxruntime.quantization.quantize_static()`, QDQ format, per-channel weights, applied to ADR-28's exported file. Everything below that is a parameter was measured on this model and dataset first.

**Data discipline.** Calibration draws from the train split only. Size, method and other choices were made on a selection set that never includes the test split: val (706 near-transition, 76 off-lane) plus 522 held-back train images away from any transition. Final numbers come from a report set: the test split (348 near, 36 off-lane) plus another 522 held-back train "away" images. The held-back sets exist because **val and test contain no away-from-transition pose at all** (a consequence of ADR-9's split: every valid val and test pose is within `L_usable` of a transition, at most 2.34 m and 0.75 m respectively); calibration never sees them, but the FP32 model did, in training. A render and its mirror twin always stay in the same set. Preprocessing is ADR-29's own code path.

**Finding: quantizing every layer is dominated by the last one.** The graph's single output tensor holds three regression values (about ±1.2) and the confidence logit (about -9 to +19), so one INT8 scale covers all four: with the range MinMax picks on 1000 images, `[-9.4, 18.7]`, the step is 0.11 normalized units, i.e. **44 mm for e_y** and 3.2 degrees for e_psi. Leaving only that 128→4 layer in float cuts the mean INT8-vs-FP32 e_y difference by 75% (12.2 → 3.1 mm); doing the same for any other single layer changes it by at most a few percent. It also explains an odd result: with every layer quantized, accuracy got *worse* with more calibration images (e_y MAE delta +2.0 mm at 50, +3.4 mm at 1000), because a larger set meets a larger logit and coarsens the step.

**Decision:**
- **Output layer in float** (`nodes_to_exclude`), everything else INT8. The executed graph is 8 `QLinearConv`, 1 `QGemm`, 1 float `Gemm`.
- **Calibration method:** Percentile at 99.999 (ONNX Runtime's default, pinned). Lower e_y delta than MinMax at every size, and better than 99.9, 99.99 and 100. Entropy at the available defaults is a no-op: every scale and zero point identical to MinMax.
- **Activations:** `QInt8`. `QUInt8` gives bit-identical outputs and is 7-10% slower on this machine.
- **Calibration size: 500**, seed 0, train only: 188 near-transition, 262 away, 50 off-lane. Stratified, because a uniform draw from train would hold about 18% near-transition valid poses against the loop's 41.8% (ADR-18). Off-lane at its 10% dataset share.

**Calibration convergence** (selection set, INT8 minus FP32 MAE, mean ± std over 5 draws):

| Images | e_y (mm) | e_psi (deg) | curvature (1/m) |
|---|---|---|---|
| 50 | +0.07 ± 0.12 | -0.007 ± 0.002 | +0.00015 |
| 100 | +0.14 ± 0.15 | -0.008 ± 0.006 | +0.00020 |
| 200 | +0.16 ± 0.08 | -0.004 ± 0.003 | +0.00015 |
| 500 | +0.26 ± 0.08 | -0.004 ± 0.004 | +0.00014 |
| 1000 | +0.25 ± 0.08 | -0.000 ± 0.003 | +0.00012 |

The e_y delta stops moving at 500 and the spread between draws roughly halves after 100. The whole size effect is under 1% of the FP32 error (24.7 mm on this set), so size matters far less than which layers are quantized. The slightly lower delta at 50 was not chosen: it is noisier, and picking it would be picking the luckiest number.

**Accuracy against ground truth** (M2's `physical_metrics()` and ADR-18's curvature `mae()`; the FP32 figures on the test split reproduce M2's `results.md`):

| Set | Model | e_y MAE / p95 (mm) | e_psi MAE / p95 (deg) | curvature MAE (1/m) | confidence accuracy |
|---|---|---|---|---|---|
| near transition (test, 348) | FP32 | 21.59 / 53.05 | 3.319 / 7.538 | 0.0214 | 1.000 |
| | INT8 | 22.09 / 55.56 | 3.271 / 7.438 | 0.0219 | 1.000 |
| | INT8, every layer | 24.49 / 63.60 | 3.382 / 7.638 | 0.0227 | 1.000 |
| away (held back, 522) | FP32 | 15.11 / 40.47 | 0.989 / 2.511 | 0.0136 | 1.000 |
| | INT8 | 15.47 / 39.50 | 1.025 / 2.569 | 0.0136 | 1.000 |
| | INT8, every layer | 19.25 / 46.63 | 1.221 / 3.005 | 0.0146 | 1.000 |
| off-lane (test, 36) | all three | — | — | — | 1.000 |

No `valid` flag differs between FP32 and INT8 on any set. As in ADR-11 finding 5, these are in-distribution numbers, not generalization.

**Systematic shift: present, small.** On near-transition e_y, and on e_psi and curvature in both buckets, the mean signed INT8-FP32 difference keeps its sign across all 5 calibration draws, so it belongs to the quantized network rather than to the images chosen. Away-from-transition e_y changes sign between draws: noise. Sizes are at most 2.4% of the FP32 error for that output: e_y `-0.36 mm` near transitions (`+0.06` away), e_psi `-0.009` and `-0.006` degrees, curvature `+0.0001` near and `-0.0003` away.

**Tail: the thing to watch.** Per frame, INT8 differs from FP32 in e_y by 2 mm at the median and about 10 mm at p95, but up to `45 mm` near transitions and `70 mm` away from them. Mirror twins show the same effect, so it is tied to image content, and these are mostly frames where FP32 was already weak. p99 error against truth barely moves (95 → 97 mm near, 81 → 83 mm away) and the near-transition maximum is unchanged (169 → 170 mm), but **the worst-case e_y error on the away set grows from 113 to 145 mm**.

**Latency — Apple M1 (ARM64, NEON) numbers, NOT Raspberry Pi 5 numbers.** ONNX Runtime CPU, batch 1, inference only (no preprocessing), n=1000 per model and setting after warm-up, on AC power. The machine was never idle (1-minute load roughly 3.5 to 7); the table is one of the quieter runs.

| Threads | FP32 mean ± std (ms) | INT8 mean ± std (ms) | median speed-up |
|---|---|---|---|
| default | 0.463 ± 0.046 | 0.160 ± 0.016 | 2.87x |
| 1 | 1.121 ± 0.019 | 0.376 ± 0.009 | 2.99x |

Across four runs the median speed-up was 2.87x to 3.09x with default threads and 2.98x to 3.03x with one. The INT8 median barely moved (0.157 to 0.158 ms, default threads); FP32's rose from 0.452 to 0.489 ms in the most loaded run. Read it as "about 3x".

**Size:** FP32 `1,707,307` bytes, INT8 `461,704` bytes, **3.70x** smaller (quantizing the last layer too would save under 1 kB more).

**Consequence:** `perception/model/quantize_onnx.py` writes the INT8 model (git-ignored, with checkpoint md5 and calibration settings in its metadata); `benchmark_int8.py` reproduces these accuracy, latency, size and convergence numbers; of the comparisons behind the choices, calibration method, activation accuracy and the every-layer variant are repeatable through its `--convergence` options, while the percentile values, the leave-one-layer-out test, the `QUInt8` timing and the per-draw check of the shift's sign were one-off runs. A new checkpoint or an ONNX Runtime upgrade calls for re-running both. Not covered: closed-loop behaviour, any Raspberry Pi figure, INT8 inference on the VM. The frame-to-frame differences and the longer tail are what the closed-loop comparison should look at.

**Artifacts:** `perception/model/quantize_onnx.py`, `perception/model/benchmark_int8.py`, `tests/test_quantize_onnx.py`.

---

## ADR-31 — Closed loop, FP32 vs INT8: no measurable tracking difference in nominal driving; the large-offset tail stays untested

**Context:** FR-16 requires the FP32/INT8 comparison to include closed-loop behaviour. ADR-30 measured static images only, and left a per-frame tail (worst-case e_y error on the away set 113 → 145 mm) for this comparison.

**Backend switch.** `perception_node` gains two ROS parameters, `backend` (`'torch'`, the default, or `'onnx'`) and `onnx_path`. An ONNX Runtime session is wrapped in `LaneCNN`'s calling convention, so `run_inference()` and preprocessing are the same code for both. `onnxruntime` is imported inside `load_onnx_model`, a deliberate exception to the imports-at-top convention: the default process must not load it (a test asserts this). Default behaviour is unchanged, startup log line included. An unknown backend, or `onnx` without a model file, refuses to start.

**Finding before running: the default sim no longer renders what the model was trained on.** Commit `a8535b5` (Sep 17) replaced the scene's light, after the dataset was rendered and after the M3 runs (Sep 14). The previous scene reproduces the dataset 2000/2000 frames byte for byte; the current one matches none. FP32 over the 2000 base poses, previous → current scene: e_y MAE near/away a transition 26.0/16.3 → 28.4/20.3 mm, curvature 0.026/0.014 → 0.031/0.023 1/m, off-lane views judged valid 1/200 → 25/200. INT8 behaves the same in both. **All runs below use the previous scene** (`git show a8535b5^:sim/models/car.xml`, passed with `sim_server.py --model`); live frames on the VM match it (mean pixel difference 0.35/255, against 9.4 for the current scene). The lighting is not changed by this entry. No other behaviour change on the headless path since M3 was found (the runtime diffs are log text, line splits, unused variables and viewer flags).

**Method.** M3's launch sequence, `chain_monitor.py --laps 24`, four arms back to back: FP32 PyTorch, FP32 ONNX Runtime, INT8 ONNX Runtime (ADR-30's model), FP32 PyTorch again. The FP32 ONNX arm separates the change of runtime from quantization; the two PyTorch arms give run-to-run noise, from that single pair. Mac on AC and kept awake, no sleep or display event, simulator real-time factor 1.00-1.01.

| 24 laps each | FP32 torch | FP32 ONNX | INT8 ONNX | FP32 torch (again) | M3 (Sep 14) |
|---|---|---|---|---|---|
| \|e_y\| mean (mm) | 17.11 | 17.04 | 17.22 | 17.27 | 17.2 |
| \|e_y\| p99 (mm) | 65.5 | 65.1 | 65.0 | 66.3 | — |
| \|e_y\| max (mm) | 68.1 | 67.8 | 67.5 | 68.7 | 68.9 |
| \|e_y\| max, away from transition (mm) | 58.7 | 58.6 | 57.5 | 58.8 | — |
| \|e_psi\| max (deg) | 5.39 | 5.39 | 5.36 | 5.40 | 5.81 |
| solve failures | 0 | 0 | 0 | 0 | 0 |
| invalid frames | 0 | 0 | 0 | 0 | — |
| staleness fallback warnings | 9 | 3 | 2 | 1 | 32 |

**The M3 baseline reproduces**, including its curvature near/far error ratio computed with M3's own split (nearest join < 2.42 m): 0.0184/0.0106 1/m, ratio 1.74, against M3's 0.0184-0.0186 / 0.0104-0.0112.

**INT8 is stable and its tracking is not distinguishable from FP32's.** Its mean |e_y| lies between the two identical FP32 runs; its p99 and maximum are slightly below all FP32 runs. Its *perception* error against truth is slightly worse (ADR-18 split, e_y near/away 31.70/13.40 mm against 31.43-31.51/13.12-13.16; curvature away 0.0104 against 0.0098 1/m), too little to show in tracking.

**Identical-frame replay.** The poses logged in the FP32 run (27,032) and in the INT8 run (27,022) were re-rendered, and both ONNX models run on the same frames: |INT8 - FP32| in e_y 1.8 mm mean, p99 at most 9.9 mm, maximum 14.9 mm, no frame above 20 mm, no `valid`-flag disagreement. Curvature has a signed offset of -0.0005 1/m on both pose sets, about 0.2% of the track's curvature. Replayed frames are close to, not identical to, the live ones (median 3.5 to 3.7 mm in e_y from what the node published: the pose is logged on receipt, not at capture).

**The tail is not tested, by construction.** Of 1414 dataset poses checked (valid, not used for calibration), the 21 where INT8 and FP32 differ by more than 20 mm all have |e_y| of at least 0.133 m; the closed loop never exceeded 0.069 m. These runs neither confirm nor refute ADR-30's worst case: it belongs to large-offset poses, which arise only in a disturbance or a recovery, and no current harness produces one. **Open.**

**Dropout test** (M3's 27 scripted trials, same scene): FP32 26/27, INT8 25/27, no solve failures. Every miss is the 140 ms staleness trial crossing the 150 ms threshold (age about 170 ms once the pipeline's own lag is added), the boundary case M3 documented. One versus two of three boundary trials is not a difference three repetitions can resolve.

**Timing on the VM, in the live chain** (median forward pass; not a Raspberry Pi): FP32 torch 3.7 and 3.3 ms, FP32 ONNX 2.0 ms, INT8 0.63 ms. ONNX Runtime's INT8 output on the VM is bit-identical to the Mac's (200 frames), which closes ADR-30's "INT8 inference on the VM" item.

**Consequence:** in this simulator and in nominal driving, INT8 shows no closed-loop cost. FP32 PyTorch stays the default. `control/mpc/compare_runs.py` reproduces the table and the replay from the run logs, which are on the VM (`~/m4_runs`), not in git. The launch script, the lighting comparison, the M3-split ratio, the tail-pose count and the dropout scoring were one-off scripts, not kept in the repository. Still open: the large-offset tail; the default scene's lighting; any Raspberry Pi figure; right turns, which this left-turn-only loop never exercises in closed loop.

**Artifacts:** `carsim_bridge/carsim_bridge/perception_node.py`, `carsim_bridge/carsim_bridge/perception_inference.py`, `control/mpc/compare_runs.py`, `tests/test_perception_inference.py`, `tests/test_perception_node.py`, `tests/test_compare_runs.py`.

---

## ADR-32 — The simulator's default lighting is the dataset's lighting again

**Context:** ADR-31 found that the default scene no longer rendered what the perception model was trained on, and worked around it by passing the earlier scene file by hand. A fresh clone therefore ran the model out of distribution.

**What diverged:** one light element in `sim/models/car.xml`. The dataset was rendered with a spotlight (MuJoCo's default light type; diffuse 0.9, specular 0.1, no ambient). Commit `a8535b5` (Sep 17) made it directional with ambient 0.3, diffuse 0.8, specular 0.2. The two compiled models differ in exactly four fields, all on that light. There is no separate data-collection scene: `render_dataset_images.py` and `sim_server.py` read the same file, so re-running the renderer after that commit would also have produced a different dataset.

**Since when and why:** a deliberate change "for the first MVP demo", committed with the chase camera. The spotlight really does leave the far track dark: mean brightness of the CNN's crop in the dataset is 65 of 255 within 3 m of the origin and about 20 beyond 6 m, on a track reaching 14.2 m. The change did not account for the model's camera reading the same light.

**Decision:** restore the original light. Not taken: keeping the bright light and regenerating the dataset and retraining (invalidates the checkpoint, the ONNX and INT8 files and the numbers in ADR-29 to ADR-31), or adding a second scene file for demos (a copy of the whole scene that can drift).

**Guard:** `tests/test_default_scene.py` pins the light, and where the dataset exists renders 40 of its poses, near to far, and compares them with the stored images. It failed on the demo light (9.4 of 255 on the first frame) and passes now.

**Verified**, same check before and after (2000 base dataset poses rendered with the default scene, FP32 model, M2's `physical_metrics()`):

| Default scene | before | after |
|---|---|---|
| frames byte-identical to the dataset | 0/2000 | 2000/2000 |
| off-lane views judged `valid` | 25/200 | **1/200** |
| e_y MAE near / away from a transition (mm) | 28.4 / 20.3 | 26.0 / 16.3 |

With `sim_server.py` started with no `--model`, a live camera frame on the VM is 0.35 of 255 from the dataset's scene and 9.36 from the demo-light one. **Closed loop**, 3 laps with every default, against the first 3 laps of ADR-31's two FP32 runs: |e_y| mean 17.28 mm (17.19, 17.27), max 68.46 (68.06, 68.65); perception e_y error near/away 31.56/13.19 mm (31.24-31.54 / 13.13-13.14); no solve failure, no invalid frame. Four staleness warnings, all within one 30 ms stall.

**Consequence:** the default sim is in distribution, so M3's and ADR-31's closed-loop results apply to it. The demo view is darker away from the start again. `docs/Robot_demo1.mp4`, linked from the README, was recorded under the demo light and no longer looks like what a clone shows. A brighter presentation scene must be passed explicitly with `--model` and never become the default. The model's sensitivity to lighting is not addressed: that needs lighting variation in the training data (ADR-11 finding 6).

**Artifacts:** `sim/models/car.xml`, `tests/test_default_scene.py`.

---

## ADR-33 — No pruning in M4 (recorded when the pipeline was documented)

**Context:** M4 optimized the perception CNN by INT8 quantization only. No entry in this log recorded why pruning was not part of it; the gap was found while writing the pipeline documentation, and this entry is dated to that point, not backdated. No pruning experiment was run, so nothing here is a measured comparison.

**Reasons:**
- The model was already small before any optimization: 417,940 parameters and 33.2 M MACs (`count_params`/`count_macs`), sized by hand in M2.
- INT8 alone gave a 3.70x smaller file and about 3x faster inference on the Mac (ADR-30) with no measurable closed-loop cost (ADR-31). In the live chain on the VM the INT8 forward pass takes 0.63 ms against a 40 ms camera period, so inference latency is not what limits this system.
- Zeroing individual weights does not make the dense convolution kernels of ONNX Runtime's CPU provider faster.
- Removing whole channels would change the architecture: retraining, a new export and calibration, and the closed-loop comparison again.

**Decision:** no pruning.

**Consequence:** what pruning would have gained on this model is unknown. Revisit if a target measurement (no Raspberry Pi figure exists yet) shows inference too slow, or if the model grows for a harder domain.

---

## ADR-34 — Model files are distributed as a GitHub Release; the dataset is regenerated, not distributed

**Context:** checkpoints, ONNX files and the dataset are git-ignored, so a fresh clone cannot run the chain. Measured while testing the reproduce steps on a fresh clone:
- The three dataset scripts rebuild `labels.csv` and `labels_v0_pointwise.csv` byte-identically and all 4000 images pixel-identically, on the Mac that made the originals.
- `train.py --skip-ablation` in that clone reproduced the checkpoint bit for bit (md5 `44d7c52202ba013cd86a7c12b971d402`, MPS, 8.3 min).
- The exported ONNX files carry node metadata with stack traces that include the exporting machine's home directory (75 lines in the FP32 file, 40 in INT8).

**Decision:**
- Release tag `models-v1` with four files: the checkpoint, the ADR-14 baseline checkpoint that `analyze_adr18_retrain.py` compares against, and the FP32 and INT8 ONNX files.
- `tools/prepare_release.py` builds the bundle. It removes the ONNX node metadata, requires bit-identical ONNX Runtime outputs on 20 random inputs, and rejects any file containing a home-directory path.
- SHA-256 sums are tracked in `docs/models.sha256`, so a download is checked against the repository and not against the release page.
- The dataset is not published.

**Consequence:** the released ONNX files are not byte-identical to the ones ADR-28 and ADR-30 measured (1,679,751 and 445,445 bytes against 1,707,307 and 461,704), only identical in outputs. Exact reproduction of the dataset and training has been checked on one machine only. A new checkpoint needs a new tag and new sums. The release itself has to be published by hand.

---

## ADR-35 — The demo video is re-rendered offline from a logged run

**Context:** the earlier demo video was recorded with the live viewer under a brighter light, which ADR-32 showed puts the model out of distribution. The dataset lighting is correct for the camera but leaves the far end of the track hard to see in an external view.

**Decision:** `tools/record_run.py` logs, on the VM, the camera frames perception received with odometry, lane state and commands. `tools/render_demo_video.py` then renders, on the Mac, a chase view from the logged poses with one added light. The inset shows the logged frames unchanged, and a caption burned into the video says which is which.

**Consequence:** the chase view is a visualization of a real run, not footage of what the simulator drew during it. The camera input is the real one. `docs/Robot_demo1.mp4` is no longer linked from the README.
