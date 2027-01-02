# Color Doppler Hard Veto and Topological Out-of-Distribution Detection for Long-Tail Anatomical Variations in AR-Guided Regional Anesthesia

**Authors:** [TODO: Author List]  
**Affiliation:** Benengda Medical, Wellness & Rehabilitation Research Institute (贝能达医养康研究院)  
**Target Venues:** MICCAI ASMUS Workshop / *IEEE Transactions on Biomedical Engineering (TBME)* (Manuscript Draft)  
**Source Repository:** https://github.com/natureLanguageQing/AR-Nerve-Block-3D  

> **Research & Compliance Notice:** The system and prototype described in this manuscript are intended strictly for scientific research, medical education, and phantom simulation verification. The software is **not** an approved clinical medical device and must **not** be used directly for human clinical needle guidance decisions.

---

## Abstract

**Objective:** Ultrasound-guided regional anesthesia (UGRA) suffers from two persistent challenges: (1) mental 2D-to-3D spatial fragmentation across operators at different bedside positions, and (2) overconfident false-negative errors of purely statistical AI segmentation models under long-tail anatomical variations—such as an aberrant artery piercing a nerve trunk or an ectopic nerve root.  
**Methods:** We present **AR-Nerve-Block-3D**, an open-source, edge-decoupled 3D ultrasound and WebXR augmented reality (AR) navigation framework anchored to a shared bedside `WorldAnchor` ($W$). To meet sub-2.0 mm navigation precision, the edge engine integrates closed-form N-Wire spatial calibration ($T_P^I$ via Kabsch SVD), MAD-robust needle tip pivot calibration ($\mathbf{t}_{\text{tip}}$), and normalized cross-correlation temporal synchronization with spherical linear interpolation (`PoseRingBuffer`). Crucially, we introduce a **physical-over-statistical safety architecture** combining: (i) motion-gated 3D Color Doppler Log-Odds accumulation with a **Hard Veto** (`VESSEL_NO_GO`) that strictly overrides statistical AI nerve predictions, (ii) a four-trigger **Topological Out-of-Distribution (OOD)** detector grounded in region-specific Anatomical Prior Graphs (APGs) and predictive entropy, (iii) a three-tier fail-safe state machine (`NORMAL` $\rightarrow$ `CAUTION_REVIEW` $\rightarrow$ `OOD_LOCKOUT`), and (iv) real-time 3D Signed Distance Field (SDF) needle lookahead monitoring.  
**Verification & Planned Evaluation:** Software unit and regression tests verify all calibration solvers, HSV Doppler extraction, real tracked `.igs.mha` replay, and safety state-machine behavior on simulated OOD scenarios (`11/11` tests passing). Quantitative benchmarks on public datasets (TUS-REC 2024, Kaggle Ultrasound Nerve Segmentation) and pulsatile agar OOD phantoms are specified with `[TODO]` placeholders pending hardware data collection.  
**Significance:** By enforcing deterministic physical Doppler constraints and topological priors above statistical neural networks, the proposed architecture prevents silent AI failure on rare, life-threatening anatomical variants while supporting synchronized multi-surgeon WebXR visualization.

**Index Terms—** Ultrasound-guided regional anesthesia, augmented reality, Color Doppler Hard Veto, out-of-distribution detection, anatomical prior graph, freehand 3D ultrasound.

---

## 1. Introduction

Ultrasound-guided regional anesthesia (UGRA) relies on real-time 2D B-mode and Color Doppler imaging to guide a needle toward peripheral nerve targets while avoiding adjacent arteries, veins, and pleura. Despite widespread adoption, two structural failure modes remain:

1. **Spatial and Multi-Operator Fragmentation:** Conventional 2D ultrasound presents a single thin cross-sectional slice, forcing clinicians to mentally reconstruct 3D neurovascular geometry and needle trajectory. Moreover, primary operators, contralateral assistants, and instructors observe the patient from disparate viewpoints, creating discordant hand–eye frames.
2. **Long-Tail Anatomical OOD Blind Spots in Statistical AI:** Modern deep segmentation frameworks such as nnU-Net [Isensee et al., 2021] and topology-aware losses such as clDice [Shit et al., 2021] achieve strong in-distribution accuracy on standard anatomy. However, peripheral neurovascular anatomy exhibits rare, high-consequence long-tail variations—including an aberrant artery (e.g., transverse cervical/dorsal scapular branch or lateral circumflex femoral branch) directly piercing a nerve trunk, or an ectopic nerve root displaced from its canonical interscalene groove. Purely statistical models trained on nominal distributions tend to suppress small anomalous vessels under strong anatomical priors, producing high-confidence false-safe outputs (`SAFE`) that expose patients to intravascular injection or nerve/pleural injury.

Prior open-source platforms such as the PLUS Toolkit [Lasso et al., 2014] standardized tracked ultrasound calibration and streaming, while recent freehand 3D ultrasound methods—including sensorless trajectory estimation [Prévost et al., 2018; DCL-Net, Guo et al., 2020] and large-scale optical-tracked benchmarks [TUS-REC 2024]—have advanced 3D reconstruction. Yet, integrating millimeter-level tracked calibration with deterministic **physical safety vetoes** and **topological OOD lockout** for multi-user WebXR guidance remains under-explored.

To address these gaps, we design and open-source **AR-Nerve-Block-3D** with four core contributions:
1. **Edge–WebXR Decoupled Architecture with Unified `WorldAnchor`:** Offloads ultrasound fusion, calibration, OOD detection, and 3D SDF computation to a Python edge node (`edge/server.py`) while streaming low-overhead navigation telemetry and 2D/3D overlays to lightweight WebGL/WebXR clients (`webxr/src/main.ts`), enabling multi-surgeon 6DoF alignment.
2. **Closed-Form Calibration & Temporal SLERP Pipeline (`edge/calibration/`):** Implements N-Wire spatial calibration ($T_P^I$), MAD-robust Pivot needle calibration, and cross-correlation temporal delay estimation with a quaternion SLERP `PoseRingBuffer`, governed by a composite root-mean-square (RMS) Target Registration Error (TRE) budget of $\approx 1.4\text{ mm}$.
3. **Motion-Gated Color Doppler Hard Veto (`edge/safety/engine.py`):** Filters probe-sweep flash artifacts via velocity gating ($\|v\| > 30\text{ mm/s}$) and accumulates 3D Doppler Log-Odds across frames, granting physically confirmed blood flow (`VESSEL_NO_GO`) absolute override authority over statistical AI predictions.
4. **APG-Driven Topological OOD Detection & Fail-Safe State Machine:** Evaluates cross-modal conflict, vessel-piercing centerline topology, 3D Mahalanobis ectopic displacement ($D_M^2 > 11.34$), and epistemic predictive entropy ($H > 0.42$) across five anatomical block configurations (`configs/priors/*.yaml`), driving `NORMAL` $\rightarrow$ `CAUTION_REVIEW` $\rightarrow$ `OOD_LOCKOUT` transitions alongside 8.0 mm forward-lookahead needle SDF warnings.

---

## 2. System Architecture & Coordinate Calibration

### 2.1 Edge–Client Decoupling and Unified World Coordinate Tree

Mobile WebXR headsets are constrained by thermal, memory, and 60–90 Hz frame-time budgets. Following the hardware-abstraction principles of PLUS Toolkit [Lasso et al., 2014], AR-Nerve-Block-3D decouples sensing/computation from rendering (`ARCHITECTURE.md`):

- **Acquisition & Simulation Layer (`edge/adapters/`):** Supports UVC/HDMI capture cards with pure-NumPy HSV Color Doppler separation (`extract_doppler_from_bgr` in `edge/adapters/video_capture.py`: `sat_min = 85`, `val_min = 60`, separating arterial `+1` and venous `-1` flow), tracked MetaImage replay (`RealMhaReplayAdapter` in `edge/adapters/mha_replay.py` parsing PLUS `.igs.mha` sequences), AprilTag 6DoF tracking interfaces (`AprilTagTrackerAdapter` in `edge/adapters/tracker_apriltag.py`), and a zero-hardware 3D phantom simulator (`PhantomSimulator` in `edge/adapters/simulator.py`).
- **Edge Safety & Reconstruction Engine (`edge/safety/engine.py`, `edge/server.py`):** Executes temporal pose alignment, 3D Doppler Log-Odds fusion, APG topological OOD evaluation, and 3D SDF needle proximity calculation, streaming JSON/base64 packets over WebSocket (`ws://host:8765/ws`).
- **WebGL / WebXR Client (`webxr/src/main.ts`):** Renders a skin Cutaway depth portal, live oblique 2D ultrasound slice (`CanvasTexture` / `DataTexture`), 3D Doppler/conflict voxel overlays, dual-surgeon 6DoF split-screen synchronization, and spatial audio alerts.

All spatial entities are registered to a rigid bedside reference target **`WorldAnchor` ($W$)** (`world_anchor_rig.scad`). An ultrasound pixel $[u, v]^T$ with physical pixel spacings $(s_x, s_y)$ maps to world coordinates via:
$$\mathbf{p}_W = T_W^P(t) \, T_P^I \, \operatorname{diag}(s_x, s_y, 1, 1) \, [u, v, 0, 1]^T$$
where $T_W^P(t)$ is the tracked probe pose at synchronized time $t$ and $T_P^I \in SE(3)$ is the calibrated image-to-probe rigid transform. Similarly, the needle tip maps to $W$ via:
$$\mathbf{p}_{\text{tip}, W} = T_W^N(t) \, [\mathbf{t}_{\text{pivot}}, 1]^T + \Delta \mathbf{p}_{\text{bend}}(t)$$
where $\mathbf{t}_{\text{pivot}}$ is the calibrated tip offset in the needle tracker frame and $\Delta \mathbf{p}_{\text{bend}}(t)$ denotes online deflection compensation. Each AR headset $H_i$ observes $W$ locally and renders in its own frame via $T_{H_i}^W = (T_W^{H_i})^{-1}$.

### 2.2 Spatial, Pivot, and Temporal Calibration Solvers (`edge/calibration/`)

1. **N-Wire Spatial Calibration (`n_wire.py`):** Using a 3D-printed phantom containing N-shaped fiducial wires (`n_wire_calibration_tank.scad`), each 2D ultrasound slice intersects the three wires at collinear points $(\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3)$. From the invariant length ratio
   $$\alpha = \operatorname{clip}\!\left(\frac{\|\mathbf{p}_2 - \mathbf{p}_1\|_2}{\|\mathbf{p}_3 - \mathbf{p}_1\|_2},\; 0,\; 1\right),$$
   the exact 3D intersection on the diagonal wire segment $(\mathbf{d}_{\text{start}}, \mathbf{d}_{\text{end}})$ is recovered in phantom space as $\mathbf{p}_{3\text{D}} = (1 - \alpha)\,\mathbf{d}_{\text{start}} + \alpha\,\mathbf{d}_{\text{end}}$ (`compute_nwire_middle_point_3d`). Across $N$ frames ($N \ge 3$ non-collinear points; $\ge 6$ recommended), phantom points are transformed into the probe frame via $(T_{\text{phantom}}^{\text{probe}})^{-1}$ and aligned against $[u s_x, v s_y, 0]^T$ using closed-form Kabsch SVD registration (`solve_kabsch_rigid`, with determinant sign correction if $\det(R) < 0$) to obtain $T_P^I$ (`solve_nwire_spatial_calibration`).

2. **Needle Tip Pivot Calibration (`pivot.py`):** Pivoting the needle tip in a fixed divot yields tracker poses $\{(R_k, \mathbf{p}_k)\}_{k=1}^{M}$ ($M \ge 10$) satisfying $R_k \mathbf{t}_{\text{tip}} + \mathbf{p}_k = \mathbf{p}_{\text{divot}}$. Stacking the $3M \times 6$ linear system and solving via least squares (`np.linalg.lstsq`) estimates both $\mathbf{t}_{\text{tip}}$ and $\mathbf{p}_{\text{divot}}$. When $M \ge 20$, `solve_pivot_calibration` performs one-pass Median Absolute Deviation (MAD) outlier rejection, retaining inliers with residual error $\le \operatorname{median}(e) + 2.5 \times 1.4826 \cdot \operatorname{MAD}(e)$ before refitting.

3. **Cross-Correlation Temporal Sync & SLERP Pose Buffer (`temporal.py`):** To eliminate the typical 30–80 ms capture-card lag between ultrasound video and 6DoF tracker streams, `solve_temporal_offset_ms` resamples tracker Z-displacement and water-tank floor echo Y-position onto a uniform $\Delta t = 2.0\text{ ms}$ grid (requiring $\ge 500\text{ ms}$ overlap, scanning lags within $\pm 150\text{ ms}$), applies zero-mean unit-variance normalization to avoid differentiation staircase artifacts on 30 Hz video, and maximizes normalized cross-correlation to recover $\Delta t_{\text{sync}}$. At runtime, `PoseRingBuffer` (capacity 256 poses) queries $t_{\text{img}} - \Delta t_{\text{sync}}$ using linear translation interpolation and shortest-arc unit-quaternion SLERP (`_quat_slerp`, handling antipodal sign flip $\mathbf{q}_0 \cdot \mathbf{q}_1 < 0$ and near-collinear threshold $\mathbf{q}_0 \cdot \mathbf{q}_1 > 0.9995$).

### 2.3 Millimeter-Level Error Budget

To ensure the safety margin matches physical localization uncertainty, `ARCHITECTURE.md` allocates the following RSS RMS error budget across subsystems:

| Error Source | Target RMS Budget | Control / Calibration Module |
| :--- | :---: | :--- |
| 6DoF Tracker Measurement | `0.4 mm` | Optical IR / EM / Multi-face AprilTag (`tracker_apriltag.py`) |
| Probe Spatial Calibration $T_P^I$ | `0.6 mm` | Closed-form N-Wire phantom registration (`n_wire.py`) |
| Temporal Synchronization Residual | `0.2 mm` | Cross-correlation sync + SLERP buffer (`temporal.py`) |
| Needle Pivot & Bending Residual | `0.6 mm` | MAD-robust Pivot calibration (`pivot.py`) + Kalman correction |
| Soft-Tissue Deformation | `1.0 mm` | Live 2D slice overlay for visual verification |
| **Composite TRE Budget (RSS)** | **`≈ 1.4 mm`** | **Matched to `1.5 mm` SDF needle danger threshold** |

---

## 3. Color Doppler Hard Veto & Topological OOD Engine

The core safety engine (`NerveBlockSafetyEngine` in `edge/safety/engine.py`) maintains a real-time 3D local voxel grid over a $70 \times 40 \times 70\text{ mm}$ ROI (`roi_min = [-35.0, -40.0, -35.0]`, isotropic resolution $1.0\text{ mm}$), tracking `doppler_log_odds`, `doppler_hits`, `ai_nerve_acc`, `confirmed_vessel_mask`, and `conflict_mask`.

### 3.1 Motion-Gated 3D Doppler Log-Odds Hard Veto

Color Doppler is susceptible to transient flash artifacts when a clinician sweeps or tilts the probe rapidly. To prevent false vessel lockouts while preserving sensitivity to genuine blood flow, each frame undergoes:

1. **Motion & Flash Gating:** Instantaneous probe axial speed $v_z = |z_t - z_{t-1}| / \Delta t$ is computed at each step. If $v_z > 30.0\text{ mm/s}$ or an active flash-artifact flag is raised (`flash_artifact_until`), `motion_gated` is set to `True` and Doppler Log-Odds updates are suspended for that frame.
2. **Incremental $O(\text{slice})$ Log-Odds Accumulation:** On stable frames (`not motion_gated`), touched ROI voxels $(i_x, i_y, i_z)$ with normalized Doppler intensity $> 0.35$ (`hit`) update the log-odds belief (initialized at $-1.5$):
   $$L_t(\mathbf{x}) = \operatorname{clip}\!\left(L_{t-1}(\mathbf{x}) + \Delta L,\; -3.0,\; 5.0\right), \quad \Delta L = \begin{cases} +1.35, & \text{if } \text{hit} \\ -0.35, & \text{otherwise} \end{cases}$$
   alongside an integer hit counter `doppler_hits`.
3. **Hard Veto Override (`VESSEL_NO_GO`):** Using prior threshold $p_{\text{veto}} = 0.75$ ($\text{logit} = \ln(0.75 / 0.25) \approx 1.0986$) and $N_{\min} = 3$ hits (`doppler_min_hits`), a voxel is promoted to `confirmed_vessel_mask` iff:
   $$L_t(\mathbf{x}) \ge \operatorname{logit}(p_{\text{veto}}) \quad \land \quad \text{hits}(\mathbf{x}) \ge N_{\min}.$$
   Physically confirmed Doppler voxels unconditionally override statistical AI nerve predictions (`ai_nerve_acc`), ensuring statistical priors can never suppress real vascular flow.

### 3.2 Anatomical Prior Graph (APG) & Four-Trigger OOD Detection

Region-specific Anatomical Prior Graphs (`configs/priors/*.yaml`) parameterize five clinical block locations: `interscalene_brachial_plexus`, `femoral_nerve_block`, `supraclavicular_brachial_plexus` (including `pleura_dome` pneumothorax guard), `adductor_canal_saphenous`, and `popliteal_sciatic_block`. Each APG defines nominal centroids, expected connected-component ranges, forbidden intersections (`no_intersection` with `VESSEL_NO_GO` / `pleura_dome`), relative nerve-to-artery statistics $(\boldsymbol{\mu}_{\text{rel}}, \boldsymbol{\sigma}_{\text{rel}})$, and safety thresholds. In `_evaluate_ood()`, four complementary triggers are monitored when `hard_veto_enabled` is active:

1. **`CONFLICT_VESSEL_IN_NERVE` (Cross-Modal Physical Conflict):** Triggered when the count of voxels simultaneously satisfying `confirmed_vessel_mask` and `ai_nerve_acc >= 0.45` reaches `conflict_volume_mm3` (default `1.5 mm³`).
2. **`TOPO_VESSEL_PIERCING` (Topological Centerline Intrusion):** Triggered when any reconstructed vessel centerline point lies within $d < r_{\text{nerve}} + 0.6\,r_{\text{vessel}}$ of a nerve trunk polyline (`set_scenario` precheck in the M0 prototype; real-time skeleton extraction planned for M2).
3. **`TOPO_ECTOPIC_NERVE` (3D Mahalanobis Spatial OOD):** For each nerve structure relative to the reference artery centroid $\mathbf{c}_{\text{artery}}$, the diagonal-covariance squared Mahalanobis distance is evaluated:
   $$D_M^2 = \sum_{d \in \{x, y, z\}} \left(\frac{(\mathbf{c}_{\text{nerve}} - \mathbf{c}_{\text{artery}})_d - \mu_{\text{rel}, d}}{\sigma_{\text{rel}, d}}\right)^2.$$
   Values exceeding the 3D $\chi^2_3$ ($p = 0.01$) threshold `mahalanobis_sq_threshold = 11.34` trigger ectopic displacement warning.
4. **`AI_LOW_CONFIDENCE` (Epistemic Predictive Entropy):** Triggered when segmentation predictive entropy $H = -\sum_c p_c \log p_c$ exceeds `entropy_caution_threshold = 0.42`. (In the M0 simulator, `ai_entropy` proxies this behavior: `0.14` in nominal anatomy, `0.56` in `ectopic_nerve`, `0.49` with Hard Veto in `vessel_piercing`, versus an overconfident `0.19` when `hard_veto_enabled = False`.)

### 3.3 Fail-Safe State Machine & 3D SDF Needle Lookahead

The triggers drive a deterministic three-tier fail-safe state machine (`_evaluate_ood`):
- **`OOD_LOCKOUT`:** Entered if `CONFLICT_VESSEL_IN_NERVE` or `TOPO_VESSEL_PIERCING` is active. The WebXR UI hides recommended needle trajectories, highlights conflict voxels in magenta, and prioritizes the raw 2D Color Doppler slice for manual clinician verification.
- **`CAUTION_REVIEW`:** Entered if `TOPO_ECTOPIC_NERVE` or `AI_LOW_CONFIDENCE` is active without piercing/conflict. Nerve meshes downgrade to wireframe alert rendering to prompt cross-checking against 2D B-mode.
- **`NORMAL`:** Standard 3D navigation with active Color Doppler escort.

Concurrently, `_compute_needle_state` computes the Euclidean Signed Distance Field (SDF) from the needle tip $\mathbf{p}_{\text{tip}}$ to active NO-GO danger structures (arteries, veins, aberrant arteries, and lung pleura), yielding current clearance `d_curr_mm` and minimum forward-lookahead clearance `d_pred_mm` sampled at 16 points along `needle_lookahead_mm = 8.0 mm`:
$$\text{safety\_level} = \begin{cases} \text{DANGER}, & \text{if } d_{\text{curr}} < 1.5\text{ mm} \;\lor\; d_{\text{pred}} < 0.6\text{ mm} \\ \text{WARN}, & \text{if } d_{\text{curr}} < 3.0\text{ mm} \;\lor\; d_{\text{pred}} < 1.5\text{ mm} \\ \text{SAFE}, & \text{otherwise.} \end{cases}$$
Crucially, when `hard_veto_enabled = False` (pure statistical AI ablation mode), AI-invisible aberrant vessels (`ai_visible = False`) are omitted from `active_vessels`, reproducing how an overconfident statistical model reports `NORMAL` and `SAFE` despite an impending vascular puncture.

---

## 4. Experimental Protocol & Verification Status

### 4.1 Observed Software Unit & Regression Verification

All implemented calibration and safety-engine components are covered by automated unit tests in `edge/tests/test_pipeline.py` and `edge/tests/test_safety_engine.py` (executed via `python3 -m unittest discover -s tests -v`, **11/11 tests passing**):

- **Calibration Solvers (Synthetic Noise Benchmarks):**
  - *Pivot Calibration (`test_pivot_calibration_accuracy_with_outliers`):* On 60 synthetic poses with $\sigma = 0.12\text{ mm}$ Gaussian noise and 2 injected gross outliers, `solve_pivot_calibration` achieved tip offset error `< 0.25 mm` and RMS residual `< 0.35 mm`.
  - *Temporal Sync & SLERP (`test_temporal_sync_and_slerp_buffer`):* On a `56.0 ms` true delay between a 200 Hz tracker and ~30 Hz ultrasound stream, `solve_temporal_offset_ms` recovered the delay within `< 2.5 ms` (`peak_corr > 0.95`), and `PoseRingBuffer` verified midpoint linear/SLERP interpolation.
  - *N-Wire Spatial Calibration (`test_nwire_spatial_calibration`):* Across 24 synthetic frames with $\sigma = 0.15\text{ mm}$ jitter, `solve_nwire_spatial_calibration` achieved `rms_tre_mm < 0.35 mm` and translation error `< 0.4 mm`.
- **Doppler Extraction & Real Tracked Replay:**
  - `test_hsv_doppler_extraction` verified arterial (`+1`) vs. venous (`-1`) separation on synthetic BGR frames.
  - `test_real_pluslibdata_mha_replay` verified parsing and 3D echo-cloud reconstruction on a real PlusLibData sequence (`data/real_samples/NwirePhantomFreehand.igs.mha`, 97 frames, `120×160`).
- **Safety Engine & Hard Veto Ablation (`test_safety_engine.py`, `test_pipeline.py`):**
  - `normal` (`insertion = 24.0 mm`, `angle = 36.0°`): `mode = NORMAL`, `safety_level = SAFE`, `d_curr_mm > 3.0`.
  - `vessel_piercing` with `hard_veto_enabled = True`: `mode = OOD_LOCKOUT`, triggers include `CONFLICT_VESSEL_IN_NERVE` and `TOPO_VESSEL_PIERCING`, `safety_level = DANGER`, `d_pred_mm < 0.0`.
  - `vessel_piercing` with `hard_veto_enabled = False`: `mode = NORMAL`, `safety_level = SAFE` (verifying silent statistical AI failure).
  - `ectopic_nerve`: `mode = CAUTION_REVIEW`, `TOPO_ECTOPIC_NERVE` triggered, `mahalanobis_sq > 11.34`.
  - `flash_artifact`: `motion_gated = True`, preventing false lockout (`mode = NORMAL`).
  - `femoral_vessel_piercing` & `supraclavicular_pleura`: Verified dynamic prior loading (`femoral_nerve_block` $\rightarrow$ `OOD_LOCKOUT`; `supraclavicular_brachial_plexus` $\rightarrow$ `DANGER` near pleura).

### 4.2 Planned Quantitative Benchmarks (`[TODO]`)

No fabricated phantom or clinical numbers are reported here. The following controlled experiments are scheduled to validate the end-to-end learned segmentation, 3D reconstruction, and physical phantom pipeline:

#### Table 1: Segmentation & Topological Connectivity (`[TODO]` — Kaggle Nerve US Subject-ID Split & Phantom Test Set)
| Method | Dice (%) | clDice (%) [Shit et al., 2021] | HD95 (mm) | OOD AUROC | FPR@95TPR (%) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| nnU-Net Baseline [Isensee et al., 2021] | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| nnU-Net + clDice Loss | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| Distilled ONNX Student + Predictive Entropy | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

#### Table 2: Freehand 3D Reconstruction & Physical Calibration (`[TODO]` — TUS-REC 2024 & Agar Pulsatile Phantom)
| Benchmark / Dataset | Spatial $T_P^I$ RMS (mm) | Pivot RMS (mm) | Temporal Sync Err (ms) | End-to-End TRE (mm) | Edge Frame Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TUS-REC 2024 [MICCAI 2024] (Tracking / Sensorless [Prévost et al., 2018; Guo et al., 2020]) | N/A | N/A | `[TODO]` | `[TODO]` | `[TODO]` |
| N-Wire + Agar Pulsatile Phantom (`docs/PHANTOM_AND_CALIBRATION_GUIDE.md`) | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

#### Table 3: Safety Engine Ablation on Long-Tail Pulsatile OOD Phantoms (`[TODO]`)
| Configuration | Piercing-Vessel Detection Rate (%) | Ectopic-Nerve Caution Rate (%) | False Lockout under Flash Artifact (%) | Needle–Vessel Near-Miss / Collision Rate (%) |
| :--- | :---: | :---: | :---: | :---: |
| Pure Statistical AI (`hard_veto = False`) | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| + Motion-Gated Doppler Hard Veto | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| + Full APG Topological OOD + Predictive Entropy | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

---

## 5. Discussion, Limitations & Future Work

1. **Replacement of Simulated AI & Precomputed Piercing Checks:** Currently, `NerveBlockSafetyEngine` consumes simulated/analytic nerve probability maps and evaluates `TOPO_VESSEL_PIERCING` against phantom primitive centerlines (`set_scenario`). Replacing this with a distilled ONNX/TensorRT `nnU-Net + clDice` segmentation head outputting per-pixel predictive entropy $H$, coupled with online 3D skeletonization on reconstructed `confirmed_vessel_mask` and nerve meshes, is our primary P0 milestone (`[TODO]`).
2. **Anatomical Prior Covariance & Soft-Tissue Deformation:** The current Mahalanobis detector assumes diagonal covariance ($\boldsymbol{\sigma}_{\text{rel}}$ in `configs/priors/*.yaml`) and does not yet model non-rigid probe compression or respiratory motion. Future work will benchmark full-covariance priors and deformable registration against real clinical ultrasound sequences.
3. **Sensorless Fallback & Streaming:** Integrating short-horizon speckle-decorrelation tracking (inspired by Prévost et al., 2018 and DCL-Net, Guo et al., 2020) when AprilTag markers are briefly occluded, and upgrading WebSocket JSON to binary WebRTC DataChannels, will further harden multi-headset AR stability.

---

## References (Verified Repository Bibliography)

1. **PLUS Toolkit:** Lasso et al., *IEEE Transactions on Biomedical Engineering (IEEE TBME)*, 2014. DOI: `10.1109/TBME.2014.2322864`.
2. **Trackerless 3D US:** Prévost et al., *Medical Image Analysis*, 2018.
3. **DCL-Net:** Guo et al., *MICCAI*, 2020.
4. **TUS-REC 2024 Dataset:** *MICCAI 2024* (100 volunteers, 2,400 scans, 1.2M optical-tracked frames).
5. **nnU-Net:** Isensee et al., *Nature Methods*, 2021.
6. **clDice Topological Loss:** Shit et al., *CVPR*, 2021.
