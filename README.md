<h1 align="center">OCT-RTFL</h1>
<p align="center"><b>Retinal nerve fibre layer segmentation in OCT, and an honest look at what happens when the scanner changes</b></p>

<p align="center">
  <img alt="nnU-Net v2" src="https://img.shields.io/badge/nnU--Net-v2.8.1-2f7f86">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.5.1-2f7f86">
  <img alt="SAM 2.1" src="https://img.shields.io/badge/SAM-2.1%20Hiera%20S-2f7f86">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10-2f7f86">
  <img alt="Status" src="https://img.shields.io/badge/status-phase%201%20complete-e09a2b">
</p>

<p align="center">
  <img src="docs/figures/surface_audit_00089.png" width="900" alt="Raw nnU-Net mask, surface-selected mask and removed pixels on a target scan">
  <br><sub><i>One target scan (target_00089). Clockwise from top left: the input B-scan; the raw nnU-Net mask, which also marks a deeper band; the pixels removed by the surface gate (red); the mask that is kept. There are no expert labels for this scan.</i></sub>
</p>

---

## At a glance

| | |
|---|---|
| **Task** | Segment the retinal nerve fibre layer (RNFL / NFL) in 2D OCT B-scans and extract ILM and NFL/GCL boundaries and layer thickness |
| **Model** | nnU-Net v2, 2D PlainConvUNet with 8 stages, trained on the public Duke 2015 dataset |
| **Source result** | **Dice 0.8905** on two held-out subjects · thickness MAE **1.36 px** · column coverage **99.64%** |
| **Transfer finding** | On 1,025 scans from a different scanner, only **33.19%** of columns give one clean layer at native size; resizing raises this to **67.43%** |
| **Post-processing** | Image-derived surface gate: a dynamic-programming path traced along the top edge of the retina |
| **Also tested** | SAM 2.1 point prompts and one refinement pass, CLAHE, native-pixel crops, reflected edge context |
| **Status** | Source phase is complete and measured against expert labels. The target phase is diagnostic only: **no target accuracy is claimed** until expert labels exist. |

> [!IMPORTANT]
> The Duke numbers are **accuracy** against expert labels. Every target number is a **structural diagnostic**, because the target scans have no expert labels. This README keeps the two apart throughout.

## Contents

1. [Motivation](#1-motivation)
2. [Research question](#2-research-question)
3. [Data](#3-data)
4. [Method](#4-method)
5. [Results: Duke source domain](#5-results-duke-source-domain)
6. [Results: target domain under domain shift](#6-results-target-domain-under-domain-shift)
7. [Tech stack](#7-tech-stack)
8. [Repository layout](#8-repository-layout)
9. [Reproducing](#9-reproducing)
10. [Limitations](#10-limitations)
11. [Proposed work](#11-proposed-work)
12. [What target fine-tuning requires](#12-what-target-fine-tuning-requires)
13. [References and acknowledgements](#13-references-and-acknowledgements)

---

## 1. Motivation

The RNFL is the innermost layer of the retina, bounded above by the **inner limiting membrane (ILM)** and below by the **NFL / ganglion-cell-layer (GCL) interface**. Its thickness is a standard measure for monitoring optic-nerve disease such as glaucoma. Automatic segmentation can make this measurement routine, but only if the model works on the scanner it is actually used with, not just on its benchmark.

```
   vitreous (dark)
   ──────────────────── ILM          y_U(x)
   │       RNFL       │   t(x) = y_L(x) − y_U(x)   (vertical pixels)
   ──────────────────── NFL/GCL      y_L(x)
   deeper retina
```

## 2. Research question

> Can a model trained on expert-labelled Duke OCT scans segment the NFL on unseen Duke subjects, and how does that same frozen model behave on a separate clinical collection with different image characteristics and no expert labels?

The first half is answered with **accuracy** metrics. The second half can only be answered with **diagnostics of output shape** until expert target labels exist.

## 3. Data

| Property | Duke (source) | Target collection |
|---|---|---|
| Role | Train / validation / held-out test | Transfer and structural inspection |
| Size | 110 annotated B-scans (11 per subject) | 1,025 BMP files; 20- and 24-scan pilots fully decoded |
| Grouping | 10 subjects (`Subject_01–10.mat`) | Patient / eye / volume not established |
| Image size | 496 × 768 | 800 × 1,004, palette-mode BMP |
| Labels | `manualLayers1`: boundary 0 = ILM, boundary 1 = NFL/GCL | **None** |
| Pixel spacing | Not established in this record | Not established |

- **Duke:** the public 2015 DME dataset of Chiu et al. ([DOI](https://doi.org/10.1364/BOE.6.001172)). Only expert-1 boundaries were used.
- **Target:** private research scans provided by a collaborating clinician. They are **not distributed** with this repository.
- **Palette decoding:** target BMPs store indices into a colour table. The pipeline decodes the palette to true 8-bit grayscale and records hashes in a manifest. Raw indices are never used as intensities, because the two differ on these files.

## 4. Method

### 4.1 End-to-end pipeline

<p align="center"><img src="docs/figures/pipeline.png" width="950" alt="Two-lane pipeline: supervised Duke phase and transfer phase on target scans"></p>

The Duke model's best checkpoint is frozen and reused on the target scans **without retraining**. Every target experiment changes only the input or the post-processing.

### 4.2 From expert boundaries to training masks

<p align="center"><img src="docs/figures/mask_and_topology.png" width="950" alt="Mask encoding with ignore label and per-column topology classification"></p>

- **Index shift:** MATLAB boundary rows are 1-based, so `y₀ = y_MATLAB − 1`.
- **Validity:** a column is labelled only if both boundaries are finite, inside the image and correctly ordered.
- **Half-open interval:** `y_U ≤ y < y_L`, so the number of foreground pixels equals the thickness `y_L − y_U`.
- **Ignore label `2`:** unlabelled or invalid columns are excluded from the loss rather than taught as background.
- **Audit:** no crossed boundary pairs among the 110 exported scans.

The **same per-column rule** (right panel) turns a predicted mask back into boundaries. A column with one run gives a thickness; a column with zero or several runs is kept as a visible failure, never silently "fixed".

### 4.3 Subject-separated split

| Partition | Subjects | Scans | Use |
|---|---|---:|---|
| Train | 01, 03, 04, 06, 07, 08 | 66 | Weight fitting |
| Validation | 05, 10 | 22 | Checkpoint selection only |
| Test | 02, 09 | 22 | Final held-out evaluation |

The split is frozen in `configs/subject_split.json` with seed 42. No person appears in two partitions, because B-scans from one eye share anatomy and acquisition characteristics, and splitting by image would inflate the scores.

### 4.4 Network

<p align="center"><img src="docs/figures/unet.png" width="950" alt="Eight-stage 2D U-Net with skip connections"></p>

| Setting | Value |
|---|---|
| Framework / dataset | nnU-Net v2.8.1 / `Dataset501_DukeNFL` |
| Plan / configuration / fold | `nnUNetPlans` / `2d` / fold 0 |
| Trainer | `nnUNetTrainer_250epochs` (250 epochs × 250 iterations) |
| Blocks | Two 3 × 3 convolutions per stage, InstanceNorm2d, LeakyReLU |
| Input | 1-channel OCT, z-score normalised; patch 512 × 768 (496-row scans are padded, never stretched); batch 4 |
| Loss | Dice + cross-entropy, ignore label excluded |
| Checkpoint | `checkpoint_best.pth`, selected on validation only |
| Hardware | NVIDIA L40 on a shared, PBS-scheduled HPC cluster |

The architecture is nnU-Net's self-configured U-Net, not a new CNN. Predicting a **region** rather than two curves lets the network learn both boundaries jointly.

### 4.5 Image-derived surface gate (target post-processing)

<p align="center"><img src="docs/figures/surface_gate_dp.png" width="950" alt="Evidence map, dynamic-programming path and gating on a synthetic scan"></p>

The gate traces the top surface of the retina directly from the image, then keeps only the predicted run that starts on it.

1. **Evidence.** After a σ = 1.5 blur (used only for this step) and 1st–99th percentile normalisation, each pixel gets `e = c · g₊`. Here `c` is the dark-to-bright contrast between the 10 rows above and the 10 rows below, and `g₊` is the positive vertical gradient.
2. **Cost.** `q(x,y) = 1 − e(x,y) + 0.08 · y/H`. The small depth term prefers the upper edge when two edges score equally.
3. **Dynamic programming.**

   $$D(x,y) = q(x,y) + \min_{|y-y'|\le 4}\big[D(x-1,y') + 0.05\,|y-y'|\big]$$

   Steps are limited to 4 rows per column and the first and last 12 rows are excluded. Backtracking gives one smooth surface across the whole scan, so a single noisy column cannot pull the line onto a deeper bright band.
4. **Gate.** A run is kept only if surface evidence ≥ 0.12, it starts within **5 px** of the path, and **exactly one** run matches. Every column is labelled `retained`, `weak_surface`, `no_foreground`, `no_surface_match` or `ambiguous`.

The settings are hand-chosen, not learned. The figure above runs those settings on a **synthetic** scan to show each step; real target audits are in [Section 6.3](#63-surface-gate-audit).

### 4.6 Metrics

| Metric | Definition |
|---|---|
| Dice | `2|P ∩ G| / (|P| + |G|)`, averaged per scan |
| Boundary MAE | Mean absolute ILM and NFL/GCL row error |
| Thickness MAE / bias | Absolute / signed error of `t(x) = y_L − y_U` |
| Coverage | Share of valid expert columns where the prediction has exactly one run |

Boundary and thickness errors are computed only on single-run columns, so **coverage is always reported beside them**; otherwise dropping hard columns would make the errors look better. All distances are in **pixels**.

---

## 5. Results: Duke source domain

<p align="center"><img src="docs/figures/duke_results.png" width="950" alt="Dice, boundary error and per-subject results on Duke"></p>

| Metric | Validation (22 scans) | Held-out test (22 scans) |
|---|---:|---:|
| Mean Dice | 0.8702 | **0.8905** |
| ILM MAE | 0.9835 px | 1.0660 px |
| NFL/GCL MAE | 1.5138 px | 1.1043 px |
| Thickness MAE | 1.6496 px | **1.3639 px** |
| Signed thickness bias | +0.1019 px | +0.2696 px |
| Coverage | 99.7183% | 99.6381% |

- **Two metrics, two stories.** Subject 09 has the *lower* Dice (0.8743 vs 0.9067) but the *lower* thickness error (1.17 vs 1.56 px). Overlap and thickness capture different kinds of error.
- **Hardest cases.** The lowest test Dice is 0.7573 (Subject_09_b030). The largest test thickness error is 2.42 px (Subject_02_b010).
- **Caution.** The test score being above validation does not show better generalisation: it comes from only two subjects, and no confidence interval is available yet (see [P4](#11-proposed-work)).

---

## 6. Results: target domain under domain shift

> [!WARNING]
> No expert labels exist for these scans. Nothing in this section measures accuracy; it describes **output structure**.

### 6.1 Scale is a large part of the failure

<p align="center"><img src="docs/figures/topology_native_vs_resized.png" width="820" alt="Column topology at native and resized input"></p>

| Input | Single interval | Multiple intervals | Empty |
|---|---:|---:|---:|
| Native 800 × 1,004 | 33.19% | **64.11%** | 2.70% |
| Resized 496 × 622 (Lanczos) | **67.43%** | 29.95% | 2.62% |

<p align="center"><img src="docs/figures/native_vs_resized_overlay.png" width="820" alt="Native vs resized prediction overlays on target_00056"><br>
<sub><i>target_00056: at native size the mask also follows a deeper band (74.4% of columns have several runs); at Duke-like scale it stays near the top surface (21.9%).</i></sub></p>

All 20 pilot scans improved on this measure. Resizing also changes texture, sampling and field of view, so it is not a pure test of scale, and a cleaner mask is not proof of a correct one.

### 6.2 Full-width review

<p align="center"><img src="docs/figures/fullwidth_review.png" width="950" alt="Full-width overlays and predicted thickness profiles"><br>
<sub><i>Left: predicted ILM (cyan) and NFL/GCL (orange) from the surface-gated model with 64 reflected columns of edge context added on each side. Right: predicted axial thickness along the scan, with gaps kept. Bottom row: a gap kept in the middle of the scan.</i></sub></p>

| Diagnostic | Result |
|---|---:|
| Mean retained-column share | **93.13%** |
| Scans with 100% retained | 12 / 20 |
| Scans below 80% retained | 5 / 20 |
| Largest adjacent lower-boundary step | **70.97 px** (target_00569) |

A scan can keep 100% of its columns and still contain a large jump in the boundary. That is why the review looks at the whole profile, not just coverage.

### 6.3 Surface gate audit

<table>
<tr>
<td><img src="docs/figures/surface_audit_00044.png" alt="Surface audit target_00044"></td>
<td><img src="docs/figures/surface_audit_01023.png" alt="Surface audit target_01023"></td>
</tr>
<tr>
<td align="center"><sub>target_00044: 19.37% of raw foreground removed, 26 columns emptied</sub></td>
<td align="center"><sub>target_01023: 14.29% removed, 60 columns emptied</sub></td>
</tr>
</table>

Across 24 scans, the gate removed a **mean of 16.31%** of raw foreground (range 0.35–30.04%) and emptied a **median of 7** columns per scan (maximum 84). It reliably removes deep bands, but it can also remove real NFL pixels, which only labels can settle. An earlier "keep the largest upper component" filter was **rejected** because it deleted useful superficial fragments.

### 6.4 SAM 2.1, CLAHE and native-pixel crops

These experiments used **SAM 2.1 Hiera Small**, off the shelf and not fine-tuned on OCT, with 8 positive and 16 negative point prompts per scan on 24 scans. Three inputs were compared: **A** the original image, **B** CLAHE (clip 1.0, 8 × 8 tiles; no denoising, to protect boundaries), and **C** overlapping 512-px native-pixel crops fused with Hann weights.

<p align="center"><img src="docs/figures/abc_topology.png" width="820" alt="Mean empty and multiple-interval columns per method"></p>

<p align="center"><img src="docs/figures/abc_00089.png" width="950" alt="Regional comparison of nnU-Net, SAM original, CLAHE and crops on target_00089"><br>
<sub><i>target_00089, three regions. From left: surface-gated nnU-Net, SAM on the original image, SAM with CLAHE, SAM on crops. SAM's raw masks fragment, especially around the central dip (middle row).</i></sub></p>

<details>
<summary><b>More comparisons (target_01023, binary-mask audit)</b></summary>
<p align="center"><img src="docs/figures/abc_01023.png" width="950" alt="A/B/C comparison on target_01023"></p>
<p align="center"><img src="docs/figures/sam_vs_nnunet_masks.png" width="950" alt="Binary masks: surface-selected nnU-Net vs raw SAM"></p>
</details>

| Method | Mean empty | Mean multiple | Positive prompts missed | Image coverage |
|---|---:|---:|---:|---:|
| Surface-gated nnU-Net (baseline, **not truth**) | 4.52% | 0.00%* | — | 100% |
| A · SAM, original | 16.44% | 19.80% | 50 / 192 | 100% |
| B · SAM + CLAHE | 13.94% | 20.27% | 44 / 192 | 100% |
| C · SAM, crops | 12.67% | 21.71% | 8 / 192 | 50.30% |

<sub>* The gate removes multiple runs by construction, so this zero is not an independent comparison.</sub>

- **Refinement.** One SAM pass that fed its own logits back in, with the same prompts, reduced multiple-interval columns from **17.43% to 4.63%** and missed positive prompts from **50 to 32**.
- **What this does and does not show.** Each method changes the shape of the output in some way, but none can be ranked for accuracy without labels. Crops miss few prompts, but they observe only about half of each image.

---

## 7. Tech stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch 2.5.1 (CUDA 12.1), nnU-Net v2.8.1 |
| Foundation model | SAM 2.1 Hiera Small (`sam2.1_hiera_s.yaml`) |
| Image processing | NumPy, OpenCV 4.10 (CLAHE), palette-BMP decoding, MATLAB `.mat` loading |
| Algorithms | Dynamic-programming surface tracing, per-column run extraction, Hann-weighted logit fusion |
| Compute | NVIDIA L40 GPUs, PBS batch scheduling on a shared HPC cluster |
| Reproducibility | Frozen subject split (seed 42), CSV/JSON run records, SHA-256 hashes for inputs, prompts and checkpoints |
| Review | Jupyter notebooks, matplotlib |

## 8. Repository layout

```
OCT-RTFL/
├── configs/                     subject_split.json · nnunet_paths.sh · project.json
├── src/
│   ├── data/prepare_nnunet.py           Duke .mat → nnU-Net masks with ignore label
│   ├── utils/audit_project.py           data, runtime and GPU audit
│   ├── run_automatic_nnunet_probe.py    target inference + surface gate
│   ├── run_automatic_sam_probe.py       SAM 2.1 point prompts
│   ├── run_automatic_sam_refinement_once.py
│   ├── run_oct_abc.py · experiment_support.py   original / CLAHE / crops
│   └── prepare_abc_job.py · prepare_sam_refinement_job.py
├── jobs/                        PBS scripts: audit, train, test, probes
├── notebooks/                   source review · target review · annotation · SAM probe
├── docs/figures/                figures used in this README
├── duke_dataset/                Duke 2015 data (download separately)
├── raw_data/                    target scans (private, not distributed)
├── nnUNet_raw/ · nnUNet_preprocessed/ · nnUNet_results/
└── outputs/                     predictions, reviews, audits, logs
```

## 9. Reproducing

```bash
conda create -n oct_sam python=3.10 -y && conda activate oct_sam
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install nnunetv2==2.8.1 opencv-python numpy scipy pillow matplotlib
```

```bash
source configs/nnunet_paths.sh                 # nnUNet_raw / _preprocessed / _results
python src/data/prepare_nnunet.py              # Duke boundaries → masks (ignore = 2)
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_250epochs
```

```bash
nnUNetv2_predict -i <test_images> -o <out_dir> -d 501 -c 2d -f 0 \
  -tr nnUNetTrainer_250epochs -chk checkpoint_best.pth
```

The trained checkpoint and the target scans are not distributed. The Duke data must be obtained from its original source.

## 10. Limitations

| Limitation | Consequence |
|---|---|
| No expert labels on target scans | Target results are structural only; plausibility judgements come from visual review by non-expert team members |
| Two held-out Duke subjects, one split | No confidence interval on Dice |
| No pixel-spacing calibration | Thickness is in pixels, not micrometres |
| 2D B-scans only | No volumetric (3D) context |
| Target patient / eye grouping unknown | A leak-free target split is not yet possible |
| Hand-set surface-gate thresholds | Can delete real NFL; cannot repair a wrong lower boundary |
| Approximate 496 × 622 resize | Mixes scale with texture and context changes |
| SAM not adapted to OCT; crops cover ~50% | SAM results are behavioural probes only |
| Single Duke annotator (`manualLayers1`) | No inter-grader agreement |
| No clinical validation | Research use only |

## 11. Proposed work

<p align="center"><img src="docs/figures/roadmap.png" width="900" alt="Dependency map of proposed experiments P1 to P6"></p>

| ID | Experiment | Method | Expected outcome (hypothesis) | Done when |
|---|---|---|---|---|
| **P1** | Expert reference set | An ophthalmologist traces ILM and NFL/GCL on 20–30 target scans using the annotation toolkit; a subset is traced twice | First target ground truth; grader agreement sets a realistic accuracy ceiling | ≥ 20 labelled scans; inter-grader difference in px |
| **P2** | Re-score existing outputs | Score native, resized, gated, SAM and A/B/C masks against P1 | Diagnostics become accuracy; resized + gated nnU-Net expected to rank highest | Ranked comparison, with coverage beside every error |
| **P3** | Target fine-tuning | Confirm grouping, then fine-tune nnU-Net on a subject-separated target split | Multiple-interval columns well below 29.95%; target Dice approaches source level | Target Dice and thickness MAE on held-out target subjects |
| **P4** | Stronger source evaluation | 5-fold subject-level cross-validation with bootstrap CIs | A Dice range in place of one value from two subjects | Mean and 95% CI across folds |
| **P5** | Physical calibration | Axial and lateral pixel spacing for both scanners | Thickness in µm; scale-matched resizing | Verified spacing for both datasets |
| **P6** | Topology-aware model | Boundary-regression or ordered-surface model | No need for the post-hoc gate | No multiple runs by construction; compared with P3 |

**Annotation toolkit (built, not yet used on real scans).** It produces palette-safe exports and blank per-column ILM and NFL/GCL templates, with manifests, hashes and an annotation protocol. It never pre-fills labels from model output. It has been verified on synthetic fixtures only.

## 12. What target fine-tuning requires

**Data**
1. **Expert boundary labels** (ILM and NFL/GCL per column, or full masks): at least 20–30 scans to evaluate, and more to train, spread across patients and regions such as the fovea and the optic disc.
2. **Grader agreement:** a subset traced twice, so the realistic accuracy ceiling is known.
3. **Patient, eye and volume IDs**, so the train, validation and test splits are subject-separated.
4. **Pixel spacing and scanner metadata**, for micrometre thickness and scale matching.
5. **Consent and data-use approval**, recorded before any training.

**Preparation**

6. Palette-decode to 8-bit grayscale and record hashes.
7. Rasterise labels with the Duke rules: 0-based rows, half-open interval, ignore `2` for unlabelled columns. Partly traced scans remain usable.
8. Create a new nnU-Net dataset (for example `Dataset502_TargetNFL`) with its own frozen split.
9. Fix the input scale: native, or resampled with the P5 spacing.

**Training**

10. **Fine-tune:** transfer the Duke plans with `nnUNetv2_move_plans_between_datasets`, then train with `nnUNetv2_train 502 2d 0 -pretrained_weights <checkpoint_best.pth>`, using fewer epochs and a lower learning rate.
11. **Or train jointly** on Duke and target data, to keep source performance.
12. Keep the target test subjects untouched until the end. Report Duke and target metrics side by side to detect forgetting.
13. **Compute:** one GPU in the 24–48 GB class (the original run used an L40), patch 512 × 768, batch 4.

**Evaluation**

14. Report Dice, boundary MAE, thickness MAE, bias and **coverage** with confidence intervals, in µm once calibrated.
15. Re-run the topology diagnostics to see whether the surface gate is still needed.

## 13. References and acknowledgements

1. Chiu SJ, Allozi R, Mazzia V, et al. "Kernel regression based segmentation of optical coherence tomography images with diabetic macular edema." *Biomedical Optics Express* 6(4):1172, 2015. [DOI](https://doi.org/10.1364/BOE.6.001172)
2. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation." *Nature Methods*, 2021. [DOI](https://doi.org/10.1038/s41592-020-01008-z)
3. Ravi N, Gabeur V, Hu Y-T, et al. "SAM 2: Segment Anything in Images and Videos." arXiv:2408.00714, 2024. [arXiv](https://arxiv.org/abs/2408.00714)

We thank our supervisors, **Dr. (Mrs.) Akriti Nigam** and **Dr. Abhijit Mustafi**, and **Dr. Raju Poddar**, who initiated the project and provided the target OCT scans.

<p align="center"><sub>Research prototype. Not for clinical or diagnostic use.</sub></p>
