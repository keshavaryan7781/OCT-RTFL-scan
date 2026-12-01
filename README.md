# OCT-RTFL: Retinal Nerve Fibre Layer Segmentation in OCT

Segmenting the retinal nerve fibre layer (RNFL, also called NFL) in optical coherence tomography (OCT) B-scans with **nnU-Net v2**, and studying how a model trained on one public dataset behaves on a second, unlabelled clinical collection.

| | Result |
|---|---|
| Held-out Duke test Dice (2 unseen subjects, 22 scans) | **0.8905** |
| Thickness MAE / signed bias | **1.3639 px** / **+0.2696 px** |
| Evaluable-column coverage | **99.64%** |
| Target collection (1,025 scans, no expert labels) | Structural diagnostics only. **Target accuracy is not yet measured.** |

> **Status:** the source-domain phase is complete and measured against expert labels. The target-domain phase is diagnostic: no expert labels exist for those scans, so no target accuracy is claimed. The [proposed work](#proposed-work) section lists what comes next.

---

## Contents

1. [Why the RNFL](#why-the-rnfl)
2. [Research question](#research-question)
3. [Datasets](#datasets)
4. [Pipeline architecture](#pipeline-architecture)
5. [Model](#model)
6. [Evaluation](#evaluation)
7. [Results: source domain (Duke)](#results-source-domain-duke)
8. [Results: target domain (domain shift)](#results-target-domain-domain-shift)
9. [Tech stack](#tech-stack)
10. [Repository structure](#repository-structure)
11. [Reproducing the work](#reproducing-the-work)
12. [Limitations](#limitations)
13. [Proposed work](#proposed-work)
14. [What fine-tuning on the target data requires](#what-fine-tuning-on-the-target-data-requires)
15. [References](#references)

---

## Why the RNFL

The RNFL is the innermost layer of the retina. It is bounded above by the **inner limiting membrane (ILM)** and below by the **NFL / ganglion-cell-layer (GCL) interface**. Its thickness is used clinically to monitor optic-nerve diseases such as glaucoma. Tracing it by hand on every B-scan is slow, so automatic segmentation is useful as long as it can be trusted on the scanner it is actually used on.

```
   vitreous (dark)
   ─────────────── ILM            y_U(x)
   │     RNFL    │   t(x) = y_L(x) − y_U(x)   (vertical pixels)
   ─────────────── NFL/GCL         y_L(x)
   deeper retina
```

## Research question

> Can a model trained on expert-labelled Duke OCT scans segment the NFL on held-out Duke subjects, and how does it behave on a separate collection with different image characteristics and no expert labels?

These are two different questions. The Duke metrics measure **accuracy** against expert labels. The target diagnostics measure **output structure and failure patterns**, because the target has no reference masks.

## Datasets

| Property | Duke (source) | Target collection |
|---|---|---|
| Role | Train / validation / held-out test | Transfer and structural inspection |
| Size | 110 annotated B-scans (11 per subject) | 1,025 BMP files (20- and 24-scan pilots decoded) |
| Grouping | 10 subjects (`Subject_01–10.mat`) | Subject / eye / volume not established |
| Image size | 496 × 768 | 800 × 1,004 (palette-mode BMP) |
| Labels | `manualLayers1`: boundary 0 = ILM, boundary 1 = NFL/GCL | **None** |
| Pixel spacing | Not established in this record | Not established |

- **Duke:** the public 2015 DME OCT dataset by Chiu et al. ([DOI 10.1364/BOE.6.001172](https://doi.org/10.1364/BOE.6.001172)). Only expert-1 boundaries were used.
- **Target:** private research scans provided for this project by a collaborating clinician. **They are not included in this repository.**

## Pipeline architecture

```
 SOURCE (labelled)                                   TARGET (unlabelled)
 ─────────────────                                   ───────────────────
 Duke .mat boundaries                                Palette BMP (800 × 1,004)
        │ MATLAB 1-based → 0-based                          │ palette decode → 8-bit gray
        │ validity checks per column                        │ manifest + hashes
        ▼                                                   ▼
 Mask rasterisation (half-open, ignore=2)            Inference with frozen model
        │                                             (native  or  resized 496 × 622)
        ▼                                                   │
 Subject-separated split (seed 42)                          ▼
        │                                            Image-derived surface gate (DP path)
        ▼                                                   │
 nnU-Net v2  2D  training (250 epochs)                      ▼
        │                                            Per-column topology diagnostics
        ▼                                            (single / multiple / empty)
 Per-column run extraction → ILM, NFL/GCL, t(x)             │
        │                                                   ▼
        ▼                                            Side experiments: reflected context,
 Dice · boundary MAE · thickness MAE · coverage      SAM 2.1 prompts + refinement, CLAHE, crops
```

### 1. Boundary-to-mask conversion
- MATLAB coordinates are 1-based, so `y₀ = y_MATLAB − 1`.
- A column is valid only if both boundaries are finite, inside the image and in the correct order.
- Foreground uses a **half-open interval**: `y_U ≤ y < y_L`, so the pixel count equals `y_L − y_U`.
- Labels: `0` = background, `1` = NFL, `2` = **ignore**. Label 2 covers unlabelled or invalid columns and is excluded from the loss, so unlabelled regions are never taught as background.
- Audit: no crossed top/bottom pairs among the 110 exported scans.

### 2. Subject-separated split
Frozen in `configs/subject_split.json` with seed 42. No subject appears in two partitions, because slices from the same person share anatomy and acquisition characteristics.

| Partition | Subjects | Scans | Use |
|---|---|---:|---|
| Train | 01, 03, 04, 06, 07, 08 | 66 | Weight fitting |
| Validation | 05, 10 | 22 | Checkpoint selection |
| Test | 02, 09 | 22 | Final held-out evaluation |

### 3. Prediction-to-boundary extraction
Each predicted column is scanned for contiguous foreground runs:

| Runs | Meaning | Thickness |
|---:|---|---|
| 0 | Empty | Undefined |
| 1 | Single interval | `top = first row`, `bottom = exclusive end` |
| ≥ 2 | Multiple / ambiguous | Undefined (no silent "largest component" choice) |

Failure states are preserved rather than hidden. This is also the basis of the target topology diagnostics.

### 4. Image-derived surface gate (target post-processing)
This step traces the retina's top surface from the image, then keeps only mask runs that start on it.

1. **Evidence map:** Gaussian blur (σ = 1.5, used for the surface estimate only), 1st–99th percentile normalisation, then `e(x,y) = c(x,y) · g₊(x,y)`. Here `c` is the dark-to-bright contrast between 10 rows above and 10 rows below the pixel, and `g₊` is the positive vertical gradient.
2. **Cost:** `q(x,y) = 1 − e(x,y) + 0.08 · y/H`. The depth term favours the upper edge when two edges score equally.
3. **Dynamic-programming path:**
   `D(x,y) = q(x,y) + min_{|y−y′|≤4} [ D(x−1,y′) + 0.05·|y−y′| ]`
   The maximum step is 4 rows per column, and the first and last 12 rows are excluded. Backtracking gives one smooth surface line across the scan.
4. **Gate:** a run is kept only if surface evidence ≥ 0.12, the run starts within 5 px of the path, and exactly one run matches. Each column is labelled `retained`, `weak_surface`, `no_foreground`, `no_surface_match` or `ambiguous`.

This is hand-tuned post-processing, not a trained ILM detector, and it can delete real NFL pixels.

## Model

| Setting | Value |
|---|---|
| Framework | nnU-Net v2.8.1 (`Dataset501_DukeNFL`) |
| Plan / configuration / fold | `nnUNetPlans` / `2d` / fold 0 |
| Trainer | `nnUNetTrainer_250epochs` (250 epochs × 250 iterations) |
| Network | 2D PlainConvUNet, 8 stages, widths 32 → 64 → 128 → 256 → 512 → 512 → 512 → 512 |
| Blocks | Two 3 × 3 convolutions per stage, InstanceNorm2d, LeakyReLU, skip connections |
| Input normalisation | Z-score |
| Patch / batch | 512 × 768 / 4 (496-row images are padded, not stretched) |
| Loss | Dice + cross-entropy, ignore label excluded |
| Checkpoint | `checkpoint_best.pth`, chosen on validation only |
| Hardware | NVIDIA L40 (shared, PBS-scheduled HPC) |

The model predicts an NFL **region**, not two curves, so both boundaries are learned jointly. The architecture is nnU-Net's self-configured U-Net; no new CNN was designed.

## Evaluation

- **Dice:** `2|P ∩ G| / (|P| + |G|)`, the mean of per-scan values.
- **Boundary MAE:** ILM and NFL/GCL errors, in pixels.
- **Thickness MAE and signed bias:** on `t(x) = y_L(x) − y_U(x)`.
- **Coverage:** the share of valid expert columns where the prediction has exactly one run.

Boundary and thickness errors are computed only on columns with a single predicted run, so **coverage is always reported next to them**. All distances are in **pixels**, not micrometres.

## Results: source domain (Duke)

Measured against Duke expert annotations.

| Metric | Validation (22 scans) | Held-out test (22 scans) |
|---|---:|---:|
| Mean Dice | 0.8702 | **0.8905** |
| ILM MAE | 0.9835 px | 1.0660 px |
| NFL/GCL MAE | 1.5138 px | 1.1043 px |
| Thickness MAE | 1.6496 px | 1.3639 px |
| Signed thickness bias | +0.1019 px | +0.2696 px |
| Coverage | 99.7183% | 99.6381% |

Per test subject:

| Subject | Dice | Thickness MAE | Bias |
|---|---:|---:|---:|
| 02 | 0.9067 | 1.5563 px | +0.1932 px |
| 09 | 0.8743 | 1.1715 px | +0.3460 px |

Subject 09 has the lower Dice but the lower thickness error. Overlap and thickness measure different kinds of error, which is why several metrics are reported.

![Duke results](OCT-RTFL_Full_Project_Report_Assets/figures/duke_source_results.svg)

## Results: target domain (domain shift)

**None of the numbers below is accuracy.** They describe the shape of the output, because the target scans have no expert labels.

### Column topology (20-scan pilot)

| Input | Single interval | Multiple intervals | Empty |
|---|---:|---:|---:|
| Native 800 × 1,004 | 33.19% | **64.11%** | 2.70% |
| Resized to 496 × 622 (Lanczos) | **67.43%** | 29.95% | 2.62% |

At native size, the mask often spills into deeper bright bands. Resizing to approximately Duke scale doubles the share of single-interval columns, but resizing also changes texture, sampling and context, so it is not a pure scale test.

![Native vs resized](OCT-RTFL_Full_Project_Report_Assets/figures/target_scale_comparison.png)

### Surface gate and full-width review

| Diagnostic | Result |
|---|---:|
| Mean retained-column share | 93.13% |
| Scans with 100% retained | 12 / 20 |
| Largest adjacent lower-boundary step | 70.97 px (target_00569) |
| Raw foreground removed by the gate (24-scan audit) | mean 16.31% (range 0.35–30.04%) |
| Columns emptied by the gate | median 7, max 84 |

An earlier "keep one broad upper component" filter was **rejected** because it deleted useful superficial fragments.

### SAM 2.1 and preprocessing experiments (24 scans)

These used **SAM 2.1 Hiera Small**, off the shelf and not fine-tuned, with 8 positive and 16 negative point prompts per scan.

| Method | Mean empty | Mean multiple | Positive prompts missed | Image coverage |
|---|---:|---:|---:|---:|
| Surface-gated nnU-Net (baseline, not truth) | 4.52% | 0.00% | — | 100% |
| A: SAM, original image | 16.44% | 19.80% | 50 / 192 | 100% |
| B: SAM + CLAHE (clip 1.0, 8 × 8) | 13.94% | 20.27% | 44 / 192 | 100% |
| C: SAM on native-pixel crops | 12.67% | 21.71% | 8 / 192 | 50.30% |

- One **SAM refinement pass** (same prompts, with prior logits fed back) reduced multiple-interval columns from **17.43% to 4.63%**, and missed positive prompts from **50 to 32**.
- No denoising was applied in any experiment, to avoid destroying boundary information.

**Takeaway:** each method changes the shape of the output in some way, but none can be ranked by accuracy without target labels.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.10 |
| Segmentation | nnU-Net v2.8.1, PyTorch 2.5.1 (CUDA 12.1) |
| Foundation model | SAM 2.1 Hiera Small (`sam2.1_hiera_s.yaml`) |
| Image processing | NumPy, OpenCV 4.10 (CLAHE), Pillow (palette BMP decoding), SciPy (`.mat` loading) |
| Compute | NVIDIA L40 GPUs on a PBS-managed HPC cluster |
| Analysis and review | Jupyter notebooks, CSV/JSON run records with hashes |
| Environment | Conda (`oct_sam` environment) |

## Repository structure

```
OCT-RTFL/
├── configs/                 subject_split.json, nnunet_paths.sh, project.json
├── src/
│   ├── data/prepare_nnunet.py           Duke .mat → nnU-Net masks (ignore label)
│   ├── utils/audit_project.py           data / runtime / GPU audit
│   ├── run_automatic_nnunet_probe.py    target inference + surface gate
│   ├── run_automatic_sam_probe.py       SAM 2.1 point prompts
│   ├── run_automatic_sam_refinement_once.py
│   ├── run_oct_abc.py, experiment_support.py   original / CLAHE / crop experiment
│   └── prepare_abc_job.py, prepare_sam_refinement_job.py
├── jobs/                    PBS scripts (audit, train, test, probes)
├── notebooks/               source review, target review, annotation, SAM probe
├── duke_dataset/            Duke 2015 data (download separately)
├── raw_data/                target scans (private, not distributed)
├── nnUNet_raw/  nnUNet_preprocessed/  nnUNet_results/
└── outputs/                 predictions, reviews, audits, logs
```

The `OCT-RTFL_Full_Project_Report_Assets/` folder in this handoff holds the report figures and evidence files (`comparison_summary.csv`, `mask_audit_surface_selection.csv`, `abc_run_record.json` and others).

## Reproducing the work

```bash
# 1. Environment
conda create -n oct_sam python=3.10 -y && conda activate oct_sam
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install nnunetv2==2.8.1 opencv-python==4.10.0.84 scipy pillow
```

```bash
# 2. nnU-Net paths
source configs/nnunet_paths.sh   # sets nnUNet_raw, nnUNet_preprocessed, nnUNet_results
```

```bash
# 3. Convert Duke boundaries to masks
python src/data/prepare_nnunet.py
```

```bash
# 4. Plan, preprocess and train
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_250epochs
```

```bash
# 5. Predict on the held-out subjects
nnUNetv2_predict -i <test_images> -o <out_dir> -d 501 -c 2d -f 0 \
  -tr nnUNetTrainer_250epochs -chk checkpoint_best.pth
```

The trained checkpoint and the target scans are not distributed. The Duke data must be downloaded from its original source.

## Limitations

- **No target ground truth.** Every target figure is a structural diagnostic, and plausibility judgements come from visual review by non-expert team members.
- **Small source test set.** Two held-out subjects (22 scans) and a single split, with no confidence intervals.
- **Pixels only.** No scanner calibration exists, so thickness cannot be given in micrometres.
- **2D only.** Each B-scan is segmented independently; there is no 3D volume context.
- **Unknown target grouping.** Patient, eye and volume mapping are not established, so a clean target split is not yet possible.
- **Surface gate.** Its thresholds are hand-set; it can remove real NFL and cannot fix a wrong lower boundary.
- **Approximate resizing.** The 496 × 622 size approximates Duke scale and also changes texture and context.
- **SAM was not adapted to OCT.** The crop experiment observed only about 50% of each image.
- **Single expert annotator** on Duke (`manualLayers1`), so there is no inter-grader agreement.
- **No clinical validation.** Research use only.

## Proposed work

These are hypotheses to test, not results.

| ID | Experiment | Method | Expected outcome (hypothesis) | Done when |
|---|---|---|---|---|
| **P1** | Expert reference set | An ophthalmologist traces ILM and NFL/GCL on 20–30 target scans using the annotation toolkit; a subset is traced twice | First target ground truth; grader agreement sets a realistic accuracy ceiling | ≥ 20 labelled scans; inter-grader difference reported in px |
| **P2** | Re-score existing outputs | Score native, resized, gated, SAM and A/B/C masks against the P1 labels | Diagnostics become accuracy; resized + gated nnU-Net expected to rank highest | Ranked comparison, with coverage beside every error |
| **P3** | Target fine-tuning | Confirm subject/eye grouping, then fine-tune nnU-Net on a subject-separated target split | Multiple-interval columns fall well below 29.95%; target Dice moves toward source level | Target Dice and thickness MAE on held-out target subjects |
| **P4** | Stronger source evaluation | 5-fold subject-level cross-validation on Duke with bootstrap confidence intervals | A Dice range in place of one value from two subjects | Mean and 95% CI across folds |
| **P5** | Physical calibration | Obtain axial and lateral pixel spacing for both scanners | Thickness in µm; scale-matched resizing in place of the approximation | Verified spacing documented for both datasets |
| **P6** | Topology-aware model | Boundary-regression or ordered-surface model | Removes the need for the post-hoc gate | No multiple-interval columns by construction; accuracy compared with P3 |

**Annotation toolkit (built, not yet used on real scans).** It creates palette-safe image exports and blank per-column ILM and NFL/GCL templates, with manifests, hashes and an annotation protocol. It never pre-fills labels from model output. So far it has only been tested on synthetic fixtures.

## What fine-tuning on the target data requires

### Data
1. **Expert labels:** ILM and NFL/GCL boundary rows per column (or full masks) from a trained grader. Aim for at least 20–30 scans for a first evaluation and more for training, spread across patients and anatomy (for example, fovea and optic-disc regions).
2. **Grader agreement:** a subset traced twice, by two graders or one grader twice, to know the best accuracy that can realistically be expected.
3. **Patient, eye and volume IDs:** needed for a subject-separated train, validation and test split. Without them, scans from one person can leak across splits and inflate the scores.
4. **Pixel spacing and scanner metadata:** for micrometre thickness and for matching scale to Duke.
5. **Consent and data-use approval** for the target scans, recorded before any training.

### Preparation
6. Decode the palette BMPs to 8-bit grayscale (never use raw palette indices as intensities), and record hashes in a manifest.
7. Rasterise the labels with the same rules as Duke: 0-based coordinates, half-open interval, and ignore label `2` for unlabelled or invalid columns. Partly traced scans can still be used this way.
8. Build a new nnU-Net dataset (for example `Dataset502_TargetNFL`) with its own frozen subject split.
9. Decide on the input scale: native resolution, or resampled to match Duke using the P5 spacing.

### Training
10. **Option A, fine-tune:** start from the Duke `checkpoint_best.pth`. Move the Duke plans to the new dataset with `nnUNetv2_move_plans_between_datasets` so the network shape matches, then train with `nnUNetv2_train 502 2d 0 -pretrained_weights <checkpoint_best.pth>`, using fewer epochs and a lower learning rate.
11. **Option B, joint training:** train on Duke and target scans together, so the model keeps its source performance.
12. Keep the target test subjects untouched until the final evaluation, and report Duke and target metrics side by side to detect forgetting.
13. **Compute:** one GPU with roughly 24–48 GB of memory (the original run used an NVIDIA L40). The patch is 512 × 768 at batch 4; reduce the batch size if memory is shared.

### Evaluation
14. Report Dice, ILM and NFL/GCL MAE, thickness MAE, signed bias and **coverage** on held-out target subjects. Add confidence intervals, and give values in micrometres once calibrated.
15. Re-run the topology diagnostics to check whether the surface gate is still needed after fine-tuning.

## References

1. Chiu SJ, Allozi R, Mazzia V, et al. "Kernel regression based segmentation of optical coherence tomography images with diabetic macular edema." *Biomedical Optics Express* 6(4):1172, 2015. [DOI](https://doi.org/10.1364/BOE.6.001172)
2. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation." *Nature Methods*, 2021. [DOI](https://doi.org/10.1038/s41592-020-01008-z)
3. Ravi N, Gabeur V, Hu Y-T, et al. "SAM 2: Segment Anything in Images and Videos." arXiv:2408.00714, 2024. [arXiv](https://arxiv.org/abs/2408.00714)

## Acknowledgements

We thank our supervisors, Dr. (Mrs.) Akriti Nigam and Dr. Abhijit Mustafi, and Dr. Raju Poddar, who initiated the project and provided the target OCT scans.

---

*Research prototype. Not for clinical or diagnostic use.*
