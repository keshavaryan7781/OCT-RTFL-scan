from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


ROOT = Path("/home/btech10862.24/OCT-RTFL")
BASE = ROOT / "outputs/automatic_sam_probe/v1"
PROMPT_PATH = BASE / "automatic_points_surface_v2/prompts.json"
CHECKPOINT = Path.home() / "research_tools/checkpoints/sam2.1_hiera_small.pt"
SAM_REPO = Path.home() / "research_tools/sam2"
CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"

EXPECTED_CHECKPOINT_HASH = (
    "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"
)
EXPECTED_SAM_REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


job_id = os.environ.get("PBS_JOBID")
require(bool(job_id), "Submit through qsub.")
require(bool(os.environ.get("CUDA_VISIBLE_DEVICES")), "GPU mask missing.")
require(torch.cuda.is_available(), "CUDA unavailable.")
require(torch.cuda.device_count() == 1, "Expected one visible GPU.")

require(
    file_hash(CHECKPOINT) == EXPECTED_CHECKPOINT_HASH,
    "SAM checkpoint changed.",
)
revision = subprocess.check_output(
    ["git", "-C", str(SAM_REPO), "rev-parse", "HEAD"],
    text=True,
).strip()
require(revision == EXPECTED_SAM_REVISION, "SAM repository revision changed.")

prompt_record = json.loads(PROMPT_PATH.read_text())
require(
    prompt_record["experiment"] == "automatic_nnunet_points_surface_v2",
    "Wrong prompt experiment.",
)

cases = prompt_record["cases"]
require(
    len(cases) == len({case["case_id"] for case in cases}) == 24,
    "Expected 24 unique cases.",
)
require(
    all(case["eligible_for_sam"] for case in cases),
    "At least one case is flagged; review before this batch run.",
)

free, total = torch.cuda.mem_get_info(0)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print(f"Free VRAM: {free / 1024**3:.2f} GiB", flush=True)
require(free >= 6 * 1024**3, "Less than 6 GiB operational headroom.")

out = BASE / "sam_points_runs" / job_id
out.mkdir(parents=True, exist_ok=False)
shutil.copy2(PROMPT_PATH, out / "prompts.json")
shutil.copy2(Path(__file__), out / "inference_script.py")

dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

run_record = {
    "status": "running",
    "job_id": job_id,
    "method": "surface_selected_nnunet_points_to_sam_single_pass",
    "prompt_sha256": file_hash(PROMPT_PATH),
    "checkpoint_sha256": EXPECTED_CHECKPOINT_HASH,
    "sam_revision": revision,
    "config": CONFIG,
    "python": sys.version,
    "torch": torch.__version__,
    "autocast_dtype": str(dtype),
    "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
    "multimask_output": False,
    "mask_input_used": False,
    "postprocessing": False,
    "ground_truth_available": False,
    "completed_cases": [],
    "case_provenance": {},
}
record_path = out / "run_record.json"
write_json(record_path, run_record)
summary = []

try:
    model = build_sam2(
        CONFIG,
        str(CHECKPOINT),
        device="cuda",
        apply_postprocessing=False,
    )
    predictor = SAM2ImagePredictor(
        model,
        max_hole_area=0,
        max_sprinkle_area=0,
    )

    for number, case in enumerate(cases, start=1):
        case_id = case["case_id"]
        print(f"[{number}/{len(cases)}] Predicting {case_id}", flush=True)

        image_path = Path(case["image_path"])
        nn_path = Path(case["nnunet_prediction_path"])
        gate_path = Path(case["surface_gate_path"])

        require(
            file_hash(image_path) == case["image_sha256"],
            f"Original changed: {case_id}",
        )
        require(
            file_hash(nn_path) == case["nnunet_prediction_sha256"],
            f"nnU-Net prediction changed: {case_id}",
        )

        with Image.open(image_path) as image:
            require(
                image.mode == "L" and image.size == (1004, 800),
                f"Unexpected image format: {case_id}",
            )
            gray = np.array(image)

        with np.load(gate_path, allow_pickle=False) as data:
            baseline = data["selected_mask"].astype(bool)
            raw_nn = data["raw_mask"].astype(bool)

        require(
            baseline.shape == raw_nn.shape == gray.shape,
            f"Baseline shape mismatch: {case_id}",
        )
        require(
            not np.any(baseline & ~raw_nn),
            f"Invalid surface-selected baseline: {case_id}",
        )

        points = np.asarray(case["points"], dtype=np.float32)
        labels = np.asarray(case["labels"], dtype=np.int32)

        require(
            points.ndim == 2 and points.shape[1] == 2
            and labels.shape == (len(points),),
            f"Invalid prompts: {case_id}",
        )
        require(
            np.isfinite(points).all()
            and np.isin(labels, [0, 1]).all()
            and np.all(points == np.round(points)),
            f"Invalid prompt values: {case_id}",
        )
        require(
            ((points[:, 0] >= 0) & (points[:, 0] < 1004)
             & (points[:, 1] >= 0) & (points[:, 1] < 800)).all(),
            f"Out-of-bounds prompts: {case_id}",
        )
        require(
            (labels == 1).sum() >= 4 and (labels == 0).any(),
            f"Insufficient prompts: {case_id}",
        )

        xy = points.astype(int)
        require(
            baseline[xy[labels == 1, 1], xy[labels == 1, 0]].all(),
            f"Positive prompt outside selected baseline: {case_id}",
        )

        run_record["case_provenance"][case_id] = {
            "surface_gate_sha256": file_hash(gate_path),
            "image_sha256": case["image_sha256"],
            "nnunet_prediction_sha256": case["nnunet_prediction_sha256"],
        }

        # Snapshot the exact baseline used for this comparison.
        shutil.copy2(gate_path, out / f"{case_id}_baseline.npz")

        rgb = np.repeat(gray[..., None], 3, axis=2)
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            predictor.set_image(rgb)
            masks, scores, logits = predictor.predict(
                point_coords=points,
                point_labels=labels,
                multimask_output=False,
            )

        require(
            masks.shape == (1, 800, 1004)
            and np.isfinite(scores).all()
            and np.isfinite(logits).all(),
            f"Invalid SAM output: {case_id}",
        )
        masks = masks.astype(bool)
        sam_mask = masks[0]

        # Save raw SAM result: no filtering, filling or smoothing.
        np.savez_compressed(
            out / f"{case_id}_sam.npz",
            masks=masks,
            scores=scores,
            low_res_logits=logits,
        )
        Image.fromarray(
            sam_mask.astype(np.uint8) * 255
        ).save(out / f"{case_id}_sam.png")

        hits = sam_mask[xy[:, 1], xy[:, 0]]
        summary.append({
            "case_id": case_id,
            "model_score": float(scores[0]),
            "baseline_foreground_pixels": int(baseline.sum()),
            "sam_foreground_pixels": int(sam_mask.sum()),
            "positive_points_included": int(hits[labels == 1].sum()),
            "positive_points_total": int((labels == 1).sum()),
            "negative_points_included": int(hits[labels == 0].sum()),
            "negative_points_total": int((labels == 0).sum()),
        })

        # Identical display settings, original + baseline + raw SAM.
        occupied = np.flatnonzero((baseline | sam_mask).any(axis=1))
        zoom_top = max(0, int(occupied[0]) - 30) if occupied.size else 0
        zoom_bottom = (
            min(799, int(occupied[-1]) + 40) if occupied.size else 799
        )

        panels = [
            ("Original", None),
            ("Surface-selected nnU-Net", baseline),
            ("SAM — automatic points", sam_mask),
        ]
        fig, axes = plt.subplots(
            2, 3, figsize=(18, 10), constrained_layout=True
        )

        for row in range(2):
            for col, (title, mask) in enumerate(panels):
                ax = axes[row, col]
                ax.imshow(
                    gray, cmap="gray", vmin=0, vmax=255,
                    origin="upper", interpolation="nearest",
                )
                if mask is not None and mask.any() and not mask.all():
                    ax.contour(
                        mask.astype(np.uint8),
                        levels=[0.5], colors=["#ffbf00"], linewidths=0.6,
                    )
                ax.set_xlim(-0.5, 1003.5)
                ax.set_ylim(
                    (799.5, -0.5) if row == 0
                    else (zoom_bottom + 0.5, zoom_top - 0.5)
                )
                ax.set_aspect("equal")
                ax.set_title(title + (" — full scan" if row == 0 else " — zoom"))
                ax.set_xlabel("Original column / x")
                ax.set_ylabel("Original row / y")

        fig.suptitle(
            f"{case_id} — automatic pipeline comparison\n"
            "Raw SAM output; no mask postprocessing; no ground truth"
        )
        fig.savefig(out / f"{case_id}_comparison.png", dpi=160)
        plt.close(fig)
        predictor.reset_predictor()

        run_record["completed_cases"].append(case_id)
        write_json(out / "summary.json", summary)
        write_json(record_path, run_record)
        print(f"Saved {case_id}", flush=True)

    run_record["status"] = "complete"

except Exception as error:
    run_record["status"] = "failed"
    run_record["error"] = str(error)
    raise

finally:
    write_json(record_path, run_record)

print("SUCCESS: 24 scans; automatic-point SAM predictions saved.", flush=True)
print("Results:", out, flush=True)
