from pathlib import Path
import hashlib
import json
import os
import subprocess
from importlib.metadata import version

import numpy as np
from PIL import Image
import torch

ROOT = Path("/home/btech10862.24/OCT-RTFL")
BASE = ROOT / "outputs/automatic_sam_probe/v1"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

job_id = os.environ.get("PBS_JOBID")
require(bool(job_id), "Submit through PBS.")
require(bool(os.environ.get("CUDA_VISIBLE_DEVICES")), "GPU mask missing.")
require(torch.cuda.is_available(), "CUDA unavailable.")
require(torch.cuda.device_count() == 1, "Expected one visible GPU.")
require(version("nnunetv2") == "2.8.1", "nnU-Net version changed.")
require(torch.__version__ == "2.5.1+cu121", "PyTorch version changed.")

manifest_path = BASE / "nnunet_input_manifest.json"
manifest = json.loads(manifest_path.read_text())
cases = manifest["cases"]
ids = {case["case_id"] for case in cases}
require(len(cases) == len(ids) == 24, "Expected 24 unique cases.")
require(not ids.intersection(manifest["excluded_case_ids"]), "Old case included.")

input_dir = BASE / "resized_images"
expected = {f"{case_id}_0000.png" for case_id in ids}
require(
    {path.name for path in input_dir.glob("*.png")} == expected,
    "Input folder does not match manifest.",
)

for case in cases:
    path = input_dir / f"{case['case_id']}_0000.png"
    require(file_hash(path) == case["resized_sha256"], f"Input changed: {path}")
    with Image.open(path) as image:
        require(
            image.mode == "L" and image.size == (622, 496),
            f"Wrong input format: {path}",
        )

checkpoint = (
    ROOT / "nnUNet_results/Dataset501_DukeNFL"
    / "nnUNetTrainer_250epochs__nnUNetPlans__2d"
    / "fold_0/checkpoint_best.pth"
)
checkpoint_hash = file_hash(checkpoint)
reference = json.loads(
    (ROOT / "outputs/test_predictions/26427.rachel/evaluation_record.json")
    .read_text()
)
require(
    checkpoint_hash == reference["checkpoint_sha256"],
    "Checkpoint differs from the evaluated baseline.",
)

free, total = torch.cuda.mem_get_info(0)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print(f"Free VRAM: {free / 1024**3:.2f} GiB", flush=True)
require(free >= 6 * 1024**3, "Less than 6 GiB operational headroom.")

out = BASE / "nnunet_runs" / job_id
out.mkdir(parents=True, exist_ok=False)
(out / "input_manifest.json").write_text(manifest_path.read_text())
(out / "inference_script.py").write_text(Path(__file__).read_text())

command = [
    "nnUNetv2_predict",
    "-i", str(input_dir), "-o", str(out),
    "-d", "501", "-c", "2d", "-f", "0",
    "-tr", "nnUNetTrainer_250epochs",
    "-p", "nnUNetPlans",
    "-chk", "checkpoint_best.pth",
    "-device", "cuda", "-npp", "2", "-nps", "2",
    "--not_on_device", "--save_probabilities", "--disable_progress_bar",
]

record = {
    "status": "running",
    "job_id": job_id,
    "checkpoint_sha256": checkpoint_hash,
    "nnunet_version": version("nnunetv2"),
    "torch_version": torch.__version__,
    "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
    "command": command,
    "ground_truth_available": False,
}
record_path = out / "run_record.json"
record_path.write_text(json.dumps(record, indent=2) + "\n")

try:
    subprocess.run(command, cwd=ROOT, check=True)

    for case_id in sorted(ids):
        with np.load(out / f"{case_id}.npz", allow_pickle=False) as data:
            probabilities = data["probabilities"]
            require(
                probabilities.shape == (2, 1, 496, 622),
                f"Unexpected probability shape: {case_id}",
            )
            require(np.isfinite(probabilities).all(), f"Nonfinite values: {case_id}")
            require(
                probabilities.min() >= -1e-5
                and probabilities.max() <= 1 + 1e-5,
                f"Invalid probability range: {case_id}",
            )
            require(
                np.allclose(probabilities.sum(axis=0), 1, atol=1e-3),
                f"Probabilities do not sum to one: {case_id}",
            )

    dataset = json.loads((out / "dataset.json").read_text())
    print("Dataset labels:", dataset.get("labels"), flush=True)
    record["dataset_labels"] = dataset.get("labels")
    record["status"] = "complete"
    record["completed_cases"] = len(ids)

except Exception as error:
    record["status"] = "failed"
    record["error"] = str(error)
    raise

finally:
    record_path.write_text(json.dumps(record, indent=2) + "\n")

print("SUCCESS: 24 new scans; nnU-Net probabilities verified.", flush=True)
print("Results:", out, flush=True)
