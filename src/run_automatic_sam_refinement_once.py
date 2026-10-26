"""One controlled SAM refinement pass. Submit via the existing PBS setup.

--check checks saved inputs on CPU; it does not run SAM or validate remote originals.
No new points, spacing changes, smoothing, filling, or automatic result selection.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from PIL import Image

DEFAULT_PARENT = '/home/btech10862.24/OCT-RTFL/outputs/automatic_sam_probe/v1/sam_points_runs/27232.rachel'
CHECKPOINT_SHA = '6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38'
SAM_REVISION = '2b90b9f5ceec907a1c18123530e92e794ad901a4'
CONFIG = 'configs/sam2.1/sam2.1_hiera_s.yaml'

def require(value, message):
    if not value:
        raise RuntimeError(message)

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def load_saved(parent, case, record):
    cid = case['case_id']
    baseline_path = parent / f'{cid}_baseline.npz'
    require(sha(baseline_path) == record['case_provenance'][cid]['surface_gate_sha256'], f'Baseline changed: {cid}')
    with np.load(baseline_path, allow_pickle=False) as z:
        baseline = z['selected_mask'].astype(bool)
        require(not np.any(baseline & ~z['raw_mask'].astype(bool)), f'Invalid baseline: {cid}')
    with np.load(parent / f'{cid}_sam.npz', allow_pickle=False) as z:
        masks = z['masks']
        logits = z['low_res_logits'].astype(np.float32)
        scores = z['scores']
    require(masks.shape == (1, 800, 1004) and baseline.shape == (800, 1004), f'Shape mismatch: {cid}')
    require(np.isin(masks, [0, 1]).all(), f'Nonbinary mask: {cid}')
    require(logits.shape == (1, 256, 256) and np.isfinite(logits).all(), f'Invalid saved logits: {cid}')
    require(scores.shape == (1,) and np.isfinite(scores).all(), f'Invalid score: {cid}')
    points = np.asarray(case['points'], dtype=np.float32)
    labels = np.asarray(case['labels'], dtype=np.int32)
    require(points.ndim == 2 and points.shape[1] == 2 and labels.shape == (len(points),), f'Prompt shape: {cid}')
    require(np.isfinite(points).all() and np.equal(points, np.round(points)).all(), f'Prompt values: {cid}')
    require(np.isin(labels, [0, 1]).all() and (labels == 1).any() and (labels == 0).any(), f'Prompt labels: {cid}')
    require(((points[:, 0] >= 0) & (points[:, 0] < 1004) & (points[:, 1] >= 0) & (points[:, 1] < 800)).all(), f'Prompt bounds: {cid}')
    xy = points.astype(int)
    require(baseline[xy[labels == 1, 1], xy[labels == 1, 0]].all(), f'Positive outside baseline: {cid}')
    return baseline, masks[0].astype(bool), logits, float(scores[0]), points, labels

def metrics(cid, stage, mask, points, labels, score=None):
    xy = points.astype(int)
    hits = mask[xy[:, 1], xy[:, 0]]
    runs = (mask & ~np.vstack([np.zeros((1, mask.shape[1]), bool), mask[:-1]])).sum(axis=0)
    row = dict(case_id=cid, stage=stage, model_score=score, foreground_pixels=int(mask.sum()),
               positive_points_missed=int((~hits[labels == 1]).sum()),
               negative_points_included=int(hits[labels == 0].sum()))
    for name, sub in [('all', runs), *zip(['left', 'centre', 'right'], np.array_split(runs, 3))]:
        row[name+'_missing_pct'] = float(100*np.mean(sub == 0))
        row[name+'_multiple_pct'] = float(100*np.mean(sub > 1))
    return row

def make_plots(out, cid, gray, baseline, first, refined):
    import matplotlib.pyplot as plt
    h, w = gray.shape
    methods = [('Original', None), ('Surface-selected nnU-Net', baseline),
               ('SAM: points only', first), ('SAM: one refinement pass', refined)]
    def draw(ax, title, mask, rect):
        x0, x1, y0, y1 = rect
        ax.imshow(gray, cmap='gray', vmin=0, vmax=255, origin='upper', interpolation='nearest')
        if mask is not None and mask.any() and not mask.all():
            ax.contour(mask.astype(np.uint8), [0.5], colors=['#ffb000'], linewidths=.65)
        ax.set(title=title, xlim=(x0-.5, x1-.5), ylim=(y1-.5, y0-.5),
               xlabel='Original column', ylabel='Original row', aspect='equal')
        ax.tick_params(labelsize=8)
    fig, axes = plt.subplots(1, 4, figsize=(23, 6), constrained_layout=True)
    for ax, (name, mask) in zip(axes, methods):
        draw(ax, name, mask, (0, w, 0, h))
    fig.suptitle(f'{cid} | Same points; one extra pass with saved SAM logits | No ground truth')
    fig.savefig(out / f'{cid}_full.png', dpi=160)
    plt.close(fig)
    union = baseline | first | refined
    edges = np.linspace(0, w, 4).astype(int)
    regions = []
    for x0, x1 in zip(edges[:-1], edges[1:]):
        occupied = np.flatnonzero(union[:, x0:x1].any(axis=1))
        y0, y1 = (max(0, int(occupied[0])-35), min(h, int(occupied[-1])+36)) if occupied.size else (0, h)
        regions.append((int(x0), int(x1), y0, y1))
    heights = [5*(r[3]-r[2])/(r[1]-r[0])+.85 for r in regions]
    fig, axes = plt.subplots(3, 4, figsize=(23, sum(heights)+.5),
                             gridspec_kw={'height_ratios': heights}, constrained_layout=True)
    for i, (region, rect) in enumerate(zip(['Left', 'Centre', 'Right'], regions)):
        for j, (name, mask) in enumerate(methods):
            draw(axes[i, j], f'{region} | {name}', mask, rect)
    fig.suptitle(f'{cid} | Identical limits in each row; raw masks, no smoothing')
    fig.savefig(out / f'{cid}_regions.png', dpi=160)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=Path(DEFAULT_PARENT))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    parent = args.parent.resolve()
    previous = json.loads((parent/'run_record.json').read_text())
    prompt_path = parent/'prompts.json'
    prompt_record = json.loads(prompt_path.read_text())
    cases = prompt_record['cases']
    require(previous['status'] == 'complete', 'Parent run is incomplete.')
    require(previous['mask_input_used'] is False and previous['multimask_output'] is False and previous['postprocessing'] is False, 'Unexpected parent method.')
    require(previous['checkpoint_sha256'] == CHECKPOINT_SHA and previous['sam_revision'] == SAM_REVISION and previous['config'] == CONFIG, 'Unexpected parent model.')
    require(sha(prompt_path) == previous['prompt_sha256'], 'Parent prompts changed.')
    require(len(cases) == 24 and len({c['case_id'] for c in cases}) == 24, 'Expected 24 unique cases.')
    require(set(previous['completed_cases']) == {c['case_id'] for c in cases}, 'Parent case set differs.')
    source_hashes = {}
    for case in cases:
        load_saved(parent, case, previous)
        cid = case['case_id']
        source_hashes[cid] = {'sam_npz_sha256': sha(parent/f'{cid}_sam.npz'),
                              'baseline_sha256': sha(parent/f'{cid}_baseline.npz')}
    print('PASS: saved logits, baseline hashes, prompts and all 24 cases verified.', flush=True)
    if args.check:
        print('CPU check only. Original images and GPU inference have not been checked.', flush=True)
        return

    job_id = os.environ.get('PBS_JOBID')
    require(bool(job_id) and bool(os.environ.get('CUDA_VISIBLE_DEVICES')), 'Submit using the PBS job; do not run inference in the login terminal.')
    import torch
    import matplotlib
    matplotlib.use('Agg')
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expected one visible CUDA GPU.')
    require(torch.__version__ == previous['torch'], 'Torch version differs from parent; use the same oct_sam environment.')
    dtype = {'torch.bfloat16': torch.bfloat16, 'torch.float16': torch.float16}.get(previous['autocast_dtype'])
    require(dtype is not None, 'Unknown parent precision.')
    require(dtype != torch.bfloat16 or torch.cuda.is_bf16_supported(), 'Parent BF16 precision unavailable.')
    checkpoint = Path.home()/'research_tools/checkpoints/sam2.1_hiera_small.pt'
    repo = Path.home()/'research_tools/sam2'
    require(sha(checkpoint) == CHECKPOINT_SHA, 'Checkpoint changed.')
    rev = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    require(rev == SAM_REVISION, 'SAM revision changed.')
    free, _ = torch.cuda.mem_get_info(0)
    print(f'GPU: {torch.cuda.get_device_name(0)} | Free VRAM: {free/1024**3:.2f} GiB', flush=True)
    require(free >= 6*1024**3, 'Less than 6 GiB operational headroom.')
    out = parent.parent.parent/'sam_refine_once_runs'/job_id
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(prompt_path, out/'prompts.json')
    shutil.copy2(parent/'run_record.json', out/'parent_run_record.json')
    shutil.copy2(Path(__file__), out/'inference_script.py')
    record = dict(status='running', job_id=job_id, parent_run=str(parent),
                  method='same_points_plus_parent_sam_logits_one_pass',
                  checkpoint_sha256=CHECKPOINT_SHA, sam_revision=rev, config=CONFIG,
                  torch=torch.__version__, python=sys.version, autocast_dtype=str(dtype),
                  prompt_sha256=sha(prompt_path), source_hashes=source_hashes,
                  mask_input_used=True, mask_input_source='parent_SAM_low_res_logits',
                  additional_passes=1, changed_points=False, multimask_output=False,
                  postprocessing=False, ground_truth_available=False, completed_cases=[])
    rows = []
    write_json(out/'run_record.json', record)
    try:
        model = build_sam2(CONFIG, str(checkpoint), device='cuda', apply_postprocessing=False)
        model.eval()
        predictor = SAM2ImagePredictor(model, mask_threshold=0, max_hole_area=0, max_sprinkle_area=0)
        for number, case in enumerate(cases, 1):
            cid = case['case_id']
            print(f'[{number}/{len(cases)}] Refining {cid}', flush=True)
            baseline, first, prior_logits, first_score, points, labels = load_saved(parent, case, previous)
            require(sha(parent/f'{cid}_sam.npz') == source_hashes[cid]['sam_npz_sha256'], f'Parent prediction changed: {cid}')
            image_path = Path(case['image_path'])
            require(sha(image_path) == case['image_sha256'], f'Original changed: {cid}')
            with Image.open(image_path) as im:
                require(im.mode == 'L' and im.size == (1004, 800), f'Unexpected original format: {cid}')
                gray = np.array(im)
            rgb = np.repeat(gray[..., None], 3, axis=2)
            with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
                predictor.set_image(rgb)
                masks, scores, logits = predictor.predict(
                    point_coords=points, point_labels=labels,
                    mask_input=prior_logits, multimask_output=False,
                )
            require(masks.shape == (1, 800, 1004) and np.isin(masks, [0, 1]).all(), f'Invalid refined mask: {cid}')
            require(scores.shape == (1,) and np.isfinite(scores).all() and logits.shape == (1, 256, 256) and np.isfinite(logits).all(), f'Invalid refined output: {cid}')
            masks = masks.astype(bool)
            refined = masks[0]
            np.savez_compressed(out/f'{cid}_sam.npz', masks=masks, scores=scores, low_res_logits=logits)
            Image.fromarray(refined.astype(np.uint8)*255).save(out/f'{cid}_sam.png')
            shutil.copy2(parent/f'{cid}_sam.npz', out/f'{cid}_points_only.npz')
            shutil.copy2(parent/f'{cid}_baseline.npz', out/f'{cid}_baseline.npz')
            for stage, mask, score in [('nnunet_surface', baseline, None), ('sam_points_only', first, first_score), ('sam_refined_once', refined, float(scores[0]))]:
                rows.append(metrics(cid, stage, mask, points, labels, score))
            make_plots(out, cid, gray, baseline, first, refined)
            predictor.reset_predictor()
            record['completed_cases'].append(cid)
            write_json(out/'summary.json', rows)
            with (out/'comparison_summary.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            write_json(out/'run_record.json', record)
            print(f'Saved {cid}', flush=True)
        record['status'] = 'complete'
    except Exception as error:
        record.update(status='failed', error=str(error))
        raise
    finally:
        write_json(out/'run_record.json', record)
    print(f'SUCCESS: 24 scans; one refinement pass. Results: {out}', flush=True)
    print('Quality not established: compare raw outputs against the baseline; no result is automatically accepted.', flush=True)

if __name__ == '__main__':
    main()
