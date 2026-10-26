"""Validated input loading and diagnostic metrics shared with the previous experiment."""

from pathlib import Path
import hashlib, json
import numpy as np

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
