
from pathlib import Path
import hashlib
import html
import json
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

RUN = Path('/home/btech10862.24/OCT-RTFL/outputs/automatic_sam_probe/v1/sam_points_runs/27232.rachel')
OUT = RUN / 'review_v2'
OUT.mkdir(parents=True, exist_ok=True)
cases = json.loads((RUN / 'prompts.json').read_text())['cases']

def load_case(case):
    cid = case['case_id']
    path = Path(case['image_path'])
    if not path.is_file():
        raise FileNotFoundError(f'Original image unavailable: {path}. Run on Rachel where the native images are stored.')
    if hashlib.sha256(path.read_bytes()).hexdigest() != case['image_sha256']:
        raise ValueError(f'Original image hash changed: {cid}')
    with Image.open(path) as im:
        if im.mode != 'L':
            raise ValueError(f'Expected verified grayscale export: {cid}')
        gray = np.array(im)
    with np.load(RUN / f'{cid}_baseline.npz', allow_pickle=False) as z:
        baseline = z['selected_mask'].astype(bool)
    with np.load(RUN / f'{cid}_sam.npz', allow_pickle=False) as z:
        sam = z['masks'][0].astype(bool)
    if gray.shape != baseline.shape or gray.shape != sam.shape:
        raise ValueError(f'Image/mask dimensions differ: {cid}')
    return gray, baseline, sam

def bounds(mask, x0, x1):
    rows = np.flatnonzero(mask[:, x0:x1].any(axis=1))
    if not len(rows):
        return 0, mask.shape[0]
    return max(0, int(rows[0])-35), min(mask.shape[0], int(rows[-1])+36)

def panel(ax, gray, mask, rect, title):
    x0, x1, y0, y1 = rect
    ax.imshow(gray, cmap='gray', vmin=0, vmax=255, origin='upper', interpolation='nearest')
    if mask is not None and mask.any() and not mask.all():
        ax.contour(mask.astype(np.uint8), levels=[0.5], colors=['#ffb000'], linewidths=0.65)
    ax.set(xlim=(x0-.5, x1-.5), ylim=(y1-.5, y0-.5), title=title,
           xlabel='Original column', ylabel='Original row')
    ax.set_aspect('equal')
    ax.tick_params(labelsize=9)

gallery = []
print(f'Replotting {len(cases)} saved cases. No GPU required.', flush=True)
for i, case in enumerate(cases, 1):
    cid = case['case_id']
    gray, baseline, sam = load_case(case)
    h, w = gray.shape
    union = baseline | sam
    methods = [('Original', None), ('Surface-selected nnU-Net', baseline), ('Raw SAM', sam)]
    # Full image always included: distant false positives cannot disappear in a crop.
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), layout='constrained')
    for ax, (name, mask) in zip(axes, methods):
        panel(ax, gray, mask, (0, w, 0, h), name)
    fig.suptitle(f'{cid} | Full scan | Same intensity scale; outlines only; no smoothing')
    full_path = OUT / f'{cid}_full.png'
    fig.savefig(full_path, dpi=180)
    plt.close(fig)

    # Identical general rule for every case: split width into thirds.
    edges = np.linspace(0, w, 4).astype(int)
    regions = []
    for j, name in enumerate(['Left third', 'Centre third', 'Right third']):
        x0, x1 = int(edges[j]), int(edges[j+1])
        y0, y1 = bounds(union, x0, x1)
        regions.append((name, (x0, x1, y0, y1)))
    # Allocate height from each crop's geometry, avoiding tall empty grid cells.
    heights = [5.1*(r[3]-r[2])/(r[1]-r[0])+0.85 for _, r in regions]
    fig, axes = plt.subplots(3, 3, figsize=(18, sum(heights)+0.5),
                             gridspec_kw={'height_ratios': heights}, layout='constrained')
    for row, (region, rect) in enumerate(regions):
        for col, (name, mask) in enumerate(methods):
            panel(axes[row, col], gray, mask, rect, f'{region} | {name}')
    fig.suptitle(f'{cid} | Regional inspection | Same limits across each row; raw masks')
    detail_path = OUT / f'{cid}_regions.png'
    fig.savefig(detail_path, dpi=180)
    plt.close(fig)
    gallery.append(f'<section id="{cid}"><h2>{cid}</h2><a href="{full_path.name}"><img loading="lazy" src="{full_path.name}"></a><a href="{detail_path.name}"><img loading="lazy" src="{detail_path.name}"></a></section>')
    print(f'[{i}/{len(cases)}] Saved full scan + regional review: {cid}', flush=True)

(OUT / 'index.html').write_text(
    '<!doctype html><meta charset="utf-8"><title>SAM review v2</title>'
    '<style>body{font:18px system-ui;margin:24px}img{width:100%;max-width:1800px}section{border-top:1px solid #aaa;margin:30px 0}</style>'
    '<h1>SAM review v2</h1><p>Saved predictions only. nnU-Net is a baseline, not ground truth. Click figures for full resolution.</p>'
    + '\n'.join(gallery), encoding='utf-8')
print(f'Done: {OUT}\nOpen index.html after downloading review_v2.', flush=True)