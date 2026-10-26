"""CPU preview or PBS-only SAM A/B/C experiment. No denoising or mask cleanup."""
from pathlib import Path
import argparse, csv, json, os, shutil, subprocess, sys
import numpy as np
from PIL import Image
from experiment_support import (require, sha, write_json, load_saved, metrics,
    DEFAULT_PARENT, CHECKPOINT_SHA, SAM_REVISION, CONFIG)


def crop_plan(baseline, points):
    h, w = baseline.shape
    width, stride, margin = min(512, w), 256, 96
    starts = sorted(set(list(range(0, max(1, w-width+1), stride)) + [w-width]))
    boxes = []
    for x0 in starts:
        x1 = x0 + width
        p = points[(points[:, 0] >= x0) & (points[:, 0] < x1)]
        ys = np.flatnonzero(baseline[:, x0:x1].any(axis=1))
        require(len(p) > 0 and len(ys) > 0, 'Crop has no prompts or baseline support.')
        low, high = min(float(ys[0]), float(p[:, 1].min())), max(float(ys[-1]), float(p[:, 1].max()))
        height = min(h, max(384, int(np.ceil(high-low+1))+2*margin))
        y0 = max(0, min(h-height, int(np.floor((low+high-height+1)/2))))
        boxes.append((x0, y0, x1, y0+height))
    return boxes


def local_prompts(points, labels, box):
    x0,y0,x1,y1 = box
    keep = ((points[:,0]>=x0)&(points[:,0]<x1)&(points[:,1]>=y0)&(points[:,1]<y1))
    require(np.any(labels[keep] == 1), 'Crop has no positive prompt; refusing unprompted inference.')
    return points[keep]-np.array([x0,y0], np.float32), labels[keep], np.flatnonzero(keep)


def weight(shape):
    # Positive weights at crop edges; deterministic overlap fusion, not smoothing.
    h,w = shape
    return np.outer(np.maximum(np.hanning(h), .05), np.maximum(np.hanning(w), .05)).astype(np.float32)


def preview(path, gray, enhanced, boxes):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(1,3,figsize=(18,6),constrained_layout=True)
    for ax, im, title in zip(axes,[gray,enhanced,gray],['A: original','B: CLAHE 1.0 / 8x8 tiles','C: native-pixel crop extents']):
        ax.imshow(im,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.set_title(title); ax.set_xlabel('Original column'); ax.set_ylabel('Original row')
    for i,(x0,y0,x1,y1) in enumerate(boxes):
        axes[2].add_patch(Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,fill=False,edgecolor=f'C{i}',lw=1))
    fig.savefig(path,dpi=150); plt.close(fig)


def compare(path, gray, baseline, results, coverage):
    import matplotlib.pyplot as plt
    methods=[('Surface-selected nnU-Net',baseline),*[(k,v) for k,v in results.items()]]
    h,w=gray.shape
    for regional in [False,True]:
        regions=[(0,w,0,h)]
        if regional:
            regions=[]
            union=baseline.copy()
            for mask in results.values(): union |= mask
            edges=np.linspace(0,w,4,dtype=int)
            for a,b in zip(edges[:-1],edges[1:]):
                yy=np.flatnonzero(union[:,a:b].any(axis=1))
                regions.append((a,b,max(0,int(yy[0])-35) if len(yy) else 0,min(h,int(yy[-1])+36) if len(yy) else h))
        fig,axes=plt.subplots(len(regions),4,figsize=(22,5*len(regions)),squeeze=False,constrained_layout=True)
        for row,(x0,x1,y0,y1) in enumerate(regions):
            for ax,(name,mask) in zip(axes[row],methods):
                ax.imshow(gray,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
                if mask.any() and not mask.all(): ax.contour(mask,[.5],colors=['#ffb000'],linewidths=.6)
                if name=='C_crops' and coverage.any() and not coverage.all(): ax.contour(coverage,[.5],colors=['cyan'],linewidths=.6)
                ax.set(title=name,xlim=(x0-.5,x1-.5),ylim=(y1-.5,y0-.5),aspect='equal')
        fig.suptitle('Raw predictions on ORIGINAL image | No ground truth | Cyan: crop coverage boundary')
        fig.savefig(path.with_name(path.name+('_regions.png' if regional else '_full.png')),dpi=140); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent',type=Path,default=Path(DEFAULT_PARENT))
    ap.add_argument('--mode',choices=['preview','infer'],default='infer')
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    parent=args.parent.resolve()
    previous=json.loads((parent/'run_record.json').read_text())
    prompt_path=parent/'prompts.json'
    cases=json.loads(prompt_path.read_text())['cases']
    require(previous['status']=='complete' and previous['checkpoint_sha256']==CHECKPOINT_SHA and previous['sam_revision']==SAM_REVISION and previous['config']==CONFIG,'Unexpected parent run/model.')
    require(previous['mask_input_used'] is False and previous['multimask_output'] is False and previous['postprocessing'] is False,'Unexpected parent settings.')
    require(sha(prompt_path)==previous['prompt_sha256'],'Prompt hash mismatch.')
    require(len(cases)==24 and len({c['case_id'] for c in cases})==24,'Expected 24 unique cases.')
    require(set(previous['completed_cases'])=={c['case_id'] for c in cases},'Parent case mismatch.')
    prepared=[]
    for c in cases:
        cid=c['case_id']; require(__import__('re').fullmatch(r'target_\d{5}',cid),'Invalid case ID.')
        baseline,old,_,_,points,labels=load_saved(parent,c,previous)
        image_path=Path(c['image_path'])
        require(sha(image_path)==c['image_sha256'],f'Image hash mismatch: {cid}')
        with Image.open(image_path) as im:
            require(im.mode=='L' and im.size==(1004,800),f'Expected original grayscale: {cid}')
            gray=np.array(im)
        boxes=crop_plan(baseline,points)
        for box in boxes: local_prompts(points,labels,box)
        prepared.append((c,gray,baseline,old,points,labels,boxes))
    print('PASS: 24 original images, baseline files and unchanged prompts verified.',flush=True)
    predictor=None
    if args.mode=='infer':
        require(os.environ.get('PBS_JOBID') and os.environ.get('CUDA_VISIBLE_DEVICES'),'GPU inference must run through the existing PBS job.')
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Expected one visible GPU.')
        require(torch.__version__==previous['torch'],'Use original oct_sam torch version.')
        dtype={'torch.bfloat16':torch.bfloat16,'torch.float16':torch.float16}.get(previous['autocast_dtype'])
        require(dtype is not None,'Unknown precision.')
        require(dtype != torch.bfloat16 or torch.cuda.is_bf16_supported(),'BF16 unavailable.')
        checkpoint=Path.home()/'research_tools/checkpoints/sam2.1_hiera_small.pt'
        require(sha(checkpoint)==CHECKPOINT_SHA,'Checkpoint changed.')
        rev=subprocess.check_output(['git','-C',str(Path.home()/'research_tools/sam2'),'rev-parse','HEAD'],text=True).strip()
        require(rev==SAM_REVISION,'SAM revision changed.')
        require(torch.cuda.mem_get_info()[0]>=6*1024**3,'Less than 6 GiB free GPU memory.')
        model=build_sam2(CONFIG,str(checkpoint),device='cuda',apply_postprocessing=False); model.eval()
        predictor=SAM2ImagePredictor(model,mask_threshold=0,max_hole_area=0,max_sprinkle_area=0)
    default=parent.parent.parent/'abc_runs'/(os.environ.get('PBS_JOBID','preview') if args.mode=='infer' else 'preview_v1')
    out=args.output or default
    out.mkdir(parents=True,exist_ok=False)
    for source,name in [(prompt_path,'prompts.json'),(parent/'run_record.json','parent_run_record.json'),(Path(__file__),'run_oct_abc.py'),(Path(__file__).with_name('experiment_support.py'),'experiment_support.py')]: shutil.copy2(source,out/name)
    record=dict(status='running',mode=args.mode,parent=str(parent),opencv=cv2.__version__,numpy=np.__version__,python=sys.version,checkpoint_sha256=CHECKPOINT_SHA,sam_revision=SAM_REVISION,config=CONFIG,autocast_dtype=previous['autocast_dtype'],prompt_sha256=sha(prompt_path),clahe={'clipLimit':1.0,'tileGridSize':[8,8]},denoising=False,mask_cleanup=False,mask_input=False,multimask_output=False,ground_truth_available=False,crop_method='baseline-guided ROI; unchanged local subset of points; weighted native-resolution logit fusion',crop_caveat='C changes field of view, prompt subset and model scaling together; outside coverage is unobserved, not validated background.',completed_cases=[],cases={})
    write_json(out/'run_record.json',record); rows=[]
    try:
        for n,(c,gray,baseline,old,points,labels,boxes) in enumerate(prepared,1):
            cid=c['case_id']; dest=out/cid; dest.mkdir()
            shutil.copy2(parent/f'{cid}_baseline.npz',dest/'baseline.npz')
            enhanced=cv2.createCLAHE(clipLimit=1.0,tileGridSize=(8,8)).apply(gray)
            Image.fromarray(gray).save(dest/'original.png'); Image.fromarray(enhanced).save(dest/'clahe.png')
            preview(dest/'input_preview.png',gray,enhanced,boxes)
            crop_info=[]
            for i,box in enumerate(boxes):
                x0,y0,x1,y1=box; pp,ll,indices=local_prompts(points,labels,box)
                Image.fromarray(gray[y0:y1,x0:x1]).save(dest/f'crop_{i}.png')
                crop_info.append(dict(box_xyxy=list(box),prompt_indices=indices.tolist(),local_points=pp.tolist(),labels=ll.tolist()))
            write_json(dest/'crops.json',crop_info)
            record['cases'][cid]={'original_sha256':c['image_sha256'],'baseline_sha256':sha(parent/f'{cid}_baseline.npz'),'crops':crop_info}
            if predictor is not None:
                def predict(im,pp,ll):
                    with torch.inference_mode(),torch.autocast('cuda',dtype=dtype):
                        predictor.set_image(np.repeat(im[...,None],3,axis=2))
                        logits,scores,low=predictor.predict(point_coords=pp,point_labels=ll,multimask_output=False,return_logits=True)
                    require(logits.shape==(1,*im.shape) and np.isfinite(logits).all() and np.isfinite(scores).all() and np.isfinite(low).all(),'Invalid prediction.')
                    return logits[0].astype(np.float32),scores,low
                results={}
                for name,im in [('A_original',gray),('B_clahe',enhanced)]:
                    logit,scores,low=predict(im,points,labels); mask=logit>0; results[name]=mask
                    np.savez_compressed(dest/f'{name}.npz',mask=mask,logits=logit,scores=scores,low_res_logits=low)
                    rows.append(metrics(cid,name,mask,points,labels,float(scores[0])))
                # Explicit control reproducibility result; never silently assume equality.
                record['cases'][cid]['A_disagreement_pixels_vs_parent']=int(np.count_nonzero(results['A_original'] != old))
                total=np.zeros(gray.shape,np.float32); denom=np.zeros_like(total)
                for i,box in enumerate(boxes):
                    x0,y0,x1,y1=box; pp,ll,indices=local_prompts(points,labels,box)
                    logit,scores,low=predict(gray[y0:y1,x0:x1],pp,ll)
                    np.savez_compressed(dest/f'C_crop_{i}.npz',mask=logit>0,logits=logit,scores=scores,low_res_logits=low,box_xyxy=box,prompt_indices=indices)
                    ww=weight(logit.shape); total[y0:y1,x0:x1]+=logit*ww; denom[y0:y1,x0:x1]+=ww
                coverage=denom>0; fused=np.full(gray.shape,np.nan,np.float32); fused[coverage]=total[coverage]/denom[coverage]
                results['C_crops']=coverage & (fused>0)
                np.savez_compressed(dest/'C_crops.npz',mask=results['C_crops'],logits=fused,coverage=coverage)
                rows.append(metrics(cid,'C_crops',results['C_crops'],points,labels,None))
                for row in rows[-3:]: row['image_coverage_pct']=float(coverage.mean()*100) if row['stage']=='C_crops' else 100.0
                rows.append({**metrics(cid,'nnunet_surface',baseline,points,labels), 'image_coverage_pct':100.0})
                compare(dest/cid,gray,baseline,results,coverage)
                predictor.reset_predictor()
                with (out/'comparison_summary.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            record['completed_cases'].append(cid); write_json(out/'run_record.json',record)
            print(f'[{n}/24] Saved {cid}',flush=True)
        links='\n'.join(f'<li><a href="{c["case_id"]}/input_preview.png">{c["case_id"]}: inputs</a>' + (f' | <a href="{c["case_id"]}/{c["case_id"]}_regions.png">regions</a> | <a href="{c["case_id"]}/{c["case_id"]}_full.png">full</a>' if predictor is not None else '') + '</li>' for c in cases)
        (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>OCT A/B/C review</title><h1>OCT A/B/C development experiment</h1><p>No denoising. No ground truth. Crop coverage is saved separately; outside is unobserved.</p><ul>'+links+'</ul>')
        record['status']='complete'
    except Exception as e:
        record.update(status='failed',error=str(e)); raise
    finally: write_json(out/'run_record.json',record)
    print(f'SUCCESS: {args.mode}. Results: {out}',flush=True)
    print('Coverage and fragmentation are diagnostics, not accuracy. No result automatically accepted.')

if __name__=='__main__': main()
