"""Reuse the working PBS setup. Does not submit a job."""
from pathlib import Path
import argparse, re

def make_job(source):
    old='src/run_automatic_sam_probe.py'
    if source.count(old)!=1 or 'auto_sam_' not in source:
        raise RuntimeError('Unexpected existing PBS script. No file changed.')
    result=source.replace(old,'src/run_oct_abc.py').replace('auto_sam_','auto_abc_')
    result,n=re.subn(r'^#PBS\s+-N\s+[^\n]+','#PBS -N oct-sam-abc',result,flags=re.MULTILINE)
    if n!=1: raise RuntimeError('Expected one PBS job name.')
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/home/btech10862.24/OCT-RTFL')); args=ap.parse_args()
    for name in ['run_oct_abc.py','experiment_support.py']:
        p=args.root/'src'/name
        compile(p.read_text(),str(p),'exec')
    target=args.root/'jobs/predict_oct_abc.pbs'
    content=make_job((args.root/'jobs/predict_automatic_sam_probe.pbs').read_text())
    if target.exists() and target.read_text()!=content: raise FileExistsError(f'Preserved existing file: {target}')
    target.write_text(content)
    print(f'Created {target}; existing resources and GPU setup retained. Not submitted.')
if __name__=='__main__': main()
