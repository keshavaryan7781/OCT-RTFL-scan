
from pathlib import Path
import re

ROOT = Path('/home/btech10862.24/OCT-RTFL')

def make_job(source):
    old = 'src/run_automatic_sam_probe.py'
    new = 'src/run_automatic_sam_refinement_once.py'
    if source.count(old) != 1:
        raise RuntimeError('Expected exactly one original SAM script invocation in the existing PBS file.')
    if 'auto_sam_' not in source:
        raise RuntimeError('Expected the existing auto_sam_ log naming. No job file was changed.')
    result = source.replace(old, new).replace('auto_sam_', 'auto_refine_')
    result, count = re.subn(r'^#PBS\s+-N\s+[^\n]+', '#PBS -N oct-sam-refine', result, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError('Expected one PBS job-name directive. No job file was changed.')
    return result

def main():
    script = ROOT/'src/run_automatic_sam_refinement_once.py'
    if not script.is_file():
        raise FileNotFoundError(f'Place the complete inference script at {script} first.')
    compile(script.read_text(), str(script), 'exec')
    source = ROOT/'jobs/predict_automatic_sam_probe.pbs'
    output = ROOT/'jobs/refine_automatic_sam_once.pbs'
    result = make_job(source.read_text())
    if output.exists() and output.read_text() != result:
        raise FileExistsError(f'Preserving different existing job file: {output}')
    output.write_text(result)
    print(f'Created: {output}\nExisting GPU setup preserved. Job not yet submitted.')

if __name__ == '__main__':
    main()
