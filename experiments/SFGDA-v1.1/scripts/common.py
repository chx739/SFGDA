import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
sys.path[:0] = [str(ROOT),str(EXP)]
PLAN = json.loads((EXP/'configs/plan.json').read_text())
MAIN = PLAN['primary_method']
VARIANTS = [MAIN,*PLAN['controls']]
SPECIAL = ('plain_source_gin','ig_v11_no_base')


def kind(v):
    if v in ('ttbn_source_gin','ttbn_im_uniform_plain'):
        return 'plain_source_gin'
    return v if v in SPECIAL else 'joint'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    with Path(path).open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)
        f.write('\n')


def read(path):
    return json.loads(Path(path).read_bytes())


def run(name, *args, cwd=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if name == "adapt_target":
        env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run([sys.executable,'-B',str(HERE/(name+'.py')),*map(str,args)],
                   check=True, cwd=cwd, env=env)


def unit(run_id,s,t,seed,d,variant):
    return f'{run_id}_{s}_{t}_{seed}_{d}_{variant}'


def source_curve_path(model):
    return model.parent/'source_only'/model.stem/'source_gain_curve.json'
