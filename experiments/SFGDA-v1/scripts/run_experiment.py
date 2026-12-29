"""One approved dataset and shift per invocation, all directions frozen together."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
from pathlib import Path
from common import EXP, ROOT, PLAN, MAIN, VARIANTS, sha, read, save, run, kind, source_curve_path


def snapshot():
    files = [EXP/'configs/plan.json',EXP/'docs/EXPERIMENT_DESIGN.md',
             ROOT/'docs/source_free_protocol.md',ROOT/'docs/experiment_sop.md',
             ROOT/'sfgda/index_sha256.json']
    for folder in (EXP/'src',EXP/'scripts',EXP/'tests',ROOT/'sfgda'):
        files.extend(folder.glob('*.py'))
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def authorize(a,registration):
    path = a.approval_file.resolve(strict=True)
    if path.is_relative_to(ROOT) or os.access(path,os.W_OK) or not path.is_file():
        raise PermissionError('require external approval immutable to runner')
    record = read(path)
    expected = dict(id=a.run_id,dataset=a.dataset,shift=a.shift,review='PASS',
                    user_authorized=True,controller_approved=True,primary_method=MAIN,
                    snapshot=snapshot(),gpu_index=a.gpu_index,output=str(a.out),
                    actions=['prepare_shards','train_source','adapt_target','freeze_and_score'])
    if (any(record.get(k)!=v for k,v in expected.items()) or not record.get('test_evidence')
            or not record.get('reviewer') or record.get('reviewer')==record.get('author')
            or not record.get('author') or not record.get('controller')
            or (registration['stage'].startswith('phase2') and record.get('phase1_gate')!='PASS')):
        raise PermissionError('missing or stale approval')
    if not record.get('raw'):
        raise PermissionError('missing raw pins')
    return sha(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('raw',type=Path)
    p.add_argument('dataset',choices=[r['dataset'] for r in PLAN['dataset_registrations']])
    p.add_argument('shift',choices=('node','edge'))
    p.add_argument('run_id')
    p.add_argument('out',type=Path)
    p.add_argument('--gpu-index',type=int)
    p.add_argument('--approval-file',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    a = p.parse_args()
    a.out = a.out.resolve()
    reg = next(r for r in PLAN['dataset_registrations'] if r['dataset']==a.dataset)
    approval = authorize(a,reg)
    root = a.out
    root.mkdir()
    inputs = root/'inputs'
    run('prepare_shards',a.raw,a.dataset,a.shift,inputs,'--approval-file',a.approval_file,'--pin',approval)
    meta = read(inputs/'roster.json')
    if meta['classes'] != reg['classes']:
        raise ValueError('unregistered class order')
    grid = dict(id=a.run_id,dataset=a.dataset,shift=a.shift,pairs=[list(pair) for pair in itertools.permutations(range(4),2)],
                seeds=PLAN['seeds'],dims=[4,8],variants=VARIANTS,approval=approval,
                roster=sha(inputs/'roster.json'))
    save(root/'grid.json',grid)
    grid_pin = sha(root/'grid.json')
    if a.workers < 1:
        raise ValueError('workers must be >= 1')
    gpu = [] if a.gpu_index is None else ['--gpu-index',a.gpu_index]
    source_pins = {}
    for s in range(4):
        source_meta = inputs/f'{s}.json'
        if read(source_meta) != dict(domain=meta['domains'][s], n=meta['n'], classes=reg['classes']):
            raise ValueError('source metadata mismatch')
        source_pins[s] = sha(source_meta)
    units = [
        (s, seed, d, k, [v for v in (VARIANTS if d==4 else [MAIN]) if kind(v)==k])
        for s, seed, d in itertools.product(range(4), grid['seeds'], grid['dims'])
        for k in sorted(set(map(kind, VARIANTS if d==4 else [MAIN])))
    ]

    def execute_unit(item):
        s, seed, d, k, k_variants = item
        model = root/f'{s}_{seed}_{d}_{k}.pt'
        run('train_source',inputs,s,seed,model,'--kind',k,'--d',d,
            '--source-pin',source_pins[s],*gpu)
        pin = read(model.with_suffix('.json'))['pin']
        for t in range(4):
            if t==s:
                continue
            out = root/f'{s}_{t}_{seed}_{d}_{k}'
            out.mkdir()
            run('adapt_target',model,pin,inputs/f'{t}.npz',meta['domains'][t]['pin'],
                out,a.run_id,s,t,'--variants',*k_variants,
                '--use-landlock','--deny',inputs/f'{s}.npz',inputs/f'{s}.txt',
                inputs/f'{t}.txt',source_curve_path(model),cwd=out)

    if a.workers == 1:
        for item in units:
            execute_unit(item)
    else:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(execute_unit, units))
    if authorize(a,reg)!=approval or read(root/'grid.json')!=grid:
        raise PermissionError('approval or grid changed')
    run('freeze_and_score',root,'--grid-pin',grid_pin)


if __name__=='__main__':
    main()
