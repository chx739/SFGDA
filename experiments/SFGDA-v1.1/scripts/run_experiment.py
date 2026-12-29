"""One phase per invocation. All datasets and shifts freeze before any scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
from pathlib import Path
from common import EXP, ROOT, PLAN, MAIN, VARIANTS, sha, read, save, run, kind, source_curve_path


def snapshot():
    files = [EXP/'docs/DESIGN_DRAFT_CN.md',EXP/'configs/plan.json',EXP/'docs/EXPERIMENT_DESIGN.md',
             ROOT/'docs/source_free_protocol.md',ROOT/'docs/experiment_sop.md',
             ROOT/'sfgda/index_sha256.json']
    for folder in (EXP/'src',EXP/'scripts',EXP/'tests',ROOT/'sfgda'):
        files.extend(folder.glob('*.py'))
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def authorize(a):
    path = a.approval_file.resolve(strict=True)
    if (os.geteuid()==0 or path.stat().st_mode & 0o222 or path.stat().st_uid==os.geteuid()
            or path.is_relative_to(ROOT) or os.access(path,os.W_OK) or not path.is_file()):
        raise PermissionError('require external approval immutable to runner')
    record = read(path)
    expected = dict(id=a.run_id,phase=a.phase,review='PASS',
                    user_authorized=True,controller_approved=True,primary_method=MAIN,
                    snapshot=snapshot(),gpu_index=a.gpu_index,output=str(a.out),
                    actions=['prepare_shards','train_source','adapt_target','freeze_and_score'])
    # JSON booleans and integral floats compare equal to Python integers.
    if 'gpu_index' in record and type(record['gpu_index']) is not int:
        raise PermissionError('invalid gpu_index')
    if 'gpu_indices' in record:
        indices = record['gpu_indices']
        if type(indices) is not list or any(type(g) is not int for g in indices):
            raise PermissionError('invalid gpu_indices')
    if record.get('gpu_indices',[record.get('gpu_index')]) != a.gpu_indices:
        raise PermissionError('approved device mismatch')
    if len(a.gpu_indices)>1:
        del expected['gpu_index']
        expected['gpu_indices'] = a.gpu_indices
    if (record.get('user_authorized') is not True or record.get('controller_approved') is not True
            or any(record.get(k)!=v for k,v in expected.items()) or not record.get('test_evidence')
            or not record.get('reviewer') or record.get('reviewer')==record.get('author')
            or not record.get('author') or not record.get('controller')
            or (a.phase=='phase2' and record.get('phase1_gate')!='PASS')):
        raise PermissionError('missing or stale approval')
    if not record.get('raw'):
        raise PermissionError('missing raw pins')
    if a.phase=='phase2':
        prior = Path(record['phase1_summary'])
        if sha(prior)!=record['phase1_sha256']:
            raise PermissionError('phase1 summary digest mismatch')
        summary = read(prior)
        if (summary.get('phase')!='phase1' or summary.get('rescored') is not True
                or summary.get('phase1_gate_report',{}).get('passed') is not True):
            raise PermissionError('phase1 gate failed')
    return sha(path)


def execute(a,root,reg,shift,approval,gpu_index):
    fixture = reg['dataset']=='Synthetic'
    dataset = reg['dataset']
    root.mkdir()
    inputs = root/'inputs'
    args = (['--synthetic-parts',*a.synthetic_parts] if fixture else
            ['--approval-file',a.approval_file,'--pin',approval])
    run('prepare_shards',a.raw if fixture else a.raw/dataset,dataset,shift,inputs,*args)
    meta = read(inputs/'roster.json')
    if meta['classes'] != reg['classes']:
        raise ValueError('unregistered class order')
    grid = dict(id=f'{a.run_id}_{dataset}_{shift}',dataset=dataset,shift=shift,
                pairs=[list(pair) for pair in itertools.permutations(range(4),2)],
                seeds=PLAN['seeds'],dims=[4,8],variants=VARIANTS,approval=approval,
                roster=sha(inputs/'roster.json'))
    if fixture:
        grid.update(pairs=[[0,1]],seeds=[0])
    save(root/'grid.json',grid)
    grid_pin = sha(root/'grid.json')
    if a.workers < 1:
        raise ValueError('workers must be >= 1')
    gpu = [] if gpu_index is None else ['--gpu-index',gpu_index]
    source_pins = {}
    sources = sorted({s for s,t in grid['pairs']})
    for s in sources:
        source_meta = inputs/f'{s}.json'
        if read(source_meta) != dict(domain=meta['domains'][s], n=meta['n'], classes=reg['classes']):
            raise ValueError('source metadata mismatch')
        source_pins[s] = sha(source_meta)
    units = [
        (s, seed, d, k, [v for v in (VARIANTS if d==4 else [MAIN]) if kind(v)==k])
        for s, seed, d in itertools.product(sources, grid['seeds'], grid['dims'])
        for k in sorted(set(map(kind, VARIANTS if d==4 else [MAIN])))
    ]

    def execute_unit(item):
        s, seed, d, k, k_variants = item
        model = root/f'{s}_{seed}_{d}_{k}.pt'
        run('train_source',inputs,s,seed,model,'--kind',k,'--d',d,
            '--source-pin',source_pins[s],*gpu,*(['--fixture'] if fixture else []))
        pin = read(model.with_suffix('.json'))['pin']
        for t in range(4):
            if [s,t] not in grid['pairs']:
                continue
            out = root/f'{s}_{t}_{seed}_{d}_{k}'
            out.mkdir()
            run('adapt_target',model,pin,inputs/f'{t}.npz',meta['domains'][t]['pin'],
                out,grid["id"],s,t,'--variants',*k_variants,
                '--use-landlock','--deny',inputs/f'{s}.npz',inputs/f'{s}.txt',
                inputs/f'{t}.txt',source_curve_path(model),cwd=out)

    if a.workers == 1:
        for item in units:
            execute_unit(item)
    else:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(execute_unit, units))
    if (not fixture and authorize(a)!=approval) or read(root/'grid.json')!=grid:
        raise PermissionError('approval or grid changed')
    run('freeze_and_score',root,'--grid-pin',grid_pin)


    return grid_pin,sha(root/'BLIND FREEZE.json')


def freeze_shifts(a,registrations,approval):
    """One serial queue per device, each with its own pool of source workers."""
    queues = [[] for _ in a.gpu_indices]
    for reg in registrations:
        for i,shift in enumerate(reg['shifts']):
            queues[i%len(queues)].append((reg,shift))

    def device_queue(gpu_index,jobs):
        pins = {}
        for reg,shift in jobs:
            name = reg['dataset']+'_'+shift
            pins[name] = execute(a,a.out/name,reg,shift,approval,gpu_index)
        return pins

    if len(queues)==1:
        return device_queue(a.gpu_indices[0],queues[0])
    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        batches = pool.map(device_queue,a.gpu_indices,queues)
        return {name:pin for batch in batches for name,pin in batch.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path,help='parent of registered TU dataset directories')
    p.add_argument('phase',choices=['phase1','phase2','synthetic'])
    p.add_argument('run_id')
    p.add_argument('out',type=Path)
    devices = p.add_mutually_exclusive_group()
    devices.add_argument('--gpu-index',type=int)
    devices.add_argument('--gpu-indices',type=int,nargs='+',
                         help='ordered GPU indices for node and edge shifts')
    p.add_argument('--approval-file',type=Path)
    p.add_argument('--workers',type=int,default=1,help='concurrent source units per GPU')
    p.add_argument('--synthetic-parts',type=Path,nargs=2)
    a = p.parse_args()
    a.gpu_indices = a.gpu_indices or [a.gpu_index]
    if (len(a.gpu_indices)>2 or len(set(a.gpu_indices))!=len(a.gpu_indices)
            or any(g is not None and g<0 for g in a.gpu_indices)):
        p.error('use one or two distinct nonnegative GPU indices')
    a.gpu_index = a.gpu_indices[0]
    a.out = a.out.resolve()
    if a.workers<1 or a.out.is_relative_to(ROOT):
        p.error('require positive workers and external output')
    fixture = a.phase=='synthetic'
    if fixture:
        if not a.synthetic_parts:
            p.error('missing synthetic partitions')
        approval = None
        registrations = [dict(dataset='Synthetic',classes=[0,1],shifts=['node','edge'])]
    else:
        if not a.approval_file or a.synthetic_parts:
            p.error('formal runs require external approval')
        approval = authorize(a)
        registrations = [r for r in PLAN['dataset_registrations'] if r['stage'].startswith(a.phase)]
    a.out.mkdir()
    pins = freeze_shifts(a,registrations,approval)
    save(a.out/'BLIND FREEZE.json',dict(status='BLIND FREEZE',pins=pins,approval=approval))
    joint = sha(a.out/'BLIND FREEZE.json')
    summaries = {}
    for name,(grid,pin) in pins.items():
        if sha(a.out/'BLIND FREEZE.json')!=joint or (not fixture and authorize(a)!=approval):
            raise PermissionError('approval or freeze changed')
        root = a.out/name
        release = (['--joint-confirm-freeze',a.out/'BLIND FREEZE.json',
                    '--joint-confirm-pin',joint] if a.phase=='phase2' else [])
        run('freeze_and_score',root,'--grid-pin',grid,'--frozen-pin',pin,*release)
        summaries[name] = read(root/'summary.json')
    gate = None
    if a.phase!='phase2':
        for role in ('score','rescore'):
            run('freeze_and_score',a.out,'--phase1',role,'--frozen-pin',joint)
        if (a.out/'score_gate.json').read_bytes()!=(a.out/'rescore_gate.json').read_bytes():
            raise ValueError('phase1 rescore mismatch')
        gate = read(a.out/'score_gate.json')
    save(a.out/'summary.json',dict(phase=a.phase,rescored=True,freeze=joint,
                                   phase1_gate_report=gate,results=summaries))


if __name__=='__main__':
    main()
