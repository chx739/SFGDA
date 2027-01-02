"""Controller policy, RC4 inheritance and the strictly per-task GPU call boundary."""
from dataclasses import dataclass
from itertools import permutations, product
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import common as v7
from common import (FREEZE, blind, canonical, check, digest, external_record, is_pin, label_file,
                    load_labels, read, save, sha, shard_file, source)
from gpu71 import activate, resources, restrict_gpu, torch
from joint.inherit_v7 import inherited, parent_pins
import numpy as np
from sfgda._arrays import checked_bytes, read_npz, write_npz
from sfgda.domain import load_domain
from src.package import unpack
from src.roster import MAIN

EXP = Path(__file__).resolve().parents[1]
PLAN = read(EXP/'configs/plan.json', '88228c3cd2a0cc1666629f4b9068064c6ee4d94ad2115bfd46c9835120045f22')
PARENT = PLAN['parent']
KEYS = tuple(PLAN['keys'])
BENCHMARKS = tuple(r['dataset']+'_'+shift for r in PLAN['dataset_registrations'] for shift in r['shifts'])
SOURCES = tuple(product(range(4), PLAN['seeds']))
CELLS = tuple((s, t, seed) for s, t in permutations(range(4), 2) for seed in PLAN['seeds'])
FIELDS = ('ids', 'scores', 'hard', 'keys', 'trace')
ROLES = ('score', 'rescore')
check(PARENT['index_sha256'] == v7.INDEX_SHA and PARENT['prior_main'] == v7.DEFAULT
      and tuple(v7.registrations(False)) == BENCHMARKS and len(KEYS) == len(set(KEYS)) == 39,
      'registration mismatch')


def snapshot():
    files = v7.snapshot()
    extra = [v7.EXP/'joint/inherit_v7.py', EXP/'configs/plan.json', EXP/'datasets/README.md']
    for folder in ('src', 'scripts', 'tests'):
        extra.extend((EXP/folder).rglob('*.py'))
    extra.extend(EXP/'docs'/p for p in ('EXPERIMENT_DESIGN.md', 'DESIGN_DRAFT_CN.md',
                                        'DESIGN_SUPPLEMENT.md', 'DESIGN_REVIEW.md', 'INTERFACES.md'))
    files.update({str(p.relative_to(v7.ROOT)): sha(p) for p in extra})
    return files


def manifest(a):
    """The launcher authenticates the old release. No old scores enter any worker."""
    check(a.parent and a.out and a.parent.resolve(strict=True) == a.parent
          and a.out.resolve() == a.out and not a.out.is_relative_to(v7.ROOT)
          and not a.out.is_relative_to(v7.RAW) and not a.out.is_relative_to(a.parent)
          and not a.parent.is_relative_to(a.out) and re.fullmatch('[A-Za-z0-9_.-]+', a.run_id)
          and 1 <= a.workers_per_gpu <= 12 and 1 <= a.heavy_per_gpu <= 2
          and 1 <= a.heavy_cost <= 12, 'unsafe path, run ID or resources')
    check(sha(a.parent/'summary.json') == PARENT['summary_sha256']
          and sha(a.parent/FREEZE) == PARENT['freeze_sha256'], 'unregistered parent')
    parent = parent_pins(a.parent, False)
    check(parent['run_id'] == PARENT['run_id'] and parent['files'][FREEZE] == PARENT['freeze_sha256']
          and parent['files']['summary.json'] == PARENT['summary_sha256'], 'parent release mismatch')
    return dict(version=PLAN['version'], revision=PLAN['revision'], run_id=a.run_id,
                output=str(a.out), parent=parent, snapshot=snapshot(), main_key=PLAN['primary'],
                versions=dict(**v7.VERSIONS, python=sys.version.split()[0],
                              torch=str(torch.__version__), cuda=torch.version.cuda),
                gpu_indices=a.gpu_indices, physical=a.physical, workers_per_gpu=a.workers_per_gpu,
                heavy_per_gpu=a.heavy_per_gpu, heavy_cost=a.heavy_cost, budget=PLAN['budget'],
                actions=['train_source', 'adapt_target', 'resume_interrupted', 'freeze'])


def check_record(record, policy):
    roles = [record.get(k) for k in ('author', 'reviewer', 'controller', 'runner')]
    if (not all(type(x) is str and x.strip() for x in roles)
            or len({x.strip() for x in roles}) != 4 or not record.get('test_evidence')
            or record.get('review') != 'PASS' or record.get('user_authorized') is not True
            or record.get('controller_approved') is not True
            or any(canonical(record.get(k)) != canonical(v) for k, v in policy.items())
            or ('score' not in policy['actions'] and record.get('scoring_authorized'))):
        raise PermissionError('incomplete or stale approval')


def authorize(a):
    record = external_record(a.approval, a.approval_sha256)
    policy = manifest(a)
    check_record(record, policy)
    a.identity = dict(**policy, approval=a.approval_sha256)
    a.launch = digest(canonical(a.identity))
    if a.stage == 'score':
        auth = external_record(a.score_approval, a.score_approval_sha256)
        a.freeze_pin, a.run_pin = sha(a.out/FREEZE), sha(a.out/'run.json')
        policy.update(actions=['score', 'rescore', 'verify'], approval_sha256=a.approval_sha256,
                      scoring_authorized=True, freeze_sha256=a.freeze_pin, run_sha256=a.run_pin)
        check(a.approval_sha256 != a.score_approval_sha256, 'separate scoring approval required')
        check_record(auth, policy)


def parent_roster(a):
    freeze = inherited(a.identity['parent'], False)
    for b in BENCHMARKS:
        folder = a.parent/b
        member = freeze['shifts'][b]
        roster = member['roster']
        reg = roster['reg']
        registered = next(r for r in PLAN['dataset_registrations'] if r['dataset'] == reg['name'])
        check(registered['classes'] == reg['classes'] and registered['fields'] == [reg['field']]
              and registered['attribute_kind'] == reg['kind'] and registered['loader'] == reg['loader']
              and read(folder/'inputs/roster.json', digest(canonical(roster))) == roster,
              'changed input registration or roster')
        for i, domain in enumerate(roster['domains']):
            check(sha(shard_file(folder, i)) == domain['shard'], 'changed input shard')
        for s, seed in SOURCES:
            key = source(s, seed)
            provider = member['providers'][key]
            record = read(folder/key/'receipt.json', provider['receipt'])
            dom = roster['domains'][s]
            check(record['task'] == key and record['models'] == provider['models']
                  and record['shard'] == dom['shard'] and record['labels'] == dom['labels']
                  and record['n'] == len(dom['ids']) and record['retries'] == 0
                  and sha(folder/key/'main.bin') == provider['models'][0], 'changed parent provider')
    return freeze['shifts']


@dataclass(frozen=True)
class Job:
    """Only immutable run, deployment and current-domain metadata cross this boundary."""
    parent: Path
    root: Path
    b: str
    s: int
    seed: int
    t: int | None
    launch: str
    main_pin: str
    shard_pin: str
    n: int
    label_pin: str | None
    auxiliary: Path | None
    aux_pin: str | None

    @property
    def role(self):
        return 'source' if self.t is None else 'blind'

    @property
    def task(self):
        return source(self.s, self.seed) if self.t is None else blind(self.s, self.t, self.seed)

    @property
    def key(self):
        return f'{self.b}/{self.task}'

    @property
    def main(self):
        return self.parent/self.b/source(self.s, self.seed)/'main.bin'

    @property
    def heavy(self):
        return self.n > PLAN['runtime']['heavy_above']

    def binding(self):
        return dict(launch=self.launch, key=self.key, main=self.main_pin, shard=self.shard_pin,
                    labels=self.label_pin, auxiliary=self.aux_pin, n=self.n)

    def paths(self):
        folder = self.parent/self.b
        d = self.s if self.t is None else self.t
        shard = shard_file(folder, d)
        reads = [shard, self.main]
        denied = [label_file(folder, i) for i in range(4) if self.t is not None or i != self.s]
        denied.extend(shard_file(folder, i) for i in range(4) if i != d)
        old_task = folder/blind(self.s, self.t if self.t is not None else (self.s+1) % 4, self.seed)
        denied.extend([self.parent/'summary.json', self.parent/'score/report.json',
                       self.parent/'rescore/report.json', old_task/'pred.npz', old_task/'diagnostics.json',
                       self.main.with_name('controls.bin'), self.main.with_name('receipt.json'),
                       folder/source((self.s+1) % 4, self.seed)/'main.bin', folder/'inputs/roster.json'])
        if self.t is None:
            reads.append(label_file(folder, self.s))
        else:
            reads.append(self.auxiliary)
            denied.append(self.auxiliary.with_name('receipt.json'))
        return reads, denied


def jobs(a, shifts, records, source_stage):
    for b in BENCHMARKS:
        domains = shifts[b]['roster']['domains']
        for s, t, seed in ([(s, None, seed) for s, seed in SOURCES] if source_stage else CELLS):
            provider = source(s, seed)
            current = domains[s if source_stage else t]
            aux = aux_pin = None
            if not source_stage:
                key = b+'/'+provider
                success = records[key]
                aux = unit(a.out, key, success)/'aux.bin'
                aux_pin = success['output']
            yield Job(a.parent, a.out, b, s, seed, t, a.launch,
                      shifts[b]['providers'][provider]['models'][0], current['shard'],
                      len(current['ids']), current['labels'] if source_stage else None, aux, aux_pin)


def unit(root, key, record):
    attempt = record['attempt']
    check(type(attempt) is int and attempt >= 0 and record['exit'] == 0
          and is_pin(record['receipt']) and is_pin(record['output']), 'invalid success marker')
    return root/key/f'attempt_{attempt:04d}'


def computation(diag):
    x = diag['compute']
    check(x['cuda'] is True and x['device'] == 'cuda:0' and x['cuda_ms'] > 0
          and all(type(x[k]) is int and x[k] > 0 for k in
                  ('matmul_count', 'peak_allocated_bytes', 'peak_reserved_bytes')),
          'missing CUDA computation')
    return x


def main_model(job):
    raw = checked_bytes(job.main, job.main_pin)
    unpack(raw, source=f'{job.b}/{job.s}', seed=job.seed, config=MAIN)
    return raw


def predictions(folder, pin, diag, ids):
    import v71model
    z = read_npz(folder/'pred.npz', pin, FIELDS)
    n = len(ids)
    check(z['ids'].dtype == np.int64 and np.array_equal(z['ids'], ids)
          and np.array_equal(z['keys'], KEYS) and z['scores'].dtype == np.float64
          and z['scores'].shape == (len(KEYS), n) and np.isfinite(z['scores']).all()
          and z['hard'].dtype == np.uint8 and z['hard'].shape == z['scores'].shape
          and (z['hard'] <= 1).all() and z['trace'].dtype == np.float64
          and z['trace'].shape == (10, n) and np.isfinite(z['trace']).all(), 'invalid blind arrays')
    v71model.replay(z, diag)
    return z


def worker(job, out, gpu):
    import fcntl
    import v71model
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        started = perf_counter()
        reads, denied = job.paths()
        audit = restrict_gpu(job.role, reads, out, denied, gpu)
        device = activate(gpu)
        base = main_model(job)
        graphs = load_domain(reads[0], sha256=job.shard_pin)
        ids = [g.gid for g in graphs]
        check(len(ids) == job.n and ids == sorted(set(ids)), 'domain order')
        args = (f'{job.b}/{job.s}', job.seed)
        if job.t is None:
            y = load_labels(reads[-1], job.label_pin, ids)
            check(0 < y.sum() < len(y), 'single-class source')
            aux, diag = v71model.fit_aux(graphs, y, base, *args, device)
            v71model.validate_aux(aux, base, *args)
            with (out/'aux.bin').open('xb') as stream:
                stream.write(aux)
            pin = digest(aux)
        else:
            aux = checked_bytes(job.auxiliary, job.aux_pin)
            v71model.validate_aux(aux, base, *args)
            arrays, diag = v71model.predict(graphs, base, aux, *args, device)
            pin = write_npz(out/'pred.npz', **arrays)
        computation(diag)
        save(out/'receipt.json', dict(binding=job.binding(), output=pin, diag=diag,
                                      audit=audit, resources=resources(gpu, started)))
    except Exception as exc:
        save(out/'failure.json', dict(error=type(exc).__name__, message=str(exc)))
        raise
    finally:
        os.close(fd)
