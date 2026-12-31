"""Verify the parent run's release and its complete, immutable input and blind manifests."""
import itertools
from pathlib import Path
import re
import stat

import common as v7
from common import blind, check, indices, is_pin, read, sha, source
from prepare_shards import fixture_pins, overlap
from sfgda._arrays import graph_ids
from src.decisions import BUDGET, REQUIRED
from src.roster import KEYS


def scope(synthetic):
    seeds = (0,) if synthetic else v7.PLAN['seeds']
    sources = tuple(itertools.product(range(4), seeds))
    transfers = tuple((s, t, i) for s, t in itertools.permutations(range(4), 2) for i in seeds)
    return v7.registrations(synthetic), sources, transfers


def parent_pins(root, synthetic):
    """The controller authenticates this complete record in both external approvals.

    Only the launcher checks the summary. Never pass scores, summary contents or
    previous-model paths as input to a source or adaptation worker.
    """
    root = Path(root)
    check(root.resolve(strict=True) == root and not (root/'HOLD.json').exists()
          and stat.S_IMODE((root/v7.FREEZE).stat().st_mode) == 0o444, 'unsafe parent')
    pins = {name: sha(root/name) for name in ('summary.json', v7.FREEZE, 'run.json', 'prepared.json')}
    summary = read(root/'summary.json', pins['summary.json'])
    run = read(root/'run.json', pins['run.json'])
    freeze = read(root/v7.FREEZE, pins[v7.FREEZE])
    budget = v7.SYNTHETIC_BUDGET if synthetic else BUDGET
    check(summary['rescored'] is True and summary['freeze'] == pins[v7.FREEZE]
          and summary['report'] == sha(root/'score/report.json') == sha(root/'rescore/report.json')
          and is_pin(summary['report']) and summary['counts'] == freeze['counts'] == budget
          and summary['fits'] == freeze['fits'] and summary['skipped'] == freeze['skipped']
          and freeze['fits'] + freeze['skipped'] == 161*budget['sources']
          and pins['run.json'] == freeze['run_pin']
          and pins['prepared.json'] == run['prepared_sha256'] == freeze['prepared_sha256']
          and run['versions'] == v7.VERSIONS and run['snapshot'] == v7.snapshot(synthetic),
          'parent digest, version or coverage mismatch')
    for row in (summary, freeze, run):
        check(row['synthetic'] is synthetic and row['run_id'] == run['run_id']
              and row['phase'] == 1 and all(row[k] == v for k, v in v7.ID.items()),
              'parent cohort identity')
    if not synthetic:
        check(re.fullmatch(r'sfgda-v7-all-[A-Za-z0-9_-]+', run['run_id']) and is_pin(run['approval'])
              and is_pin(summary['scoring_approval']) and run['approval'] != summary['scoring_approval']
              and all(summary['evidence'][k] is True for k in REQUIRED)
              and summary['decision']['valid'] is True and summary['decision']['primary'] == v7.DEFAULT,
              'unsigned or incomplete parent release')
    return dict(path=str(root), run_id=run['run_id'], files=pins, counts=budget, rescored=True,
                report=summary['report'], approval=run['approval'],
                scoring_approval=summary.get('scoring_approval'))


def inherited(pin, synthetic):
    """Check identities, physical inputs and task keys before deriving the worker queue."""
    root = Path(pin['path'])
    files = pin['files']
    run = read(root/'run.json', files['run.json'])
    freeze = read(root/v7.FREEZE, files[v7.FREEZE])
    prepared = read(root/'prepared.json', files['prepared.json'])
    regs, sources, transfers = scope(synthetic)
    check(run['approval'] == pin['approval'] and pin['rescored'] is True
          and freeze['run_id'] == run['run_id'] == pin['run_id']
          and freeze['synthetic'] is run['synthetic'] is synthetic
          and freeze['run_pin'] == files['run.json']
          and freeze['prepared_sha256'] == run['prepared_sha256'] == files['prepared.json']
          and freeze['counts'] == pin['counts'] == (v7.SYNTHETIC_BUDGET if synthetic else BUDGET)
          and freeze['status'] == 'BLIND FREEZE' and tuple(freeze['keys']) == KEYS
          and set(regs) == set(freeze['shifts']) == set(prepared['receipts'])
          == set(run['receipts']) == set(freeze['split_sha256'])
          and all(run[k] == v for k, v in prepared['identity'].items()), 'wrong parent roster')
    if synthetic:
        pins, splits = fixture_pins(root/'fixture', regs)
        check(prepared['raw'] == pins, 'non-fixture parent inputs')
    else:
        splits = read(v7.INDEX, v7.INDEX_SHA)
    src = {source(*x) for x in sources}
    dest = {blind(*x) for x in transfers}
    for b, reg in regs.items():
        member = freeze['shifts'][b]
        roster = member['roster']
        domains = roster['domains']
        check(set(run['receipts'][b]) == src | dest and set(member['evaluations']) == dest
              and set(member['providers']) == src and roster['reg'] == reg
              and roster['raw'] == prepared['raw'][reg['name']] and len(domains) == 4
              and all(is_pin(v) for v in roster['raw'].values()), 'invalid inherited split')
        n = roster['n']
        check(len(graph_ids([g for d in domains for g in d['ids']], n)) == n, 'incomplete partition')
        for i, path in enumerate(indices(root/'fixture', reg, synthetic)):
            dom = domains[i]
            check(dom['index'] == freeze['split_sha256'][b][i] == splits[path.name]
                  and dom['ids'] == sorted(dom['ids']) and dom['ids']
                  and is_pin(dom['shard']) and is_pin(dom['labels']), 'invalid parent input binding')
        for task, provider in member['providers'].items():
            check(provider['receipt'] == run['receipts'][b][task]
                  and provider['fits'] + provider['skipped'] == 161, 'parent source binding')
        for task, row in member['evaluations'].items():
            check(is_pin(row['prediction']) and is_pin(row['diagnostics'])
                  and is_pin(run['receipts'][b][task]), 'missing parent predictions')
        edge = reg['name']+'_edge'
        if reg['shift'] == 'node' and edge in regs:
            right = freeze['shifts'][edge]['roster']
            matrix = overlap([x['ids'] for x in domains], [x['ids'] for x in right['domains']])
            check(matrix == roster['overlap'] == right['overlap'], 'parent overlap mismatch')
    return freeze
