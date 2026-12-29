import json
from fractions import Fraction
from pathlib import Path

data = json.loads(Path('/root/autodl-tmp/sfgda-v31-runs/phase1-02/analysis.json').read_text())
benches = ['Mutagenicity_node', 'Mutagenicity_edge', 'NCI1_node', 'NCI1_edge', 'PROTEINS_node', 'PROTEINS_edge']
b4, b2 = benches[:4], benches[4:]
methods = {
    'frozen': 'grid/none/0/none/none/0.0',
    'v31_def': 'grid/rff_plus_lin/15/cos1/rw/ray_2.0',
    'rff_k15': 'grid/rff_only/15/cos1/rw/ray_2.0',
    'rff_k10_c2': 'grid/rff_only/10/cos2/rw/ray_2.0',
}

sample_dirs = data['benchmarks'][benches[0]][methods['v31_def']]['directions']
kmap = {tuple(int(c) for c in k if c.isdigit()): k for k in sample_dirs}
pairs = [(s, t) for s in range(4) for t in range(4) if s != t]

def get_val(b, mkey, pair, metric='accuracy'):
    return float(Fraction(data['benchmarks'][b][mkey]['directions'][kmap[pair]][metric])) * 100.0

diffs_sec23 = {
    (0,1): [6.08, 5.05, 8.71, 4.97],
    (0,2): [0.18, -0.68, 9.09, 7.27],
    (0,3): [1.16, 3.23, -7.78, -16.47],
    (1,0): [3.43, 1.45, 2.16, 1.15],
    (1,2): [3.82, 4.83, 1.51, -2.90],
    (1,3): [-6.81, -3.10, -0.98, -1.39],
    (2,0): [-1.53, -1.76, -2.12, -3.09],
    (2,1): [5.70, 3.23, -0.73, -3.80],
    (2,3): [5.73, 3.91, 3.47, 2.11],
    (3,0): [2.47, -1.14, -1.65, -10.32],
    (3,1): [0.32, -1.97, 4.51, -3.58],
    (3,2): [3.20, 3.71, 6.93, 3.08],
}

ext_max = {b: {} for b in b4}
for p in pairs:
    for idx, b in enumerate(b4):
        vdef = round(get_val(b, methods['v31_def'], p, 'accuracy'), 2)
        ext_max[b][p] = round(vdef - diffs_sec23[p][idx], 2)

em_means = [sum(ext_max[b].values())/12.0 for b in b4]
print('ext_max col means:', [round(x, 2) for x in em_means], '4-mean=', round(sum(em_means)/4.0, 2))

print('\n=== EXACT MEANS & 48-TASK WINS VS 15-METHOD ENVELOPE ===')
for name, mkey in methods.items():
    acc72 = [get_val(b, mkey, p, 'accuracy') for b in benches for p in pairs]
    auc72 = [get_val(b, mkey, p, 'roc_auc') for b in benches for p in pairs]
    acc48 = [get_val(b, mkey, p, 'accuracy') for b in b4 for p in pairs]
    auc48 = [get_val(b, mkey, p, 'roc_auc') for b in b4 for p in pairs]
    acc24 = [get_val(b, mkey, p, 'accuracy') for b in b2 for p in pairs]
    auc24 = [get_val(b, mkey, p, 'roc_auc') for b in b2 for p in pairs]
    wins48 = ties48 = 0
    per_b = []
    for b in b4:
        bw = 0
        for p in pairs:
            val = get_val(b, mkey, p, 'accuracy')
            em = ext_max[b][p]
            if val > em + 1e-9: bw += 1; wins48 += 1
            elif abs(val - em) <= 1e-9: ties48 += 1
        per_b.append(bw)
    print(f'{name:10s} | 72: {sum(acc72)/72:6.2f}/{sum(auc72)/72:6.2f} | 48(MN): {sum(acc48)/48:6.2f}/{sum(auc48)/48:6.2f} | 24(P): {sum(acc24)/24:6.2f}/{sum(auc24)/24:6.2f} | vs_ext15: {wins48}/48 (T={ties48}, W12={wins48/4:.2f}, per_b={per_b})')

print('\n=== PAIRED VS FROZEN ===')
for name in ['v31_def', 'rff_k15', 'rff_k10_c2']:
    mkey, fkey = methods[name], methods['frozen']
    for tag, bs in [('72_all', benches), ('48_MN', b4), ('24_PROT', b2)]:
        da = [get_val(b, mkey, p, 'accuracy') - get_val(b, fkey, p, 'accuracy') for b in bs for p in pairs]
        du = [get_val(b, mkey, p, 'roc_auc') - get_val(b, fkey, p, 'roc_auc') for b in bs for p in pairs]
        wa = sum(x > 1e-12 for x in da); ta = sum(abs(x) <= 1e-12 for x in da); la = sum(x < -1e-12 for x in da)
        wu = sum(x > 1e-12 for x in du); tu = sum(abs(x) <= 1e-12 for x in du); lu = sum(x < -1e-12 for x in du)
        print(f'{name:10s} vs frozen [{tag:7s}]: dAcc={sum(da)/len(da):+6.2f} (W/T/L={wa}/{ta}/{la}) | dAUC={sum(du)/len(du):+6.2f} (W/T/L={wu}/{tu}/{lu})')

print('\n=== PAIRED BETWEEN CANDIDATES [72] ===')
for a, bname in [('rff_k15', 'v31_def'), ('rff_k10_c2', 'v31_def'), ('rff_k10_c2', 'rff_k15')]:
    da = [get_val(b, methods[a], p, 'accuracy') - get_val(b, methods[bname], p, 'accuracy') for b in benches for p in pairs]
    du = [get_val(b, methods[a], p, 'roc_auc') - get_val(b, methods[bname], p, 'roc_auc') for b in benches for p in pairs]
    wa = sum(x > 1e-12 for x in da); ta = sum(abs(x) <= 1e-12 for x in da); la = sum(x < -1e-12 for x in da)
    print(f'{a:10s} vs {bname:8s}: dAcc={sum(da)/72:+6.2f} (W/T/L={wa}/{ta}/{la}) | dAUC={sum(du)/72:+6.2f}')

print('\n=== rff_k10_c2 & rff_k15 PER-DIRECTION DIFF VS EXT15MAX ===')
for p in pairs:
    r10, r15, w10, w15 = [], [], 0, 0
    for b in b4:
        d10 = get_val(b, methods['rff_k10_c2'], p, 'accuracy') - ext_max[b][p]
        d15 = get_val(b, methods['rff_k15'], p, 'accuracy') - ext_max[b][p]
        if d10 > 1e-9: w10 += 1
        if d15 > 1e-9: w15 += 1
        r10.append(f'{d10:+6.2f}')
        r15.append(f'{d15:+6.2f}')
    print(f'{p[0]}->{p[1]} | k10c2: ' + ' '.join(r10) + f' ({w10}/4) | k15: ' + ' '.join(r15) + f' ({w15}/4)')
print('DONE_TABULATE')