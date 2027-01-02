"""Mandatory two-device synthetic audit. The controller supplies two idle GPUs only."""
from collections import defaultdict
from unittest.mock import patch
import unittest

import numpy as np
import torch

from test_model71 import SOURCE, SEED, fixture, run_fixture
import v71geometry as geo
import v71heads as heads


def _activate(index):
    torch.cuda.set_device(index)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return f'cuda:{index}'


def _capture(device, data):
    """Observe actual layer products and selected neighborhoods on synthetic tensors only."""
    layers = defaultdict(list)
    neighbors = []
    product = geo.Engine.product
    paired = geo.paired_neighbors

    def observed(engine, name, x, y):
        out = product(engine, name, x, y)
        layers[name].append(out.cpu().numpy().copy())
        return out

    def selected(*args, **kwargs):
        result = paired(*args, **kwargs)
        neighbors.extend(result)
        return result

    with patch.object(geo.Engine, 'product', observed), patch.object(geo, 'paired_neighbors', selected):
        aux, fit, arrays, diag = run_fixture(device, data)
    model = heads.load_base(data[-1], SOURCE, SEED)
    records, size = heads.decode(aux, model, data[-1])
    layers['record'].extend((records, size))
    return layers, neighbors, fit, arrays, diag, aux


class DualCuda71(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.device_count() != 2:
            raise RuntimeError('expose exactly two idle devices for the two-card acceptance test')

    def test_full_paths_and_deterministic_repeat(self):
        for continuous in (False, True):
            data = fixture(continuous=continuous)
            ref, expected_top, _, expected, ref_diag, _ = _capture('cpu', data)
            for i in (0, 1):
                device = _activate(i)
                layers, neighbors, fit, arrays, diag, aux = _capture(device, data)
                self.assertEqual(set(ref), set(layers))
                for name, matrices in ref.items():
                    for a, b in zip(matrices, layers[name], strict=True):
                        if name == 'cosine':
                            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
                        else:
                            np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-8)
                for (ix, val), (jx, tv) in zip(expected_top, neighbors, strict=True):
                    np.testing.assert_array_equal(ix, jx)
                    np.testing.assert_allclose(val, tv, atol=1e-10, rtol=0)
                for k in ('scores', 'trace'):
                    np.testing.assert_allclose(expected[k], arrays[k], atol=1e-8, rtol=1e-8)
                for k in ('ids', 'keys', 'hard'):
                    np.testing.assert_array_equal(expected[k], arrays[k])
                np.testing.assert_array_equal(np.sign(expected['scores']), np.sign(arrays['scores']))
                for a, b in zip(expected['scores'], arrays['scores'], strict=True):
                    x = np.lexsort((expected['ids'], -a))
                    y = np.lexsort((arrays['ids'], -b))
                    np.testing.assert_array_equal(x, y)
                    np.testing.assert_array_equal(np.diff(a[x]) == 0., np.diff(b[y]) == 0.)
                for key in ('counts', 'boundary_ties', 'saturated', 'moved'):
                    self.assertEqual(ref_diag[key], diag[key])
                for report in (fit, diag):
                    receipt = report['compute']
                    self.assertTrue(receipt['cuda'])
                    self.assertEqual(receipt['device'], device)
                    self.assertGreater(receipt['matmul_count'], 0)
                    self.assertGreater(receipt['cuda_ms'], 0.)
                    self.assertGreater(receipt['peak_allocated_bytes'], 0)
                    self.assertGreaterEqual(receipt['peak_reserved_bytes'], receipt['peak_allocated_bytes'])
                self.assertLessEqual(max(fit['ridge_residuals']), 1e-7)
                self.assertLessEqual(fit['size_grad_inf'], 1e-7)
                second, _, repeated, second_diag = run_fixture(device, data)
                self.assertEqual(aux, second)
                for key, arr in arrays.items():
                    self.assertEqual(arr.tobytes(), repeated[key].tobytes())
                self.assertEqual({k: v for k, v in diag.items() if k != 'compute'},
                                 {k: v for k, v in second_diag.items() if k != 'compute'})

    def test_critical_neighbors_against_each_devices_actual_dots(self):
        # The first row has near-zero, half-step and equal tenth/eleventh neighbors.
        x = np.array([1., .5e-10, 1.5e-10, 2.5e-10] + [.8]*9 + [.5+.5e-10]*3)
        z = np.stack([x, np.sqrt(1.-x*x)], axis=1)
        ids = np.arange(len(x))[::-1]
        baseline = None
        for index in (None, 0, 1):
            device = 'cpu' if index is None else _activate(index)
            e = geo.Engine(SOURCE, device)
            original = e.product
            seen = []

            def record(name, a, b):
                block = original(name, a, b)
                seen.append(block.cpu().numpy().copy())
                return block

            with patch.object(e, 'product', record):
                outputs = geo.paired_neighbors(e, z, ids, row_cap=4)
            dots = np.vstack(seen)
            for stable, (indices, values) in enumerate(outputs):
                for i, row in enumerate(dots):
                    v = np.maximum(row, 0.)
                    if stable:
                        v = np.rint(v/1e-10)*1e-10
                    order = sorted((j for j in range(len(v)) if i != j and v[j] > 0.),
                                   key=lambda j: (-v[j], ids[j]))[:10]
                    np.testing.assert_array_equal(indices[i, :len(order)], order)
                    np.testing.assert_array_equal(values[i, :len(order)], v[order])
                    self.assertEqual(np.count_nonzero(values[i]), len(order))
            if baseline is None:
                baseline = dots, outputs
            else:
                np.testing.assert_allclose(dots, baseline[0], rtol=0, atol=1e-10)
                for stable, ((actual, _), (expected, _)) in enumerate(zip(outputs, baseline[1])):
                    for i in np.flatnonzero(np.any(actual != expected, axis=1)):
                        changed = np.union1d(actual[i], expected[i])
                        print('synthetic critical case', device, 'row', int(i), 'stable', stable,
                              'CPU', baseline[0][i, changed].tolist(), 'actual', dots[i, changed].tolist(),
                              'gap', (dots[i, changed] - baseline[0][i, changed]).tolist())
