"""Import only the archived kernels, each with a private relative-import root."""
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType


def _kernel(version, module):
    folder = Path(__file__).resolve().parents[2] / ('SFGDA-v' + version) / 'src'
    namespace = '_sfgda_joint_v' + version.replace('.', '_')
    package = ModuleType(namespace)
    package.__path__ = [str(folder)]
    if sys.modules.setdefault(namespace, package).__path__ != package.__path__:
        raise ImportError('historical namespace collision')
    return import_module('.' + module, namespace)


# Bind dependencies, including historical grid definitions, before confinement.
v31 = _kernel('3.1', 'specrff_adapt')
v31_solver = _kernel('3.1', 'logreg_solver')
v4 = _kernel('4', 'controls')
v5 = _kernel('5', 'edge_adapt')
v6 = _kernel('6', 'edge_adapt')
v6_models = _kernel('6', 'models')
v6_grid = _kernel('6', 'grid')
