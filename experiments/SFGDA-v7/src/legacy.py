"""Load the archived V6 kernels with their original relative imports."""
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType


_namespace = '_sfgda_v7_base_v6'
_folder = Path(__file__).resolve().parents[2] / 'SFGDA-v6' / 'src'
_package = ModuleType(_namespace)
_package.__path__ = [str(_folder)]
if sys.modules.setdefault(_namespace, _package).__path__ != _package.__path__:
    raise ImportError('V6 namespace collision')

grid = import_module('.grid', _namespace)
prep = import_module('.preprocessing', _namespace)
ft = import_module('.edge_features', _namespace)
logreg_solver = import_module('.logreg_solver', _namespace)
models = import_module('.models', _namespace)
adapt = import_module('.edge_adapt', _namespace)
