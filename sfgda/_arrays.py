"""Small, pickle-free file primitives. Pins are supplied by the controller."""

# Preload the ZIP reader and its filename codec before the CPU worker
# gives up access to the Python installation.
import encodings.cp437
import zipfile

import hashlib
import io
from pathlib import Path

import numpy as np
from numpy.ma import is_masked


def checked_bytes(path, sha256):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch for {Path(path).name}")
    return payload


def write_npz(path, **arrays):
    """Refuse overwrites. Do not trust a digest saved beside a mutable file."""
    if any(np.asarray(a).dtype.hasobject for a in arrays.values()):
        raise ValueError("object array")
    with Path(path).open("xb") as stream:
        np.savez(stream, **arrays)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_npz(path, sha256, required, optional=()):
    raw = checked_bytes(path, sha256)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        names = set(z.files)
        if (len(names) != len(z.files) or not set(required) <= names
                or not names <= set(required) | set(optional)):
            raise ValueError("unexpected archive fields")
        return {key: z[key] for key in z.files}


def graph_ids(values, size=None):
    if is_masked(values):
        raise ValueError("masked graph IDs")
    a = np.asarray(values)
    if (a.ndim != 1 or not a.size or a.dtype.kind not in "iu"
            or int(a.min()) < 0 or int(a.max()) > np.iinfo(np.int64).max
            or np.unique(a).size != a.size):
        raise ValueError("expected distinct non-negative integer graph IDs")
    if size is not None and (type(size) is not int or int(a.max()) >= size):
        raise ValueError("graph ID out of range")
    return a.astype(np.int64, copy=False)
