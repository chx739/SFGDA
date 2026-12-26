"""Landlock boundary for file I/O in a fresh, single-threaded CPU worker.

Import dependencies first. Do not inherit data descriptors, map data or load
business inputs before calling restrict(). Terminate the worker on any error.
The caller supplies trusted, stable paths and exclusive output directories.
This policy governs new file opens. Metadata, existing descriptors and IPC
remain outside its scope.
"""

import ctypes as c
import errno
import os
from pathlib import Path
import sys


# Linux x86-64 syscall numbers and Landlock filesystem rights through ABI 3.
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446
_CREATE_RULESET_VERSION = _RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38
_WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 1, 1 << 2, 1 << 3
_MAKE_DIR, _MAKE_REG, _TRUNCATE = 1 << 7, 1 << 8, 1 << 14
_OUTPUT = _WRITE_FILE | _READ_FILE | _READ_DIR | _MAKE_DIR | _MAKE_REG | _TRUNCATE


class _PathRule(c.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", c.c_uint64), ("parent_fd", c.c_int32)]


def _checked(result: int) -> int:
    if result < 0:
        code = c.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def _paths(paths, *, output=False) -> list[Path]:
    if isinstance(paths, (str, bytes)):
        raise TypeError("provide a collection of paths")
    checked = []
    for item in paths:
        path = Path(item).absolute()
        if path.resolve(strict=True) != path:
            raise ValueError(f"expected a canonical path without symlinks: {path}")
        if output:
            if not path.is_dir() or any(path.iterdir()):
                raise ValueError(f"expected an existing empty output directory: {path}")
        elif not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"expected a regular file without hard links: {path}")
        checked.append(path)
    return checked


def restrict(*, read_files, write_dirs, denied_files, require_truncate=False) -> dict:
    """Apply an irreversible allowlist before data I/O and return denial evidence.

    Supply iterables of paths. Only named files and the contents of dedicated,
    initially empty output directories can be read. Outputs can be created and
    written. At least one existing forbidden file must be probed after setup.
    On ABI 1/2 use read-only mounts for immutable files. Set require_truncate
    to fail closed when the kernel must also prevent truncate(2).
    """
    if sys.platform != "linux" or os.uname().machine != "x86_64" or c.sizeof(c.c_void_p) != 8:
        raise RuntimeError("Landlock worker requires Linux x86-64")
    if len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("Landlock worker must be single-threaded")

    inputs = _paths(read_files)
    outputs = _paths(write_dirs, output=True)
    forbidden = _paths(denied_files)
    if not forbidden or set(inputs).intersection(forbidden):
        raise ValueError("denied_files must be nonempty and disjoint from read_files")

    libc = c.CDLL(None, use_errno=True)
    libc.syscall.restype = c.c_long
    abi = _checked(libc.syscall(_CREATE_RULESET, 0, 0, _CREATE_RULESET_VERSION))
    if abi < 1 or (require_truncate and abi < 3):
        raise RuntimeError(f"unsupported Landlock ABI {abi} for selected policy")
    handled = c.c_uint64((1 << min(12 + abi, 15)) - 1)
    ruleset = _checked(libc.syscall(_CREATE_RULESET, c.byref(handled), c.sizeof(handled), 0))
    try:
        for paths, access in ((inputs, _READ_FILE), (outputs, _OUTPUT & handled.value)):
            for path in paths:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    rule = _PathRule(access, fd)
                    _checked(libc.syscall(_ADD_RULE, ruleset, _RULE_PATH_BENEATH, c.byref(rule), 0))
                finally:
                    os.close(fd)
        _checked(libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
        _checked(libc.syscall(_RESTRICT_SELF, ruleset, 0))
    finally:
        os.close(ruleset)

    for path in forbidden:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except PermissionError as exc:
            if exc.errno != errno.EACCES:
                raise
        else:
            os.close(fd)
            raise RuntimeError(f"forbidden file opened after restriction: {path}")
    return {"abi": abi, "truncate_protected": abi >= 3, "pid": os.getpid(),
            "denied": [str(p) for p in forbidden]}
