"""Minimal pytest-compatible test runner using only stdlib.

Purpose: a fallback runner for environments without pytest. The tests are
written in pytest style (plain functions, classes with setup_method,
pytest.raises). This file collects those tests and runs them with stdlib
unittest under the hood, producing pytest-like output. On any machine with
pytest installed, ignore this file and use `pytest` directly.

Usage: python run_tests.py [path]
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path


# ---- pytest shim ----


class _Raises:
    def __init__(self, exc_type, match=None):
        self.exc_type = exc_type
        self.match = match
        self.value = None

    def __enter__(self):
        return self

    def __exit__(self, t, v, tb):
        if t is None:
            raise AssertionError(f"expected {self.exc_type.__name__} but no exception raised")
        if not issubclass(t, self.exc_type):
            return False
        if self.match is not None and not re.search(self.match, str(v)):
            raise AssertionError(f"exception message {v!r} did not match {self.match!r}")
        self.value = v
        return True


class _Approx:
    def __init__(self, expected, rel=None, abs=None):
        self.expected = expected
        self.rel = rel if rel is not None else 1e-6
        self.abs = abs if abs is not None else 1e-12

    def __eq__(self, other):
        try:
            import numpy as _np
            e = _np.asarray(self.expected, dtype=float)
            o = _np.asarray(other, dtype=float)
            if e.shape != o.shape:
                return False
            tol = self.abs + self.rel * _np.abs(e)
            return bool(_np.all(_np.abs(o - e) <= tol))
        except Exception:
            return False

    def __repr__(self):
        return f"approx({self.expected})"


class _Mark:
    @staticmethod
    def parametrize(argnames, argvalues):
        # Decorator that turns one test func into many. We attach the
        # parametrization spec to the function and let _collect expand it.
        def deco(fn):
            fn._parametrize = (argnames, list(argvalues))
            return fn
        return deco


class _PytestShim:
    mark = _Mark()

    @staticmethod
    @contextmanager
    def raises(exc_type, match=None):
        ctx = _Raises(exc_type, match)
        with ctx:
            yield ctx

    @staticmethod
    def approx(expected, rel=None, abs=None):
        return _Approx(expected, rel=rel, abs=abs)


sys.modules.setdefault("pytest", _PytestShim())  # type: ignore[arg-type]


# ---- collection ----


def _is_test_func(name, obj):
    return name.startswith("test_") and callable(obj) and not inspect.isclass(obj)


def _is_test_class(name, obj):
    return name.startswith("Test") and inspect.isclass(obj)


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def _expand_parametrize(name, fn):
    """If fn has _parametrize, yield (label, runner) for each combination."""
    spec = getattr(fn, "_parametrize", None)
    if spec is None:
        yield name, fn
        return
    argnames, argvalues = spec
    if isinstance(argnames, str):
        argnames = [a.strip() for a in argnames.split(",")]
    for vals in argvalues:
        if not isinstance(vals, (tuple, list)):
            vals = (vals,)
        kwargs = dict(zip(argnames, vals))
        label_suffix = "[" + "-".join(str(v) for v in vals) + "]"
        def make(fn=fn, kwargs=kwargs):
            def runner():
                fn(**kwargs)
            return runner
        yield name + label_suffix, make()


def _collect(path: Path):
    """Yield (label, callable) pairs."""
    files = sorted(path.glob("test_*.py")) if path.is_dir() else [path]
    for f in files:
        mod = _load_module(f)
        for name, obj in list(vars(mod).items()):  # snapshot to allow imports during collection
            if _is_test_func(name, obj):
                for sublabel, runner in _expand_parametrize(name, obj):
                    yield f"{f.stem}::{sublabel}", runner
            elif _is_test_class(name, obj):
                instance = obj()
                for mname, method in inspect.getmembers(instance, inspect.ismethod):
                    if mname.startswith("test_"):
                        def make_runner(inst, mn):
                            def runner():
                                if hasattr(inst, "setup_method"):
                                    inst.setup_method()
                                getattr(inst, mn)()
                            return runner
                        yield f"{f.stem}::{name}::{mname}", make_runner(obj(), mname)


# ---- runner ----


def main(argv):
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    target = Path(argv[1]) if len(argv) > 1 else root / "tests"
    if not target.is_absolute():
        target = root / target
    passed = []
    failed = []
    for label, fn in _collect(target):
        try:
            fn()
            passed.append(label)
            print(f"  PASS  {label}")
        except Exception:
            failed.append((label, traceback.format_exc()))
            print(f"  FAIL  {label}")
    print()
    print(f"{len(passed)} passed, {len(failed)} failed")
    if failed:
        print()
        for label, tb in failed:
            print(f"--- {label} ---")
            print(tb)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
