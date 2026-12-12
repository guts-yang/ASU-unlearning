"""Zero-dependency test runner.

The host python that owns ``torch`` has no pytest installed, and the pytest
interpreter has no torch. This runner keeps the CPU smoke testable without
touching the user's environment.

Usage:  python3 tests/run_tests.py [-v]
Exit code 0 iff every test passes.
"""
import importlib.util
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv):
    verbose = "-v" in argv
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(ROOT))
    mod = load_module(HERE / "test_core.py", "test_core")

    if hasattr(mod, "setup_module"):
        mod.setup_module()

    names = sorted(n for n in dir(mod) if n.startswith("test_"))
    passed, failed = [], []
    for name in names:
        fn = getattr(mod, name)
        try:
            fn()
            passed.append(name)
            if verbose:
                print(f"PASS {name}")
        except Exception:
            failed.append(name)
            print(f"FAIL {name}")
            traceback.print_exc()

    print(f"\n{len(passed)} passed, {len(failed)} failed, {len(names)} total")
    if failed:
        print("failed:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
