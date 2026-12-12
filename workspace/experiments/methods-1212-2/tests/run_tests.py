#!/usr/bin/env python3
"""Zero-dependency runner for tests/test_core.py (no pytest needed).

Usage: python tests/run_tests.py [-k substring]
Exit code 0 only if every selected test passes.
"""
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_core  # noqa: E402


def main(argv):
    needle = argv[argv.index("-k") + 1] if "-k" in argv else ""
    names = sorted(n for n in dir(test_core) if n.startswith("test_") and needle in n)
    test_core.setup_module()
    failed = []
    for name in names:
        t0 = time.time()
        try:
            getattr(test_core, name)()
            print(f"PASS  {name}  ({time.time() - t0:.1f}s)")
        except Exception:  # noqa: BLE001 - report every failure, keep going
            failed.append(name)
            print(f"FAIL  {name}  ({time.time() - t0:.1f}s)")
            traceback.print_exc(limit=3)
    print(f"\n{len(names) - len(failed)}/{len(names)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
