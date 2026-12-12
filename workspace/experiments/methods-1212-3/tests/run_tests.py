"""Zero-dependency runner: python tests/run_tests.py"""
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_core  # noqa: E402

names = [n for n in dir(test_core) if n.startswith("test_")]
fails = 0
for n in names:
    t0 = time.time()
    try:
        getattr(test_core, n)()
        print(f"PASS {n} ({time.time() - t0:.1f}s)")
    except Exception:
        fails += 1
        print(f"FAIL {n}")
        traceback.print_exc()
print(f"{len(names) - fails}/{len(names)} passed")
sys.exit(1 if fails else 0)
