"""Run every test_* function of tests/test_*.py and report the failures (no pytest needed).

    python tests/run_tests.py [NAME ...]     NAME selects the test modules whose file name contains it
"""
import importlib.util
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(filters):
    files = sorted((ROOT / "tests").glob("test_*.py"))
    if filters:
        files = [f for f in files if any(s in f.stem for s in filters)]
    n_pass = n_fail = 0
    for f in files:
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:
            n_fail += 1
            print(f"ERROR importing {f.name}\n{traceback.format_exc()}")
            continue
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            t0 = time.time()
            try:
                getattr(mod, name)()
                n_pass += 1
                print(f"PASS {f.stem}.{name} ({time.time() - t0:.1f} s)")
            except Exception:
                n_fail += 1
                print(f"FAIL {f.stem}.{name}\n{traceback.format_exc()}")
    print(f"\n{n_pass} passed, {n_fail} failed")
    return 1 if n_fail or not n_pass else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
