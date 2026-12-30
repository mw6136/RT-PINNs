"""Test for benchmarks/iles_bench_deck.py: its timing code fits the input file of the simulations."""
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_timing_code_fits_the_deck():
    """All changes find their place in iles/pyranda_rt_deck.py, and the result compiles."""
    os.environ.setdefault("RT_BENCH_CYCLES", "1")
    spec = importlib.util.spec_from_file_location("iles_bench_deck", ROOT / "benchmarks" / "iles_bench_deck.py")
    deck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deck)
    text = deck.timed_deck()
    compile(text, "pyranda_rt_deck.py", "exec")
    assert text.count("bench_finish('bench', t)") == 1
