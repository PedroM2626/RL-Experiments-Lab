"""Aggregate test runner for the JAX port: python -m jax_port.tests.run_tests [--list]

Every case in every module runs: modules that expose run_all() contribute all of
their cases, the rest one named function. A case SKIPs only when its imports are
absent from this interpreter (the Windows study venv has no flax); any other
exception is a FAIL and the process exits non-zero.

Before 23/09/2026 this runner listed five hard-coded functions, which meant
test_temporal.py never ran at all and only test_losses() of the five MARL cases did
— while README section 19 cited the unrun ones as validation evidence.
"""

import argparse
import importlib
import traceback

import numpy as np

# (label, module, entry point, needs the port venv)
CASES = [
    ("stats", "jax_port.tests.test_stats", "test_stats", False),
    ("parity", "jax_port.tests.test_parity", "test_env_parity", True),
    ("zoo", "jax_port.tests.test_zoo", "test_zoo", True),
    ("smoke", "jax_port.tests.test_smoke", "test_smoke_train", True),
    ("temporal", "jax_port.tests.test_temporal", "test_temporal_shapes", True),
    ("stack", "jax_port.tests.test_temporal", "test_stack", True),
    ("exploration", "jax_port.tests.test_exploration", "run_all", True),
    ("marl", "jax_port.tests.test_marl", "run_all", True),
    ("tv", "jax_port.tests.test_response", "test_tv_max_pairwise", True),
    ("response", "jax_port.tests.test_response", "test_cross_game_response_keys", True),
    ("hrl", "jax_port.tests.test_hrl", "run_all", True),
]


OPTIONAL = {"gym", "procgen", "jaxmarl", "jax", "flax", "optax"}


def run_one(label, module_name, fn_name, needs_env, results, allowed_missing=OPTIONAL):
    try:
        module = importlib.import_module(module_name)
        out = getattr(module, fn_name)()
    except ModuleNotFoundError as e:
        # Only an absent top-level package may skip. Broken imports and missing
        # project modules must fail even in a reduced CI environment.
        if needs_env and e.name in allowed_missing and e.name in OPTIONAL:
            results.setdefault("skip", []).append(f"{label} ({e})")
            print(f"[{label}] SKIP - dependency missing: {e}", flush=True)
            return
        traceback.print_exc()
        results.setdefault("fail", []).append(f"{label}: {e}")
        return
    except Exception:
        traceback.print_exc()
        results.setdefault("fail", []).append(label)
        print(f"[{label}] FAIL", flush=True)
        return
    if isinstance(out, dict) and not out:
        results.setdefault("fail", []).append(f"{label}: no cases")
        return
    cases = out.items() if isinstance(out, dict) else [(None, out)]
    for case, value in cases:
        name = label if case is None else f"{label}:{case}"
        # Assertion-only functions return None. Zero mismatches is a valid metric.
        failed = isinstance(value, (bool, np.bool_)) and not value
        print(f"[{name}] {value}", flush=True)
        results.setdefault("fail" if failed else "pass", []).append(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print the registered cases and exit")
    parser.add_argument("--strict", action="store_true", help="fail on missing dependencies")
    parser.add_argument("--ci", action="store_true", help="allow only gym, procgen and jaxmarl skips")
    args = parser.parse_args()
    allowed = set() if args.strict else ({"gym", "procgen", "jaxmarl"} if args.ci else OPTIONAL)

    if args.list:
        for label, module_name, fn_name, needs_env in CASES:
            print(f"{label:10s} {module_name}.{fn_name}{'  (needs port venv)' if needs_env else ''}")
        return

    results = {}
    for label, module_name, fn_name, needs_env in CASES:
        run_one(label, module_name, fn_name, needs_env, results, allowed)

    passed = results.get("pass", [])
    skipped = results.get("skip", [])
    failed = results.get("fail", [])
    print(f"\nPASS={len(passed)} SKIP={len(skipped)} FAIL={len(failed)}")
    if skipped:
        print("skipped: " + ", ".join(skipped))
    if failed:
        print("failed:  " + ", ".join(failed))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
