"""Benchmark for mixed-precision overflow recovery and arrival-order invariance.

Runs both overflow placements (first non-empty contribution of cycle 0 and the
short tail cycle) at bench scale, replays six device arrival orders per
placement, and records:

* the overflow verdict and final visible step for every order (must agree);
* mixed-precision retry error against the same-input FP32 full-batch reference;
* recovery wall time versus an FP32 complete-cycle recomputation;
* the staging high-water mark against one complete cycle's contribution volume
  and Python traced memory.

Usage:  python3 bench_mixed_precision.py
"""
from __future__ import annotations

import json
import statistics
import time
import tracemalloc

from adc011.mp_experiment import (
    ORDER_MODES,
    PLACEMENTS,
    build_scenario,
    run_matrix,
    run_order,
    time_recovery_vs_full,
)


def _matrix_summary(placement: str) -> dict:
    report = run_matrix(placement, "bench", modes=ORDER_MODES)
    rows = {}
    for mode, invariant in report.invariants.items():
        rows[mode] = {
            "verdict_matches_forward": invariant["verdict_matches"],
            "final_visible_step": invariant["final_step"],
            "state_bit_identical_to_forward": invariant["state_identical"],
            "arrival_is_expected_permutation": invariant["arrival_permutation"],
            "memory_within_cycle_contribution_bound":
                invariant["memory_within_bound"],
            "staging_peak_object_bytes": invariant["staging_peak_bytes"],
            "complete_cycle_object_bytes": invariant["bound_bytes"],
            "staging_peak_wire_bytes": invariant["staging_peak_wire_bytes"],
            "complete_cycle_wire_bytes": invariant["bound_wire_bytes"],
            "max_rel_weight_error_vs_fp32_trajectory":
                invariant["max_rel_weight_error"],
            "max_rel_velocity_error_vs_fp32_trajectory":
                invariant["max_rel_velocity_error"],
            "actual_arrival": invariant["arrival"],
            "overflow_verdict": invariant["verdict"],
        }
    return {
        "placement": placement,
        "description": report.spec.description,
        "cycles": report.spec.cycles,
        "parameters": report.spec.dimension,
        "all_invariants_hold": report.ok,
        "forward_verdict": [
            {"cycle": event[0], "attempt": event[1], "scale": event[2],
             "offending_parts": list(event[3]),
             "offending_dims": [list(pair) for pair in event[4]]}
            for event in report.runs["forward"].trainer.verdict_signature()
        ],
        "orders": rows,
    }


def _memory_telemetry(placement: str) -> dict:
    spec = build_scenario(placement, "bench")
    tracemalloc.start()
    start = time.perf_counter()
    run = run_order(spec, "forward")
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    _current, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "placement": placement,
        "forward_run_ms": elapsed_ms,
        "tracemalloc_peak_bytes": peak_traced,
        "staging_peak_object_bytes": run.trainer.peak_staged_object_bytes,
        "complete_cycle_object_bytes": run.bound_bytes,
        "staging_peak_wire_bytes": run.trainer.peak_staged_wire_bytes,
        "complete_cycle_wire_bytes": run.bound_wire_bytes,
        "extra_staging_within_bound": (
            run.trainer.peak_staged_object_bytes <= run.bound_bytes
            and run.trainer.peak_staged_wire_bytes <= run.bound_wire_bytes),
    }


def main() -> None:
    matrices = {placement: _matrix_summary(placement) for placement in PLACEMENTS}
    timings = {placement: time_recovery_vs_full(
        build_scenario(placement, "bench"), repeats=7)
        for placement in PLACEMENTS}
    memory = {placement: _memory_telemetry(placement) for placement in PLACEMENTS}

    all_ok = all(matrix["all_invariants_hold"] for matrix in matrices.values())
    memory_ok = all(item["extra_staging_within_bound"] for item in memory.values())
    payload = {
        "experiment": "adc-011 mixed-precision atomic-cycle overflow recovery",
        "precision": "IEEE-754 binary16 cast of loss-scaled part gradient sums; "
                     "FP32 master weights and momentum",
        "scenarios": {
            placement: {
                "matrix": matrices[placement],
                "recovery_vs_full_recompute": timings[placement],
                "memory": memory[placement],
            }
            for placement in PLACEMENTS
        },
        "all_arrival_invariants_hold": all_ok,
        "all_staging_bounds_hold": memory_ok,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not all_ok or not memory_ok:
        raise SystemExit("mixed-precision invariant check failed")


if __name__ == "__main__":
    main()
