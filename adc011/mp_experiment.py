"""Deterministic mixed-precision overflow scenarios and arrival-order matrix.

This module wires :mod:`adc011.mixed_precision` into fixed, reproducible
workloads so the same overflow can be placed at:

* the first non-empty contribution of the opening cycle
  (``first_nonempty`` -- an empty part may precede it);
* the short final (tail) cycle (``tail_cycle``).

For every placement it replays several device arrival orders -- canonical,
reversed, fixed-seed shuffles and a threaded completion order -- and exposes
the overflow verdict, visible step count and final state for comparison.
"""
from __future__ import annotations

import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from queue import Queue

from .mixed_precision import (
    CycleCoordinator,
    CyclePlan,
    MpConfig,
    MpContribution,
    MpTrainer,
    PartGroup,
    stats_object_bytes,
    stats_wire_bytes,
)
from .vector_training import VectorState, advance, evaluate

PLACEMENT_FIRST = "first_nonempty"
PLACEMENT_TAIL = "tail_cycle"
PLACEMENTS = (PLACEMENT_FIRST, PLACEMENT_TAIL)

ORDER_FORWARD = "forward"
ORDER_REVERSE = "reverse"
ORDER_CONCURRENT = "concurrent"
ORDER_MODES = (
    ORDER_FORWARD,
    ORDER_REVERSE,
    "shuffle-seed-1",
    "shuffle-seed-2",
    "shuffle-seed-3",
    ORDER_CONCURRENT,
)

_PROFILES = {
    # Fast unit-test workload: small dimension and sample counts.
    "test": {"dim": 8, "cycles": 3, "parts": 4, "normal_per_group": 12,
             "tokens": 4, "devices": 4},
    # Benchmark workload: same shape as bench_vector (1000 samples/run shape).
    "bench": {"dim": 16, "cycles": 4, "parts": 8, "normal_per_group": 125,
              "tokens": 8, "devices": 4},
}

#: Spike sample strength: its single dim-0 token contributes
#: 2 * (0.1 * F) * F = 0.2 * F^2 to the part gradient sum at w0 = 0.1.
_FIRST_SPIKE_STRENGTH = 400.0   # gradient sum 32000 -> scale 4 overflows, 2 recovers
_TAIL_SPIKE_STRENGTH = 280.0    # robust one-backoff recovery despite tail drift


class _KeySequence:
    def __init__(self) -> None:
        self._counter = 0

    def next_key(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter}"


def _normal_sample(key: str, index: int, dim: int, tokens: int):
    features = tuple(
        tuple(((index + token + dimension) % 13) / 13.0
              for dimension in range(dim))
        for token in range(tokens))
    targets = tuple(float((index + token) % 7) for token in range(tokens))
    valid = tuple(token % 5 != 0 for token in range(tokens))
    from .vector_training import VectorSample
    return VectorSample(key, features, targets, valid)


def _spike_sample(key: str, strength: float, dim: int):
    from .vector_training import VectorSample
    features = ((strength,) + (0.0,) * (dim - 1),)
    return VectorSample(key, features, (0.0,), (True,))


@dataclass(frozen=True)
class ScenarioSpec:
    placement: str
    profile: str
    dimension: int
    cycles: int
    plans: tuple[CyclePlan, ...]
    initial_state: VectorState
    config: MpConfig
    overflow_cycle: int
    overflow_part: int
    description: str


def build_scenario(placement: str, profile: str = "test") -> ScenarioSpec:
    if placement not in PLACEMENTS:
        raise ValueError(f"unknown placement {placement!r}")
    if profile not in _PROFILES:
        raise ValueError(f"unknown profile {profile!r}")
    params = _PROFILES[profile]
    dim = params["dim"]
    cycle_count = params["cycles"]
    part_count = params["parts"]
    normal_per_group = params["normal_per_group"]
    tokens = params["tokens"]
    devices = params["devices"]
    keys = _KeySequence()
    sample_index = 0

    def normal_group(part_id: int, cycle: int) -> PartGroup:
        nonlocal sample_index
        samples = []
        for _ in range(normal_per_group):
            sample_index += 1
            samples.append(_normal_sample(
                keys.next_key(f"c{cycle}-p{part_id}"), sample_index, dim, tokens))
        return PartGroup(part_id, part_id % devices, tuple(samples))

    plans: list[CyclePlan] = []
    overflow_cycle = 0 if placement == PLACEMENT_FIRST else cycle_count - 1
    overflow_part = 1

    for cycle in range(cycle_count):
        groups: list[PartGroup] = []
        if placement == PLACEMENT_FIRST and cycle == 0:
            # An empty leading part: part 1 is the first non-empty contribution
            # and carries the overflow spike.
            groups.append(PartGroup(0, 0, ()))
            spike = _spike_sample(keys.next_key("spike-first"),
                                  _FIRST_SPIKE_STRENGTH, dim)
            overflow_group = normal_group(overflow_part, cycle)
            groups.append(PartGroup(
                overflow_part, overflow_part % devices,
                (spike,) + overflow_group.samples))
            for part_id in range(2, part_count):
                groups.append(normal_group(part_id, cycle))
        elif placement == PLACEMENT_TAIL and cycle == cycle_count - 1:
            # Short tail cycle: one empty part followed by the overflow part.
            groups.append(PartGroup(0, 0, ()))
            spike = _spike_sample(keys.next_key("spike-tail"),
                                  _TAIL_SPIKE_STRENGTH, dim)
            overflow_group = normal_group(overflow_part, cycle)
            groups.append(PartGroup(
                overflow_part, overflow_part % devices,
                (spike,) + overflow_group.samples))
        else:
            for part_id in range(part_count):
                groups.append(normal_group(part_id, cycle))
        plans.append(CyclePlan(cycle, tuple(groups)))

    initial_state = VectorState(0, (0.1,) * dim, (0.0,) * dim)
    if placement == PLACEMENT_FIRST:
        config = MpConfig(learning_rate=0.001, momentum=0.9,
                          initial_scale=4.0, backoff_factor=0.5,
                          min_scale=0.25, max_attempts=8)
        description = ("overflow planted in the first non-empty part of "
                       "cycle 0 (part 1, after an empty part)")
    else:
        config = MpConfig(learning_rate=0.001, momentum=0.9,
                          initial_scale=6.0, backoff_factor=0.5,
                          min_scale=0.25, max_attempts=8)
        description = (f"overflow planted in the first non-empty part of the "
                       f"short tail cycle {cycle_count - 1} (part 1)")

    return ScenarioSpec(placement, profile, dim, cycle_count, tuple(plans),
                       initial_state, config, overflow_cycle, overflow_part,
                       description)


def arrival_permutation(plan: CyclePlan, mode: str) -> tuple[int, ...]:
    expected = plan.expected
    if mode == ORDER_FORWARD:
        return expected
    if mode == ORDER_REVERSE:
        return tuple(reversed(expected))
    if mode.startswith("shuffle-seed-"):
        seed = int(mode.split("-", 2)[2])
        order = list(expected)
        random.Random(seed).shuffle(order)
        return tuple(order)
    if mode == ORDER_CONCURRENT:
        raise ValueError("concurrent order is produced by the threaded driver")
    raise ValueError(f"unknown arrival mode {mode!r}")


def reference_trajectory(spec: ScenarioSpec):
    """FP32 complete-batch reference for every cycle, chained from the initial state."""
    state = spec.initial_state
    entry_states: list[VectorState] = []
    reference_states: list[VectorState] = []
    for plan in spec.plans:
        entry_states.append(state)
        all_samples = tuple(sample for group in plan.groups for sample in group.samples)
        stats = evaluate(all_samples, 0, state.weights)
        state = advance(state, (stats,), spec.config.learning_rate,
                        spec.config.momentum)
        reference_states.append(state)
    return tuple(entry_states), tuple(reference_states)


def _evaluate_cycle(plan: CyclePlan, weights: tuple[float, ...]) -> dict[int, MpContribution]:
    return {
        group.part_id: MpContribution(
            plan.cycle, group.part_id,
            evaluate(group.samples, group.device, weights))
        for group in plan.groups
    }


def _concurrent_arrival(plan: CyclePlan,
                        contributions: dict[int, MpContribution],
                        trainer: MpTrainer) -> tuple[int, ...]:
    """Devices finish after deterministic delays; the queue records arrival order."""
    completions: Queue[int] = Queue()
    delays = {
        part_id: ((part_id * 13 + plan.cycle * 7) % 5) * 0.0015
        for part_id in plan.expected
    }

    def worker(part_id: int) -> None:
        time.sleep(delays[part_id])
        completions.put(part_id)

    with ThreadPoolExecutor(max_workers=max(1, len(plan.groups))) as pool:
        futures = [pool.submit(worker, part_id) for part_id in plan.expected]
        arrival: list[int] = []
        for _ in plan.expected:
            part_id = completions.get()
            arrival.append(part_id)
            trainer.submit(contributions[part_id])
        for future in futures:
            future.result()
    return tuple(arrival)


@dataclass
class OrderRun:
    placement: str
    profile: str
    mode: str
    arrival: tuple[tuple[int, ...], ...]
    trainer: MpTrainer
    entry_states: tuple[VectorState, ...]
    local_reference: tuple[VectorState, ...]
    reference_states: tuple[VectorState, ...]
    cycle_bytes: tuple[int, ...]
    cycle_wire_bytes: tuple[int, ...]
    bound_bytes: int
    bound_wire_bytes: int
    max_abs_weight_error: float
    max_abs_velocity_error: float
    max_rel_weight_error: float
    max_rel_velocity_error: float
    per_cycle_error: tuple[dict[str, float], ...]


def _max_abs_diff(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return max(abs(a - b) for a, b in zip(left, right))


def _max_rel_diff(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    scale = max((abs(value) for value in right), default=0.0)
    if scale == 0.0:
        return _max_abs_diff(left, right)
    return _max_abs_diff(left, right) / scale


def run_order(spec: ScenarioSpec, mode: str = ORDER_FORWARD) -> OrderRun:
    """Execute one full scenario under one device arrival mode."""
    trainer = MpTrainer(spec.initial_state, spec.config, spec.plans)
    entry_states: list[VectorState] = []
    local_reference: list[VectorState] = []
    arrival: list[tuple[int, ...]] = []
    cycle_bytes: list[int] = []
    cycle_wire_bytes: list[int] = []
    per_cycle_error: list[dict[str, float]] = []

    for plan in spec.plans:
        entry = trainer.state
        entry_states.append(entry)
        contributions = _evaluate_cycle(plan, entry.weights)
        cycle_bytes.append(sum(
            stats_object_bytes(contribution.stats)
            for contribution in contributions.values()))
        cycle_wire_bytes.append(sum(
            stats_wire_bytes(contribution.stats)
            for contribution in contributions.values()))

        all_samples = tuple(sample for group in plan.groups for sample in group.samples)
        full_stats = evaluate(all_samples, 0, entry.weights)
        local_ref = advance(entry, (full_stats,), spec.config.learning_rate,
                            spec.config.momentum)
        local_reference.append(local_ref)

        if mode == ORDER_CONCURRENT:
            order = _concurrent_arrival(plan, contributions, trainer)
        else:
            order = arrival_permutation(plan, mode)
            for part_id in order:
                trainer.submit(contributions[part_id])
        arrival.append(order)

        result = trainer.result(plan.cycle)
        assert result is not None
        per_cycle_error.append({
            "cycle": float(plan.cycle),
            "abs_weight": _max_abs_diff(result.state.weights, local_ref.weights),
            "abs_velocity": _max_abs_diff(result.state.velocity, local_ref.velocity),
            "rel_weight": _max_rel_diff(result.state.weights, local_ref.weights),
            "rel_velocity": _max_rel_diff(result.state.velocity, local_ref.velocity),
            "scale": result.scale,
            "attempts": float(result.attempts),
        })

    _entries, reference_states = reference_trajectory(spec)
    final = trainer.state
    ref_final = reference_states[-1]
    return OrderRun(
        placement=spec.placement, profile=spec.profile, mode=mode,
        arrival=tuple(arrival), trainer=trainer,
        entry_states=tuple(entry_states),
        local_reference=tuple(local_reference),
        reference_states=reference_states,
        cycle_bytes=tuple(cycle_bytes),
        cycle_wire_bytes=tuple(cycle_wire_bytes),
        bound_bytes=max(cycle_bytes),
        bound_wire_bytes=max(cycle_wire_bytes),
        max_abs_weight_error=_max_abs_diff(final.weights, ref_final.weights),
        max_abs_velocity_error=_max_abs_diff(final.velocity, ref_final.velocity),
        max_rel_weight_error=_max_rel_diff(final.weights, ref_final.weights),
        max_rel_velocity_error=_max_rel_diff(final.velocity, ref_final.velocity),
        per_cycle_error=tuple(per_cycle_error),
    )


@dataclass
class MatrixReport:
    spec: ScenarioSpec
    runs: dict[str, OrderRun]
    verdict_signature: tuple[tuple, ...]
    invariants: dict[str, dict[str, object]]

    @property
    def ok(self) -> bool:
        return all(bool(row["verdict_matches"]) and bool(row["step_matches"])
                   and bool(row["state_identical"]) and bool(row["arrival_permutation"])
                   and bool(row["memory_within_bound"])
                   for row in self.invariants.values())


def run_matrix(placement: str, profile: str = "test",
               modes: tuple[str, ...] = ORDER_MODES) -> MatrixReport:
    spec = build_scenario(placement, profile)
    runs = {mode: run_order(spec, mode) for mode in modes}
    baseline = runs[ORDER_FORWARD]
    baseline_verdict = baseline.trainer.verdict_signature()
    baseline_state = (baseline.trainer.state.weights,
                      baseline.trainer.state.velocity)
    invariants: dict[str, dict[str, object]] = {}
    for mode, run in runs.items():
        expected_arrival = tuple(plan.expected for plan in spec.plans)
        arrival_permutation_ok = all(
            sorted(seen) == sorted(expected)
            for seen, expected in zip(run.arrival, expected_arrival))
        final_state = (run.trainer.state.weights, run.trainer.state.velocity)
        invariants[mode] = {
            "verdict_matches": run.trainer.verdict_signature() == baseline_verdict,
            "step_matches": run.trainer.visible_step == spec.cycles
                            == baseline.trainer.visible_step,
            "state_identical": final_state == baseline_state,
            "arrival_permutation": arrival_permutation_ok,
            "memory_within_bound": (
                run.trainer.peak_staged_object_bytes <= run.bound_bytes
                and run.trainer.peak_staged_wire_bytes <= run.bound_wire_bytes),
            "final_step": run.trainer.visible_step,
            "staging_peak_bytes": run.trainer.peak_staged_object_bytes,
            "bound_bytes": run.bound_bytes,
            "staging_peak_wire_bytes": run.trainer.peak_staged_wire_bytes,
            "bound_wire_bytes": run.bound_wire_bytes,
            "arrival": [list(order) for order in run.arrival],
            "verdict": [
                {"cycle": event[0], "attempt": event[1], "scale": event[2],
                 "offending_parts": list(event[3]),
                 "offending_dims": [list(pair) for pair in event[4]]}
                for event in run.trainer.verdict_signature()
            ],
            "max_rel_weight_error": run.max_rel_weight_error,
            "max_rel_velocity_error": run.max_rel_velocity_error,
        }
    return MatrixReport(spec=spec, runs=runs,
                        verdict_signature=baseline_verdict,
                        invariants=invariants)


def time_recovery_vs_full(spec: ScenarioSpec, repeats: int = 7) -> dict[str, object]:
    """Time overflow recovery against same-input FP32 complete-batch recompute."""
    plan = spec.plans[spec.overflow_cycle]
    entry_states, _reference_states = reference_trajectory(spec)
    entry = entry_states[spec.overflow_cycle]

    # The other contributions are already collected and staged before the
    # recovery clock starts; only the recovery episode itself is timed.
    collected = {
        group.part_id: MpContribution(
            plan.cycle, group.part_id,
            evaluate(group.samples, group.device, entry.weights))
        for group in plan.groups
    }

    recovery_times: list[float] = []
    result = None
    events: list = []
    for _ in range(repeats):
        coordinator = CycleCoordinator(
            plan, entry, spec.config, spec.config.initial_scale,
            recompute=lambda cycle, part_id: evaluate(
                plan.group(part_id).samples, plan.group(part_id).device,
                entry.weights))
        for part_id in plan.expected:
            coordinator.submit(collected[part_id])
        start = time.perf_counter()
        result = coordinator.commit_with_recovery()
        recovery_times.append((time.perf_counter() - start) * 1000.0)
        events = coordinator.events

    all_samples = tuple(sample for group in plan.groups for sample in group.samples)
    full_times: list[float] = []
    full_state = None
    for _ in range(repeats):
        start = time.perf_counter()
        full_stats = evaluate(all_samples, 0, entry.weights)
        full_state = advance(entry, (full_stats,), spec.config.learning_rate,
                             spec.config.momentum)
        full_times.append((time.perf_counter() - start) * 1000.0)

    assert result is not None and full_state is not None
    ref_stats = evaluate(all_samples, 0, entry.weights)
    reference = advance(entry, (ref_stats,), spec.config.learning_rate,
                        spec.config.momentum)
    recovery_median = statistics.median(recovery_times[1:])
    full_median = statistics.median(full_times[1:])
    offending_parts = tuple(sorted({
        part_id for event in events for part_id in event.offending_parts}))
    return {
        "placement": spec.placement,
        "overflow_cycle": plan.cycle,
        "overflow_part": spec.overflow_part,
        "total_parts": len(plan.expected),
        "recomputed_parts": len(offending_parts),
        "recovery_median_ms": recovery_median,
        "full_fp32_recompute_median_ms": full_median,
        "ratio_full_over_recovery": full_median / recovery_median,
        "recovery_runs_ms": recovery_times,
        "full_runs_ms": full_times,
        "recovery_attempts": result.attempts,
        "final_scale": result.scale,
        "overflow_events": [
            {"attempt": event.attempt, "scale": event.scale,
             "offending_parts": list(event.offending_parts)}
            for event in events],
        "max_abs_weight_error_vs_fp32": _max_abs_diff(
            result.state.weights, reference.weights),
        "max_abs_velocity_error_vs_fp32": _max_abs_diff(
            result.state.velocity, reference.velocity),
        "max_rel_weight_error_vs_fp32": _max_rel_diff(
            result.state.weights, reference.weights),
        "max_rel_velocity_error_vs_fp32": _max_rel_diff(
            result.state.velocity, reference.velocity),
    }
