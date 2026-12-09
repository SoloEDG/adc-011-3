"""Mixed-precision cumulative-cycle training with atomic overflow recovery.

The laboratory keeps FP32 (Python ``float``) master parameters and momentum and
models a device's low-precision contribution as an IEEE-754 binary16 cast of the
loss-scaled local gradient sums.  A cumulative period (cycle) is one atomic
optimizer step: the cycle's parameters *and* momentum are either both replaced
by the single effective mixed-precision computation, or both keep their
entry values when the cycle is rejected.

Semantics when a device delivers an unrepresentable gradient at cycle end:

* every already-admitted contribution stays in the cycle staging area (identity
  checked, duplicate/conflict rules unchanged);
* ``VectorState`` (step, weights, velocity) is never partially mutated -- the
  state is a frozen dataclass and the trainer only swaps it after the whole
  cycle commits;
* the failed attempt is recorded as an :class:`CycleOverflow` verdict naming the
  cycle and the offending part identities, which is independent of arrival
  order because aggregation always walks ``CyclePlan.expected``;
* recovery backs off the loss scale and recomputes the offending device
  contribution from its samples, reusing every already-collected part, then
  retries the same atomic commit;
* only a successful commit increments the visible step number.

The module is standard-library only and deliberately single-process; it is the
in-memory counterpart of :mod:`adc011.submission` / :mod:`adc011.durable` for
the multi-parameter momentum trainer in :mod:`adc011.vector_training`.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Callable, Mapping

from .vector_training import (
    VectorSample,
    VectorState,
    VectorStats,
    evaluate as evaluate_vector,
)

#: Largest finite IEEE-754 binary16 value.  Scaled gradient components above
#: this threshold are treated as unrepresentable (the device would emit inf).
FP16_MAX = 65504.0

#: Relative rounding scale of binary16 around normal-range magnitudes.
FP16_REL_EPS = 2.0 ** -10


def fp16_round(value: float) -> float:
    """Round a finite float to the nearest IEEE-754 binary16 value.

    Values outside the finite binary16 range map to signed infinity so callers
    can treat the result as the value a low-precision device would produce.
    """
    if math.isnan(value):
        return math.nan
    if math.isinf(value):
        return value
    if abs(value) > FP16_MAX:
        return math.copysign(math.inf, value)
    return struct.unpack("e", struct.pack("e", value))[0]


def scaled_component_representable(gradient: float, scale: float) -> bool:
    """Return whether ``scale * gradient`` is a finite binary16 quantity."""
    scaled = gradient * scale
    return math.isfinite(scaled) and abs(scaled) <= FP16_MAX


def stats_digest(stats: VectorStats) -> str:
    body = json.dumps(asdict(stats), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def stats_object_bytes(stats: VectorStats) -> int:
    """Deterministic structural footprint estimate of one staged contribution.

    Counts the instance baseline, scalar fields, the sample-key tuple with its
    strings and the gradient tuple with its floats.  The per-instance
    ``__dict__`` table is intentionally excluded: CPython reports its
    ``sys.getsizeof`` through shared key-table accounting that varies with
    process history, which would make the staging bound non-reproducible.
    """
    total = sys.getsizeof(stats)
    total += sys.getsizeof(stats.device)
    total += sys.getsizeof(stats.tokens)
    total += sys.getsizeof(stats.loss_sum)
    total += sys.getsizeof(stats.sample_keys)
    total += sum(sys.getsizeof(key) for key in stats.sample_keys)
    total += sys.getsizeof(stats.gradient_sum)
    total += sum(sys.getsizeof(component) for component in stats.gradient_sum)
    return total


def stats_wire_bytes(stats: VectorStats) -> int:
    """Serialized (JSON) contribution volume, matching the durable wire form."""
    body = json.dumps(asdict(stats), sort_keys=True, separators=(",", ":"))
    return len(body.encode("utf-8"))


@dataclass(frozen=True)
class MpConfig:
    """Optimizer and loss-scaling policy for a mixed-precision run."""

    learning_rate: float = 0.001
    momentum: float = 0.9
    initial_scale: float = 4.0
    backoff_factor: float = 0.5
    min_scale: float = 0.25
    max_attempts: int = 8

    def __post_init__(self) -> None:
        if self.learning_rate < 0:
            raise ValueError("learning_rate must be nonnegative")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("momentum must lie in [0, 1)")
        if self.initial_scale <= 0:
            raise ValueError("initial_scale must be positive")
        if not 0.0 < self.backoff_factor < 1.0:
            raise ValueError("backoff_factor must lie in (0, 1)")
        if self.min_scale <= 0 or self.min_scale > self.initial_scale:
            raise ValueError("min_scale must be positive and <= initial_scale")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    def backed_off(self, scale: float) -> float:
        return max(self.min_scale, scale * self.backoff_factor)


class CycleOverflow(Exception):
    """A cycle's effective mixed-precision computation is not representable.

    The exception is raised before optimizer state is touched.  ``offending``
    maps each offending canonical part id to the gradient dimensions that
    overflowed, in canonical part/dimension order, so the verdict is independent
    of the order in which contributions arrived.
    """

    def __init__(self, cycle: int, scale: float,
                 offending: tuple[tuple[int, tuple[int, ...]], ...]):
        if not offending:
            raise ValueError("CycleOverflow requires at least one offending part")
        self.cycle = cycle
        self.scale = scale
        self.offending = offending
        parts = ", ".join(str(part_id) for part_id in self.offending_parts)
        super().__init__(
            f"cycle {cycle}: unrepresentable mixed-precision gradient at "
            f"loss scale {scale!r}; offending parts: {parts}")

    @property
    def offending_parts(self) -> tuple[int, ...]:
        seen: list[int] = []
        for part_id, _dims in self.offending:
            if part_id not in seen:
                seen.append(part_id)
        return tuple(seen)

    @property
    def offending_dimensions(self) -> tuple[tuple[int, int], ...]:
        return tuple((part_id, dim)
                     for part_id, dims in self.offending
                     for dim in dims)


@dataclass(frozen=True)
class OverflowEvent:
    """One failed commit attempt inside a cycle's recovery sequence."""

    cycle: int
    attempt: int
    scale: float
    offending: tuple[tuple[int, tuple[int, ...]], ...]

    @property
    def offending_parts(self) -> tuple[int, ...]:
        return CycleOverflow(self.cycle, self.scale, self.offending).offending_parts


@dataclass(frozen=True)
class CycleResult:
    """The single atomic outcome of a cycle: new state plus effective gradient."""

    cycle: int
    state: VectorState
    gradient: tuple[float, ...]
    scale: float
    attempts: int
    events: tuple[OverflowEvent, ...]


@dataclass(frozen=True)
class MpContribution:
    """One device contribution to one cumulative cycle."""

    cycle: int
    part_id: int
    stats: VectorStats

    @property
    def digest(self) -> str:
        return stats_digest(self.stats)


@dataclass(frozen=True)
class PartGroup:
    """A canonical part identity plus the samples its device computed."""

    part_id: int
    device: int
    samples: tuple[VectorSample, ...] = ()


@dataclass(frozen=True)
class CyclePlan:
    """The expected part identities (in canonical aggregation order) of a cycle."""

    cycle: int
    groups: tuple[PartGroup, ...]

    def __post_init__(self) -> None:
        ids = tuple(group.part_id for group in self.groups)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("cycle plan requires unique nonempty part identities")

    @property
    def expected(self) -> tuple[int, ...]:
        return tuple(group.part_id for group in self.groups)

    def group(self, part_id: int) -> PartGroup:
        for group in self.groups:
            if group.part_id == part_id:
                return group
        raise KeyError(f"part {part_id} not in cycle {self.cycle}")


def commit_cycle(state: VectorState, cycle: int,
                 items: tuple[tuple[int, VectorStats], ...],
                 scale: float, config: MpConfig) -> CycleResult:
    """Perform one atomic mixed-precision cycle computation.

    ``items`` must be in canonical :attr:`CyclePlan.expected` order.  On
    overflow :class:`CycleOverflow` is raised and ``state`` is untouched.  On
    success a brand-new frozen :class:`VectorState` (step, weights and
    velocity together) is returned.
    """
    if not items:
        raise ValueError("cannot commit an empty cycle")
    dimension = len(state.weights)
    if len(state.velocity) != dimension:
        raise ValueError("parameter and momentum dimension mismatch")
    for part_id, stats in items:
        if len(stats.gradient_sum) != dimension:
            raise ValueError(f"part {part_id} gradient dimension differs from model")

    identities = tuple(key for _part_id, stats in items for key in stats.sample_keys)
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate sample identity in cycle")

    offending: list[tuple[int, tuple[int, ...]]] = []
    scaled_accumulator = [0.0] * dimension
    for part_id, stats in items:
        bad_dims = tuple(
            dim for dim, gradient in enumerate(stats.gradient_sum)
            if not scaled_component_representable(gradient, scale))
        if bad_dims:
            offending.append((part_id, bad_dims))
            continue
        for dim, gradient in enumerate(stats.gradient_sum):
            scaled_accumulator[dim] += fp16_round(gradient * scale)

    if offending:
        raise CycleOverflow(cycle, scale, tuple(offending))

    total_tokens = sum(stats.tokens for _part_id, stats in items)
    if total_tokens == 0:
        gradient = tuple(0.0 for _ in range(dimension))
    else:
        # De-scale the binary16-rounded part sums, then apply token weighting.
        gradient = tuple(accumulator / (scale * total_tokens)
                         for accumulator in scaled_accumulator)
    if not all(math.isfinite(value) for value in gradient):
        raise CycleOverflow(cycle, scale,
                            ((items[0][0], tuple(range(dimension))),))

    velocity = tuple(config.momentum * old + new
                     for old, new in zip(state.velocity, gradient))
    weights = tuple(weight - config.learning_rate * update
                    for weight, update in zip(state.weights, velocity))
    if not all(math.isfinite(value) for value in weights + velocity):
        raise CycleOverflow(cycle, scale,
                             ((items[0][0], tuple(range(dimension))),))

    new_state = VectorState(state.step + 1, weights, velocity)
    return CycleResult(cycle, new_state, gradient, scale, attempts=1, events=())


RecomputeHook = Callable[[int, int], VectorStats]


class CycleCoordinator:
    """Stages one cycle's contributions and drives atomic commit/retry.

    The coordinator is single-threaded; :class:`MpTrainer` serializes access
    for concurrent submission.
    """

    def __init__(self, plan: CyclePlan, entry_state: VectorState,
                 config: MpConfig, scale: float | None = None,
                 recompute: RecomputeHook | None = None):
        self.plan = plan
        self.cycle = plan.cycle
        self.config = config
        self.entry_state = entry_state
        self._state = entry_state
        self.scale = config.initial_scale if scale is None else float(scale)
        self._recompute = recompute
        self._stage: dict[int, VectorStats] = {}
        self._digests: dict[int, str] = {}
        self._result: CycleResult | None = None
        self._committed_ids: tuple[int, ...] | None = None
        self.events: list[OverflowEvent] = []
        self.staged_object_bytes = 0
        self.staged_wire_bytes = 0
        self.peak_staged_object_bytes = 0
        self.peak_staged_wire_bytes = 0

    @property
    def state(self) -> VectorState:
        """The visible optimizer state: entry state until a commit succeeds."""
        return self._state

    @property
    def result(self) -> CycleResult | None:
        return self._result

    @property
    def is_complete(self) -> bool:
        # Every submitted part id was validated against the plan, so reaching
        # the expected count means the whole cycle has arrived.
        return len(self._stage) == len(self.plan.expected)

    def submit(self, contribution: MpContribution) -> None:
        if contribution.cycle != self.cycle:
            raise ValueError("contribution belongs to a different cycle")
        if contribution.part_id not in self.plan.expected:
            raise ValueError("contribution part identity not expected")
        if self._result is not None:
            raise ValueError("cycle already committed")
        previous_digest = self._digests.get(contribution.part_id)
        if previous_digest is not None:
            if previous_digest != contribution.digest:
                raise ValueError("conflicting duplicate contribution")
            return
        self._stage[contribution.part_id] = contribution.stats
        self._digests[contribution.part_id] = contribution.digest
        self._refresh_staging_bytes()

    def received_ids(self) -> tuple[int, ...]:
        if self._committed_ids is not None:
            return self._committed_ids
        return tuple(part_id for part_id in self.plan.expected
                     if part_id in self._stage)

    def _refresh_staging_bytes(self) -> None:
        self.staged_object_bytes = sum(stats_object_bytes(stats)
                                       for stats in self._stage.values())
        self.staged_wire_bytes = sum(stats_wire_bytes(stats)
                                     for stats in self._stage.values())
        self.peak_staged_object_bytes = max(self.peak_staged_object_bytes,
                                            self.staged_object_bytes)
        self.peak_staged_wire_bytes = max(self.peak_staged_wire_bytes,
                                          self.staged_wire_bytes)

    def _ordered_items(self) -> tuple[tuple[int, VectorStats], ...]:
        if len(self._stage) != len(self.plan.expected):
            raise ValueError("cannot commit before all expected contributions arrive")
        return tuple((part_id, self._stage[part_id])
                     for part_id in self.plan.expected)

    def attempt_commit(self) -> CycleResult:
        """One atomic computation at the current scale.

        Raises :class:`CycleOverflow` without changing state, scale or staged
        contributions.  On success the coordinator adopts the new state.
        """
        result = commit_cycle(self._state, self.cycle, self._ordered_items(),
                              self.scale, self.config)
        self._adopt(result)
        return result

    def _default_recompute(self, cycle: int, part_id: int) -> VectorStats:
        group = self.plan.group(part_id)
        return evaluate_vector(group.samples, group.device, self._state.weights)

    def commit_with_recovery(self) -> CycleResult:
        """Commit the cycle, backing off scale and retrying on overflow.

        Every failed attempt records an :class:`OverflowEvent`.  The offending
        parts are recomputed from their source samples (device retry) while all
        other staged contributions are reused.  The optimizer state is swapped
        only once, after the successful computation.
        """
        attempt = 0
        while True:
            attempt += 1
            try:
                result = commit_cycle(self._state, self.cycle,
                                      self._ordered_items(), self.scale,
                                      self.config)
            except CycleOverflow as overflow:
                self.events.append(OverflowEvent(
                    self.cycle, attempt, self.scale, overflow.offending))
                if attempt >= self.config.max_attempts:
                    raise
                next_scale = self.config.backed_off(self.scale)
                if next_scale >= self.scale:
                    raise
                self.scale = next_scale
                recompute = self._recompute or self._default_recompute
                for part_id in overflow.offending_parts:
                    self._stage[part_id] = recompute(self.cycle, part_id)
                self._refresh_staging_bytes()
                continue
            result = CycleResult(result.cycle, result.state, result.gradient,
                                 self.scale, attempt, tuple(self.events))
            self._adopt(result)
            return result

    def _adopt(self, result: CycleResult) -> None:
        self._result = result
        self._state = result.state
        self._committed_ids = self.plan.expected
        # The heavy contribution payloads are no longer needed once committed;
        # keep only the identity snapshot and the result.
        self._stage.clear()
        self._digests.clear()
        self.staged_object_bytes = 0
        self.staged_wire_bytes = 0


class MpTrainer:
    """Sequence of cumulative cycles with one visible optimizer state.

    Submission is thread-safe.  Cycles are driven in order by the experiment
    driver; each cycle owns its staging area and is released after commit, so
    the retained staging peak is bounded by one complete cycle's contributions.
    """

    def __init__(self, initial_state: VectorState, config: MpConfig,
                 plans: tuple[CyclePlan, ...],
                 recompute: RecomputeHook | None = None):
        if not plans:
            raise ValueError("at least one cycle plan is required")
        self.config = config
        self._state = initial_state
        self._scale = config.initial_scale
        self._plans: Mapping[int, CyclePlan] = {plan.cycle: plan for plan in plans}
        if len(self._plans) != len(plans):
            raise ValueError("cycle identities must be unique")
        self._recompute = recompute
        self._coordinators: dict[int, CycleCoordinator] = {}
        self._results: dict[int, CycleResult] = {}
        self._events: list[OverflowEvent] = []
        self._lock = Lock()
        self.peak_staged_object_bytes = 0
        self.peak_staged_wire_bytes = 0

    @property
    def state(self) -> VectorState:
        return self._state

    @property
    def visible_step(self) -> int:
        return self._state.step

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def events(self) -> tuple[OverflowEvent, ...]:
        return tuple(self._events)

    def plan(self, cycle: int) -> CyclePlan:
        return self._plans[cycle]

    def result(self, cycle: int) -> CycleResult | None:
        return self._results.get(cycle)

    def received_ids(self, cycle: int) -> tuple[int, ...]:
        coordinator = self._coordinators.get(cycle)
        return coordinator.received_ids() if coordinator is not None else ()

    def submit(self, contribution: MpContribution) -> CycleResult | None:
        with self._lock:
            plan = self._plans.get(contribution.cycle)
            if plan is None:
                raise ValueError("contribution belongs to an unknown cycle")
            if contribution.cycle in self._results:
                raise ValueError("cycle already committed")
            coordinator = self._coordinators.get(contribution.cycle)
            if coordinator is None:
                coordinator = CycleCoordinator(
                    plan, self._state, self.config, self._scale, self._recompute)
                self._coordinators[contribution.cycle] = coordinator
            coordinator.submit(contribution)
            self._remember_peak(coordinator)
            if not coordinator.is_complete:
                return None
            result = coordinator.commit_with_recovery()
            self._remember_peak(coordinator)
            self._events.extend(coordinator.events)
            self._results[contribution.cycle] = result
            self._state = result.state
            self._scale = result.scale
            return result

    def _remember_peak(self, coordinator: CycleCoordinator) -> None:
        self.peak_staged_object_bytes = max(
            self.peak_staged_object_bytes,
            coordinator.peak_staged_object_bytes)
        self.peak_staged_wire_bytes = max(
            self.peak_staged_wire_bytes,
            coordinator.peak_staged_wire_bytes)

    def verdict_signature(self) -> tuple[tuple, ...]:
        """Order-independent overflow verdict for the whole run."""
        return tuple(
            (event.cycle, event.attempt, event.scale, event.offending_parts,
             tuple((part_id, dim)
                   for part_id, dims in event.offending
                   for dim in dims))
            for event in self._events)
