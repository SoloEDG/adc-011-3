"""Tests for mixed-precision atomic cycles, overflow recovery and order invariance.

These tests encode the task contract:

* an unrepresentable gradient rejects the whole cycle before params/momentum
  move; already-collected contributions stay staged and reusable;
* a retried cycle commits parameters and momentum together from one valid
  mixed-precision computation and matches the FP32 complete-batch reference;
* overflow placement (first non-empty contribution / tail cycle) and the
  verdict are invariant under device arrival order;
* the final visible step count is the number of committed cycles;
* extra staging peak never exceeds one complete cycle's contribution volume.
"""
import math
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor

from adc011.mixed_precision import (
    FP16_MAX,
    CycleCoordinator,
    CycleOverflow,
    MpConfig,
    MpContribution,
    MpTrainer,
    fp16_round,
    scaled_component_representable,
    stats_object_bytes,
    stats_wire_bytes,
)
from adc011.mp_experiment import (
    ORDER_MODES,
    PLACEMENT_FIRST,
    PLACEMENT_TAIL,
    arrival_permutation,
    build_scenario,
    run_matrix,
    run_order,
    time_recovery_vs_full,
)
from adc011.vector_training import VectorSample, VectorState, VectorStats, advance, evaluate


def _relative_error(left, right):
    scale = max((abs(value) for value in right), default=0.0)
    if scale == 0.0:
        return max(abs(a - b) for a, b in zip(left, right))
    return max(abs(a - b) for a, b in zip(left, right)) / scale


def _tiny_samples():
    return (
        VectorSample("x1", ((0.5, 1.0, 0.0, 0.25), (0.0, 0.5, 1.0, 0.0)),
                     (1.0, 2.0), (True, True)),
        VectorSample("x2", ((1.0, 0.0, 0.5, 0.0),), (0.5,), (True,)),
        VectorSample("x3", ((0.25, 0.25, 0.25, 0.25),), (0.0,), (False,)),
    )


class Fp16RepresentationTest(unittest.TestCase):
    def test_known_binary16_values_and_overflow_sentinel(self):
        self.assertEqual(fp16_round(1.0), 1.0)
        self.assertEqual(fp16_round(65504.0), FP16_MAX)
        self.assertEqual(fp16_round(0.1),
                         struct.unpack("e", struct.pack("e", 0.1))[0])
        self.assertTrue(math.isinf(fp16_round(70000.0)))
        self.assertTrue(math.isinf(fp16_round(-70000.0)))
        self.assertNotEqual(fp16_round(float("nan")), fp16_round(float("nan")))

    def test_loss_scale_gate_matches_fp16_range(self):
        # Spike gradient sum 32000: scale 4 -> 128000 overflows; scale 2 -> 64000 fits.
        self.assertFalse(scaled_component_representable(32000.0, 4.0))
        self.assertTrue(scaled_component_representable(32000.0, 2.0))
        self.assertTrue(scaled_component_representable(0.0, 1024.0))
        self.assertFalse(scaled_component_representable(1e300, 1.0))

    def test_rounding_error_is_within_binary16_epsilon(self):
        for value in (0.01, 0.1, 0.7, 3.3, 12.5, 100.0, 999.0, 12000.0):
            rounded = fp16_round(value)
            self.assertLessEqual(abs(rounded - value) / abs(value), 2.0 ** -10 + 1e-12)


class AtomicCommitTest(unittest.TestCase):
    def test_parameters_and_momentum_adopt_one_computation(self):
        samples = _tiny_samples()
        weights = (0.2, -0.1, 0.05, 0.0)
        velocity = (0.1, 0.0, -0.05, 0.2)
        state = VectorState(0, weights, velocity)
        config = MpConfig(learning_rate=0.01, momentum=0.8, initial_scale=1.0)
        parts = (
            (0, evaluate(samples[:2], 0, weights)),
            (1, evaluate(samples[2:], 1, weights)),
        )
        from adc011.mixed_precision import commit_cycle
        result = commit_cycle(state, 0, parts, 1.0, config)

        reference = advance(state, (evaluate(samples, 0, weights),), 0.01, 0.8)
        self.assertEqual(result.state.step, 1)
        # Both optimizer tensors derive from the single effective gradient.
        expected_velocity = tuple(0.8 * old + grad
                                  for old, grad in zip(velocity, result.gradient))
        expected_weights = tuple(w - 0.01 * v
                                 for w, v in zip(weights, expected_velocity))
        self.assertEqual(result.state.velocity, expected_velocity)
        self.assertEqual(result.state.weights, expected_weights)
        # Mixed-precision retry computation stays close to the FP32 reference.
        self.assertLess(_relative_error(result.state.weights, reference.weights), 2e-3)
        self.assertLess(_relative_error(result.state.velocity, reference.velocity), 5e-3)

    def test_overflow_raises_without_touching_state(self):
        from adc011.mixed_precision import commit_cycle
        state = VectorState(2, (0.1, 0.1), (0.0, 0.0))
        spike = VectorSample("spike", ((400.0, 0.0),), (0.0,), (True,))
        good = VectorSample("good", ((0.5, 0.5),), (1.0,), (True,))
        items = ((0, evaluate((good,), 0, state.weights)),
                 (1, evaluate((spike,), 1, state.weights)))
        with self.assertRaises(CycleOverflow) as caught:
            commit_cycle(state, 7, items, 4.0, MpConfig())
        overflow = caught.exception
        self.assertEqual(overflow.cycle, 7)
        self.assertEqual(overflow.offending_parts, (1,))
        self.assertIn(0, [dim for _part, dim in overflow.offending_dimensions])
        # Frozen state: step, weights and momentum are exactly the entry values.
        self.assertEqual(state.step, 2)
        self.assertEqual(state.weights, (0.1, 0.1))
        self.assertEqual(state.velocity, (0.0, 0.0))

    def test_dimension_and_identity_validation(self):
        from adc011.mixed_precision import commit_cycle
        state = VectorState(0, (0.1, 0.1), (0.0, 0.0))
        wrong_dim = VectorStats(0, ("a",), 1, 0.0, (1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            commit_cycle(state, 0, ((0, wrong_dim),), 1.0, MpConfig())
        sample = VectorSample("dup", ((1.0, 0.0),), (0.0,), (True,))
        stats = evaluate((sample,), 0, state.weights)
        with self.assertRaises(ValueError):
            commit_cycle(state, 0, ((0, stats), (1, stats)), 1.0, MpConfig())


class FailedCycleSemanticsTest(unittest.TestCase):
    """The direct answer to the 'what state are collected contributions in' question."""

    def _open_first_cycle(self):
        spec = build_scenario(PLACEMENT_FIRST, "test")
        plan = spec.plans[0]
        entry = spec.initial_state
        coordinator = CycleCoordinator(plan, entry, spec.config)
        contributions = {
            group.part_id: MpContribution(
                plan.cycle, group.part_id,
                evaluate(group.samples, group.device, entry.weights))
            for group in plan.groups
        }
        # Deliver in reverse canonical order so collection order is not plan order.
        for part_id in arrival_permutation(plan, "reverse"):
            coordinator.submit(contributions[part_id])
        return spec, plan, entry, coordinator, contributions

    def test_overflow_abort_retains_every_contribution_and_keeps_state(self):
        spec, plan, entry, coordinator, contributions = self._open_first_cycle()
        self.assertTrue(coordinator.is_complete)

        with self.assertRaises(CycleOverflow) as caught:
            coordinator.attempt_commit()
        overflow = caught.exception
        self.assertEqual(overflow.cycle, 0)
        # Part 0 is empty; the planted overflow is the first non-empty part (1).
        self.assertEqual(overflow.offending_parts, (spec.overflow_part,))
        self.assertEqual(overflow.scale, spec.config.initial_scale)

        # No commit happened: visible state is still the entry state object.
        self.assertIsNone(coordinator.result)
        self.assertIs(coordinator.state, entry)
        self.assertEqual(coordinator.state.step, 0)
        self.assertEqual(coordinator.state.weights, entry.weights)
        self.assertEqual(coordinator.state.velocity, entry.velocity)

        # All already-collected other contributions remain admitted and staged.
        self.assertEqual(coordinator.received_ids(), plan.expected)
        self.assertGreater(coordinator.staged_object_bytes, 0)
        self.assertGreater(coordinator.staged_wire_bytes, 0)

        # Same-content resend is idempotent; a conflicting resend is rejected.
        coordinator.submit(contributions[spec.overflow_part])
        self.assertEqual(coordinator.received_ids(), plan.expected)
        mutated = VectorStats(
            contributions[1].stats.device,
            contributions[1].stats.sample_keys,
            contributions[1].stats.tokens,
            contributions[1].stats.loss_sum,
            tuple(value * 2.0 for value in contributions[1].stats.gradient_sum))
        with self.assertRaises(ValueError):
            coordinator.submit(MpContribution(0, 1, mutated))

    def test_retry_backs_off_scale_and_commits_params_and_momentum_together(self):
        spec, plan, entry, coordinator, _contributions = self._open_first_cycle()
        with self.assertRaises(CycleOverflow):
            coordinator.attempt_commit()

        result = coordinator.commit_with_recovery()
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.scale, 2.0)  # 4.0 -> 2.0 single backoff
        self.assertEqual(result.state.step, 1)
        self.assertIs(coordinator.state, result.state)
        self.assertEqual(len(coordinator.events), 1)
        self.assertEqual(coordinator.events[0].scale, 4.0)
        self.assertEqual(coordinator.events[0].offending_parts, (1,))

        # After commit the heavy staging is released but identities remain visible.
        self.assertEqual(coordinator.received_ids(), plan.expected)
        self.assertEqual(coordinator.staged_object_bytes, 0)

        # Retry result checked against the FP32 complete-batch reference.
        all_samples = tuple(sample for group in plan.groups for sample in group.samples)
        reference = advance(entry, (evaluate(all_samples, 0, entry.weights),),
                            spec.config.learning_rate, spec.config.momentum)
        self.assertLess(max(abs(a - b) for a, b in
                            zip(result.state.weights, reference.weights)), 1e-3)
        self.assertLess(_relative_error(result.state.velocity, reference.velocity), 5e-3)

    def test_retry_exhaustion_keeps_cycle_uncommitted(self):
        spec = build_scenario(PLACEMENT_FIRST, "test")
        config = MpConfig(learning_rate=0.001, momentum=0.9,
                          initial_scale=4.0, max_attempts=1)
        plan = spec.plans[0]
        entry = spec.initial_state
        coordinator = CycleCoordinator(plan, entry, config)
        for group in plan.groups:
            coordinator.submit(MpContribution(
                plan.cycle, group.part_id,
                evaluate(group.samples, group.device, entry.weights)))
        with self.assertRaises(CycleOverflow):
            coordinator.commit_with_recovery()
        self.assertIsNone(coordinator.result)
        self.assertIs(coordinator.state, entry)
        self.assertEqual(coordinator.received_ids(), plan.expected)
        self.assertEqual(len(coordinator.events), 1)


class ArrivalOrderInvarianceTest(unittest.TestCase):
    def test_matrix_verdict_step_and_state_are_order_independent(self):
        for placement in (PLACEMENT_FIRST, PLACEMENT_TAIL):
            with self.subTest(placement=placement):
                report = run_matrix(placement, "test", modes=ORDER_MODES)
                self.assertTrue(report.ok, msg=list(report.invariants))
                spec = report.spec
                self.assertEqual(spec.overflow_cycle,
                                 0 if placement == PLACEMENT_FIRST else spec.cycles - 1)

                baseline = report.runs["forward"]
                baseline_verdict = baseline.trainer.verdict_signature()
                # The verdict names exactly the planted cycle and first non-empty part.
                self.assertEqual(baseline_verdict[0][0], spec.overflow_cycle)
                self.assertEqual(baseline_verdict[0][3], (spec.overflow_part,))

                for mode, invariant in report.invariants.items():
                    self.assertTrue(invariant["verdict_matches"], mode)
                    self.assertTrue(invariant["step_matches"], mode)
                    self.assertTrue(invariant["state_identical"], mode)
                    self.assertTrue(invariant["arrival_permutation"], mode)
                    self.assertTrue(invariant["memory_within_bound"], mode)
                    self.assertEqual(invariant["final_step"], spec.cycles)
                    self.assertLess(invariant["max_rel_weight_error"], 5e-3)
                    self.assertLess(invariant["max_rel_velocity_error"], 5e-3)

                # Exact bit-level state equality across every arrival order.
                for mode in ("reverse", "shuffle-seed-1", "shuffle-seed-2",
                             "shuffle-seed-3", "concurrent"):
                    run = report.runs[mode]
                    self.assertEqual(run.trainer.state.weights,
                                     baseline.trainer.state.weights)
                    self.assertEqual(run.trainer.state.velocity,
                                     baseline.trainer.state.velocity)
                    self.assertEqual(run.trainer.verdict_signature(),
                                     baseline_verdict)

                # Reverse mode really reverses each cycle's canonical order.
                reverse_run = report.runs["reverse"]
                for plan, seen in zip(spec.plans, reverse_run.arrival):
                    self.assertEqual(seen, tuple(reversed(plan.expected)))

                # The threaded mode recorded one genuine permutation per cycle.
                concurrent_run = report.runs["concurrent"]
                self.assertEqual(len(concurrent_run.arrival), spec.cycles)
                for plan, seen in zip(spec.plans, concurrent_run.arrival):
                    self.assertEqual(sorted(seen), sorted(plan.expected))

    def test_forward_run_matches_fp32_trajectory_per_cycle(self):
        for placement in (PLACEMENT_FIRST, PLACEMENT_TAIL):
            spec = build_scenario(placement, "test")
            run = run_order(spec, "forward")
            self.assertEqual(run.trainer.visible_step, spec.cycles)
            for error in run.per_cycle_error:
                self.assertLess(error["rel_weight"], 5e-3, placement)
                self.assertLess(error["rel_velocity"], 5e-3, placement)
            self.assertLess(run.max_rel_weight_error, 5e-3)
            self.assertLess(run.max_rel_velocity_error, 5e-3)

    def test_threaded_direct_submission_is_atomic_and_verdict_stable(self):
        spec = build_scenario(PLACEMENT_FIRST, "test")
        plan = spec.plans[0]
        trainer = MpTrainer(spec.initial_state, spec.config, spec.plans)
        contributions = [
            MpContribution(plan.cycle, group.part_id,
                           evaluate(group.samples, group.device,
                                    spec.initial_state.weights))
            for group in plan.groups
        ]
        with ThreadPoolExecutor(max_workers=len(contributions)) as pool:
            outcomes = [future.result() for future in
                        [pool.submit(trainer.submit, contribution)
                         for contribution in contributions]]
        committed = [outcome for outcome in outcomes if outcome is not None]
        self.assertEqual(len(committed), 1)
        self.assertIsNotNone(trainer.result(0))
        self.assertEqual(trainer.visible_step, 1)
        self.assertEqual(trainer.verdict_signature(),
                         ((0, 1, 4.0, (1,), ((1, 0),)),))
        with self.assertRaises(ValueError):
            trainer.submit(contributions[0])


class StagingBoundTest(unittest.TestCase):
    def test_staging_peak_is_bounded_by_one_complete_cycle(self):
        for placement in (PLACEMENT_FIRST, PLACEMENT_TAIL):
            spec = build_scenario(placement, "test")
            run = run_order(spec, "forward")
            # Trainer-level high-water never exceeds the largest cycle volume.
            self.assertLessEqual(run.trainer.peak_staged_object_bytes,
                                 run.bound_bytes)
            self.assertLessEqual(run.trainer.peak_staged_wire_bytes,
                                 run.bound_wire_bytes)
            # And the peak actually reaches the full-cycle volume (no hidden
            # accumulation across cycles or duplicate model snapshots).
            self.assertEqual(run.trainer.peak_staged_object_bytes, run.bound_bytes)
            self.assertEqual(run.trainer.peak_staged_wire_bytes, run.bound_wire_bytes)

            # Direct per-coordinator accounting for the overflow cycle.
            plan = spec.plans[spec.overflow_cycle]
            entry = run.entry_states[spec.overflow_cycle]
            coordinator = CycleCoordinator(plan, entry, spec.config)
            contributions = {
                group.part_id: MpContribution(
                    plan.cycle, group.part_id,
                    evaluate(group.samples, group.device, entry.weights))
                for group in plan.groups
            }
            volume_object = sum(stats_object_bytes(c.stats)
                                for c in contributions.values())
            volume_wire = sum(stats_wire_bytes(c.stats)
                              for c in contributions.values())
            for part_id in arrival_permutation(plan, "shuffle-seed-7"):
                coordinator.submit(contributions[part_id])
            self.assertLessEqual(coordinator.peak_staged_object_bytes, volume_object)
            self.assertLessEqual(coordinator.peak_staged_wire_bytes, volume_wire)
            coordinator.commit_with_recovery()
            self.assertLessEqual(coordinator.peak_staged_object_bytes, volume_object)
            self.assertLessEqual(coordinator.peak_staged_wire_bytes, volume_wire)

    def test_timing_helper_reports_recovery_and_full_recompute(self):
        spec = build_scenario(PLACEMENT_FIRST, "test")
        report = time_recovery_vs_full(spec, repeats=3)
        self.assertGreater(report["recovery_median_ms"], 0.0)
        self.assertGreater(report["full_fp32_recompute_median_ms"], 0.0)
        self.assertGreaterEqual(report["recovery_attempts"], 2)
        self.assertEqual(report["recomputed_parts"], 1)
        self.assertEqual(report["total_parts"], 4)
        self.assertIn("ratio_full_over_recovery", report)


if __name__ == "__main__":
    unittest.main()
