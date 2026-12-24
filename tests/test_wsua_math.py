"""Exact and property-style tests for PNDS.WSUAUnified reference kernels."""
from fractions import Fraction as F
import random
import unittest
from math import isclose

from foundation.v2.wsua.wsua_math import (
    RecordVersion,
    bounded_record_table,
    decay_then_erase,
    diagonal_decay,
    dot,
    matrix_frobenius_sq,
    left_diagonal_decay,
    left_rank_one_erase,
    synaptic_precondition,
    unified_synaptic_operator,
    synaptic_write_by_mix,
    unified_synaptic_operator_with_mix,
    merged_covariance,
    merged_mean,
    merged_variance,
    rank_one_erase,
    record_visible,
    residual_write,
    synaptic_read,
    two_pole_log_partition,
    two_pole_log_partition_collapsed,
    two_pole_value,
    two_pole_value_collapsed,
)


class ResidualWriteTests(unittest.TestCase):
    def test_address_error_is_scaled_exactly(self):
        matrix = (
            (F(1, 3), F(1, 5)),
            (F(2, 7), F(-1, 4)),
        )
        address = (F(3, 5), F(4, 5))
        target = (F(2, 3), F(-3, 7))
        gain = F(2, 5)
        before = synaptic_read(matrix, address)
        after = synaptic_read(residual_write(matrix, address, target, gain), address)
        norm_sq = dot(address, address)
        for j in range(len(target)):
            self.assertEqual(
                target[j] - after[j],
                (1 - gain * norm_sq) * (target[j] - before[j]),
            )

    def test_unit_address_and_unit_gain_exactly_recovers_target(self):
        matrix = ((F(2, 3), F(1, 5)), (F(-1, 7), F(3, 8)))
        address = (F(3, 5), F(4, 5))
        target = (F(7, 9), F(-2, 3))
        updated = residual_write(matrix, address, target, F(1))
        self.assertEqual(dot(address, address), 1)
        self.assertEqual(synaptic_read(updated, address), target)

    def test_orthogonal_query_is_unchanged(self):
        matrix = ((F(1, 2), F(1, 7)), (F(2, 5), F(3, 8)))
        address = (F(3, 5), F(4, 5))
        orthogonal = (F(4, 5), F(-3, 5))
        target = (F(5, 6), F(-1, 3))
        self.assertEqual(dot(orthogonal, address), 0)
        before = synaptic_read(matrix, orthogonal)
        after = synaptic_read(
            residual_write(matrix, address, target, F(3, 7)), orthogonal
        )
        self.assertEqual(after, before)

    def test_zero_gain_is_identity(self):
        matrix = ((F(1, 2), F(1, 3)), (F(3, 4), F(2, 5)))
        address = (F(1), F(0))
        target = (F(9), F(-4))
        self.assertEqual(residual_write(matrix, address, target, F(0)), matrix)

    def test_seeded_fractional_error_contract(self):
        rng = random.Random(70123)
        for _ in range(80):
            address = (F(rng.randint(-4, 4), 5), F(rng.randint(-4, 4), 5))
            norm_sq = dot(address, address)
            if norm_sq == 0 or norm_sq > 1:
                continue
            gain = F(rng.randint(0, 10), 10)
            if gain * norm_sq > 1:
                continue
            matrix = tuple(
                tuple(F(rng.randint(-8, 8), 7) for _ in range(3))
                for _ in range(2)
            )
            target = tuple(F(rng.randint(-8, 8), 7) for _ in range(3))
            before = synaptic_read(matrix, address)
            after = synaptic_read(residual_write(matrix, address, target, gain), address)
            for old, new, wanted in zip(before, after, target):
                self.assertLessEqual(abs(wanted - new), abs(wanted - old))


class EraseAndDecayTests(unittest.TestCase):
    def test_rank_one_energy_identity_and_nonexpansion(self):
        direction = (F(3, 5), F(4, 5))
        state = (F(7, 3), F(-2, 5))
        gain = F(2, 3)
        erased = rank_one_erase(direction, state, gain)
        projection = dot(direction, state)
        self.assertEqual(
            dot(erased, erased),
            dot(state, state)
            - gain * (2 - gain * dot(direction, direction)) * projection**2,
        )
        self.assertLessEqual(dot(erased, erased), dot(state, state))

    def test_zero_erase_gain_is_identity(self):
        direction = (F(1), F(0))
        state = (F(2, 7), F(9, 4))
        self.assertEqual(rank_one_erase(direction, state, F(0)), state)

    def test_diagonal_decay_energy_bound(self):
        decay = (F(1, 2), F(3, 4), F(2, 5))
        state = (F(7, 3), F(-2, 5), F(11, 8))
        rho = F(3, 4)
        lhs = dot(diagonal_decay(decay, state), diagonal_decay(decay, state))
        rhs = rho**2 * dot(state, state)
        self.assertLessEqual(lhs, rhs)

    def test_decay_then_erase_matches_composition(self):
        decay = (F(1, 2), F(3, 4))
        direction = (F(3, 5), F(4, 5))
        state = (F(7, 3), F(-2, 5))
        gain = F(1, 2)
        expected = rank_one_erase(direction, diagonal_decay(decay, state), gain)
        self.assertEqual(decay_then_erase(decay, direction, state, gain), expected)


class MomentMergeTests(unittest.TestCase):
    def test_merge_preserves_raw_second_moment(self):
        a, b = F(2, 5), F(3, 5)
        ml, mr, vl, vr = F(2, 3), F(-4, 7), F(1, 8), F(5, 9)
        mean = merged_mean(a, b, ml, mr)
        variance = merged_variance(a, b, ml, mr, vl, vr)
        self.assertEqual(
            variance + mean**2,
            a * (vl + ml**2) + b * (vr + mr**2),
        )

    def test_merge_preserves_raw_cross_moment(self):
        a, b = F(1, 4), F(3, 4)
        kl, kr, vl, vr = F(2, 3), F(-1, 5), F(7, 8), F(3, 7)
        cl, cr = F(1, 9), F(-2, 11)
        mean_k = merged_mean(a, b, kl, kr)
        mean_v = merged_mean(a, b, vl, vr)
        covariance = merged_covariance(a, b, kl, kr, vl, vr, cl, cr)
        self.assertEqual(
            covariance + mean_k * mean_v,
            a * (cl + kl * vl) + b * (cr + kr * vr),
        )

    def test_two_pole_proxy(self):
        mean, contrast = F(7, 9), F(2, 5)
        self.assertEqual(
            merged_mean(F(1, 2), F(1, 2), mean - contrast, mean + contrast),
            mean,
        )
        self.assertEqual(
            merged_variance(
                F(1, 2), F(1, 2), mean - contrast, mean + contrast, F(0), F(0)
            ),
            contrast**2,
        )


class CMTTwoPoleCollapseTests(unittest.TestCase):
    def test_log_partition_collapse(self):
        for n in (0.25, 1.0, 3.5, 128.0):
            for a in (-4.0, -0.5, 0.0, 1.25, 5.0):
                for b in (-3.0, -1.0, 0.0, 0.75, 2.5):
                    self.assertTrue(
                        isclose(
                            two_pole_log_partition(n, a, b),
                            two_pole_log_partition_collapsed(n, a, b),
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                    )

    def test_value_collapse(self):
        for a in (-2.0, 0.0, 1.5):
            for b in (-3.0, -0.25, 0.0, 1.25, 4.0):
                for mean, contrast in ((2.0, 0.5), (-1.0, 3.0), (0.0, 0.0)):
                    self.assertTrue(
                        isclose(
                            two_pole_value(a, b, mean, contrast),
                            two_pole_value_collapsed(a, b, mean, contrast),
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                    )

    def test_rejects_nonpositive_mass(self):
        with self.assertRaises(ValueError):
            two_pole_log_partition(0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            two_pole_log_partition_collapsed(-1.0, 0.0, 0.0)


class RecordContractTests(unittest.TestCase):
    def setUp(self):
        self.record = RecordVersion(
            source_id=12,
            version_id=4,
            valid_from=100,
            valid_until=200,
            known_at=130,
        )

    def test_visible_at_matching_identity_and_times(self):
        self.assertTrue(record_visible(self.record, 12, 4, 150, 130))

    def test_rejects_wrong_source_or_version(self):
        self.assertFalse(record_visible(self.record, 11, 4, 150, 150))
        self.assertFalse(record_visible(self.record, 12, 3, 150, 150))

    def test_rejects_invalid_world_time(self):
        self.assertFalse(record_visible(self.record, 12, 4, 99, 150))
        self.assertFalse(record_visible(self.record, 12, 4, 200, 150))

    def test_rejects_not_yet_known_record(self):
        self.assertFalse(record_visible(self.record, 12, 4, 150, 129))

    def test_fixed_slot_budget(self):
        table = bounded_record_table((self.record, None), slot_budget=2)
        self.assertEqual(len(table), 2)
        with self.assertRaises(ValueError):
            bounded_record_table((self.record, None, None), slot_budget=2)


class UnifiedMatrixOperatorTests(unittest.TestCase):
    def test_matrix_precondition_frobenius_bound(self):
        matrix = (
            (F(2, 3), F(1, 5), F(-1, 7)),
            (F(1, 4), F(-3, 8), F(2, 9)),
        )
        decay = (F(1, 2), F(3, 4))
        erase = (F(3, 5), F(4, 5))
        rho = F(3, 4)
        beta = F(2, 3)
        preconditioned = synaptic_precondition(decay, erase, matrix, beta)
        self.assertLessEqual(
            matrix_frobenius_sq(preconditioned),
            rho**2 * matrix_frobenius_sq(matrix),
        )

    def test_unified_operator_equals_ordered_three_stage_execution(self):
        matrix = (
            (F(2, 3), F(1, 5)),
            (F(-1, 7), F(3, 8)),
        )
        decay = (F(1, 2), F(3, 4))
        erase = (F(3, 5), F(4, 5))
        address = (F(4, 5), F(-3, 5))
        target = (F(7, 9), F(-2, 3))
        beta, eta = F(1, 2), F(2, 5)
        preconditioned = synaptic_precondition(decay, erase, matrix, beta)
        expected = residual_write(preconditioned, address, target, eta)
        actual = unified_synaptic_operator(
            decay, erase, address, matrix, beta, eta, target
        )
        self.assertEqual(actual, expected)

    def test_combined_operator_preserves_its_address_error_identity(self):
        matrix = (
            (F(2, 3), F(1, 5)),
            (F(-1, 7), F(3, 8)),
        )
        decay = (F(1, 2), F(3, 4))
        erase = (F(3, 5), F(4, 5))
        address = (F(4, 5), F(-3, 5))
        target = (F(7, 9), F(-2, 3))
        beta, eta = F(1, 2), F(2, 5)
        preconditioned = synaptic_precondition(decay, erase, matrix, beta)
        before = synaptic_read(preconditioned, address)
        after = synaptic_read(
            unified_synaptic_operator(
                decay, erase, address, matrix, beta, eta, target
            ),
            address,
        )
        factor = 1 - eta * dot(address, address)
        for old, new, wanted in zip(before, after, target):
            self.assertEqual(wanted - new, factor * (wanted - old))

    def test_continuous_synaptic_write_mix_has_exact_endpoints(self):
        matrix = (
            (F(2, 3), F(1, 5)),
            (F(-1, 7), F(3, 8)),
        )
        address = (F(3, 5), F(4, 5))
        target = (F(7, 9), F(-2, 3))
        gain = F(2, 5)

        additive = synaptic_write_by_mix(F(0), matrix, address, target, gain)
        expected_additive = tuple(
            tuple(
                matrix[i][j] + gain * address[i] * target[j]
                for j in range(2)
            )
            for i in range(2)
        )
        self.assertEqual(additive, expected_additive)

        residual = synaptic_write_by_mix(F(1), matrix, address, target, gain)
        self.assertEqual(residual, residual_write(matrix, address, target, gain))

        mix = F(2, 5)
        blended = synaptic_write_by_mix(mix, matrix, address, target, gain)
        expected_blend = tuple(
            tuple(
                (1 - mix) * additive[i][j] + mix * residual[i][j]
                for j in range(2)
            )
            for i in range(2)
        )
        self.assertEqual(blended, expected_blend)

    def test_continuous_write_mix_addressed_read_decomposition(self):
        matrix = (
            (F(1, 3), F(2, 5)),
            (F(-1, 7), F(4, 9)),
        )
        address = (F(3, 5), F(4, 5))
        target = (F(7, 8), F(-2, 3))
        gain = F(2, 7)
        mix = F(3, 5)
        before = synaptic_read(matrix, address)
        after = synaptic_read(
            synaptic_write_by_mix(mix, matrix, address, target, gain),
            address,
        )
        norm_sq = dot(address, address)
        for old, new, wanted in zip(before, after, target):
            self.assertEqual(
                new,
                (1 - gain * mix * norm_sq) * old
                + gain * norm_sq * wanted,
            )
            self.assertGreaterEqual(1 - gain * mix * norm_sq, 0)
            self.assertLessEqual(1 - gain * mix * norm_sq, 1)

    def test_intermediate_mix_fixed_point_is_scaled_target(self):
        address = (F(3, 5), F(4, 5))
        mix = F(3, 5)
        gain = F(2, 7)
        target = (F(7, 8), F(-2, 3))
        fixed_read = tuple(value / mix for value in target)
        matrix = tuple(
            tuple(address[i] * fixed_read[j] for j in range(2))
            for i in range(2)
        )

        self.assertEqual(synaptic_read(matrix, address), fixed_read)
        updated = synaptic_write_by_mix(mix, matrix, address, target, gain)
        self.assertEqual(synaptic_read(updated, address), fixed_read)
        self.assertEqual(
            tuple(mix * value for value in synaptic_read(updated, address)),
            target,
        )

    def test_mixed_write_interference_scales_with_address_overlap(self):
        matrix = (
            (F(1, 3), F(2, 5)),
            (F(-1, 7), F(4, 9)),
        )
        write_address = (F(3, 5), F(4, 5))
        query = (F(1), F(0))
        orthogonal_query = (F(4, 5), F(-3, 5))
        target = (F(7, 8), F(-2, 3))
        gain = F(2, 7)
        mix = F(3, 5)

        before_query = synaptic_read(matrix, query)
        before_write = synaptic_read(matrix, write_address)
        updated = synaptic_write_by_mix(
            mix, matrix, write_address, target, gain
        )
        after_query = synaptic_read(updated, query)
        overlap = dot(query, write_address)
        for old, new, wanted, previous in zip(
            before_query, after_query, target, before_write
        ):
            self.assertEqual(
                new - old,
                gain * overlap * (wanted - mix * previous),
            )

        self.assertEqual(dot(orthogonal_query, write_address), 0)
        self.assertEqual(
            synaptic_read(updated, orthogonal_query),
            synaptic_read(matrix, orthogonal_query),
        )

    def test_full_unified_synaptic_operator_uses_one_mix_parameter(self):
        matrix = (
            (F(2, 3), F(1, 5)),
            (F(-1, 7), F(3, 8)),
        )
        decay = (F(1, 2), F(3, 4))
        erase = (F(3, 5), F(4, 5))
        address = (F(4, 5), F(-3, 5))
        target = (F(7, 9), F(-2, 3))
        beta, eta = F(1, 2), F(2, 5)
        preconditioned = synaptic_precondition(decay, erase, matrix, beta)

        self.assertEqual(
            unified_synaptic_operator_with_mix(
                F(1), decay, erase, address, matrix, beta, eta, target
            ),
            unified_synaptic_operator(
                decay, erase, address, matrix, beta, eta, target
            ),
        )
        for mix in (F(0), F(2, 5), F(1)):
            self.assertEqual(
                unified_synaptic_operator_with_mix(
                    mix, decay, erase, address, matrix, beta, eta, target
                ),
                synaptic_write_by_mix(
                    mix, preconditioned, address, target, eta
                ),
            )

    def test_continuous_write_mix_rejects_out_of_range_coefficients(self):
        matrix = ((F(1), F(0)), (F(0), F(1)))
        address = (F(1), F(0))
        target = (F(2), F(3))
        with self.assertRaises(ValueError):
            synaptic_write_by_mix(F(-1, 10), matrix, address, target, F(1))
        with self.assertRaises(ValueError):
            synaptic_write_by_mix(F(11, 10), matrix, address, target, F(1))

    def test_left_matrix_operators_match_column_operators(self):
        matrix = (
            (F(2, 3), F(1, 5), F(-1, 7)),
            (F(1, 4), F(-3, 8), F(2, 9)),
        )
        decay = (F(1, 2), F(3, 4))
        erase = (F(3, 5), F(4, 5))
        beta = F(2, 3)
        after_decay = left_diagonal_decay(decay, matrix)
        after_erase = left_rank_one_erase(erase, after_decay, beta)
        for j in range(3):
            col = tuple(after_decay[i][j] for i in range(2))
            expected = rank_one_erase(erase, col, beta)
            actual = tuple(after_erase[i][j] for i in range(2))
            self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
