"""Tests for the one shared WSUA evidence measure."""
import unittest
from itertools import product
from math import exp, isclose, log

from foundation.v2.wsua.joint_operator import (
    FactorQuery,
    HistorySignal,
    QueryScope,
    RecordVersion,
    RetentionChoice,
    ScoreWeights,
    SharedCell,
    SourceHandle,
    SourceReadWitness,
    UnifiedLossTerms,
    cell_eligible,
    cmt_pole_logit,
    facpa_score,
    retention_feasible,
    retention_utility,
    total_retention_utility,
    optimal_retention_choice,
    shared_posterior_read,
    two_hop_shared_read,
    two_hop_mixture_value_map,
    scalar_softmax_read,
    verify_source_payload_digest,
    unified_objective,
    source_handle_valid,
    source_reference_allowed,
    shared_cell_base_logit,
)


class SharedOperatorTests(unittest.TestCase):
    def setUp(self):
        self.query = FactorQuery(
            content=(1.0, 0.0),
            entity=(0.0, 1.0),
            relation=(1.0, 0.0),
        )
        self.scope = QueryScope(
            source_id=7, version_id=3, valid_time=25, as_of=30,
            query_position=108, exact_only=False
        )
        self.weights = ScoreWeights(
            entity=0.5, relation=0.25, priority=0.1, usage=0.2,
            novelty=0.3, interference=0.4, retention=0.5
        )
        self.cell = SharedCell(
            key_mean=(0.6, 0.2),
            key_contrast=(0.1, -0.05),
            entity_key=(0.3, 0.7),
            relation_key=(0.8, 0.1),
            value_mean=(2.0, -1.0),
            value_contrast=(0.5, 0.25),
            mass=8.0,
            lifecycle=RecordVersion(7, 3, 10, 40, 12),
            handle=SourceHandle(7, 3, 12345, 2, 100, 108, 15, True),
        )
        self.history = HistorySignal(0.2, 0.4, 0.8, 0.1, 0.3)

    def test_facpa_factor_product_is_same_joint_logit(self):
        lhs = exp(facpa_score(self.query, self.cell))
        rhs = (
            exp(sum(a * b for a, b in zip(self.query.entity, self.cell.entity_key)))
            * exp(sum(a * b for a, b in zip(self.query.relation, self.cell.relation_key)))
        )
        self.assertTrue(isclose(lhs, rhs, rel_tol=1e-13))

    def test_cmt_pair_partition_collapses_to_log_cosh(self):
        base = shared_cell_base_logit(
            self.weights, self.query, self.cell, self.history
        )
        contrast = sum(a * b for a, b in zip(
            self.query.content, self.cell.key_contrast
        ))
        direct = log(
            exp(cmt_pole_logit(
                self.weights, self.query, self.cell, self.history, True
            ))
            + exp(cmt_pole_logit(
                self.weights, self.query, self.cell, self.history, False
            ))
        )
        collapsed = log(self.cell.mass) + base + log(
            (exp(contrast) + exp(-contrast)) / 2.0
        )
        self.assertTrue(isclose(direct, collapsed, rel_tol=1e-13, abs_tol=1e-13))

    def test_lrc_source_handle_is_bitemporal_and_versioned(self):
        self.assertTrue(cell_eligible(self.scope, self.cell))
        wrong_source = SharedCell(
            **{**self.cell.__dict__,
               "handle": SourceHandle(8, 3, 12345, 2, 100, 108, 15, True)}
        )
        self.assertFalse(cell_eligible(self.scope, wrong_source))
        future_handle = SharedCell(
            **{**self.cell.__dict__,
               "handle": SourceHandle(7, 3, 12345, 2, 100, 108, 31, True)}
        )
        self.assertFalse(cell_eligible(self.scope, future_handle))
        stale_version = SharedCell(
            **{**self.cell.__dict__,
               "handle": SourceHandle(7, 2, 12345, 2, 100, 108, 15, True)}
        )
        self.assertFalse(cell_eligible(self.scope, stale_version))

    def test_exact_only_requires_a_verified_handle(self):
        no_handle = SharedCell(
            **{**self.cell.__dict__, "handle": None}
        )
        self.assertTrue(source_reference_allowed(self.scope, no_handle))
        exact_scope = QueryScope(7, 3, 25, 30, 108, exact_only=True)
        self.assertFalse(source_reference_allowed(exact_scope, no_handle))
        self.assertFalse(source_reference_allowed(exact_scope, self.cell))
        witness = SourceReadWitness(
            handle=self.cell.handle,
            observed_digest=12345,
            observed_tokenizer_revision=2,
            observed_start=100,
            observed_end=108,
            token_ids=tuple(range(100, 108)),
            key_payload=(0.9, 0.1),
            value_payload=(6.0, -2.0),
        )
        exact_cell = SharedCell(
            **{**self.cell.__dict__, "source_read": witness}
        )
        self.assertTrue(source_reference_allowed(exact_scope, exact_cell))
        self.assertTrue(source_handle_valid(
            self.cell.handle, self.cell.lifecycle, exact_scope.as_of,
            exact_scope.query_position
        ))
        future_scope = QueryScope(7, 3, 25, 30, 107, exact_only=True)
        self.assertFalse(source_reference_allowed(future_scope, exact_cell))

    def test_set_constraints_share_one_table_budget(self):
        occupied = (True, True, True, False)
        protected = (True, False, False, False)
        valid = RetentionChoice((True, True, False, False))
        invalid_budget = RetentionChoice((True, True, True, False))
        invalid_protection = RetentionChoice((False, True, False, False))
        self.assertTrue(retention_feasible(occupied, protected, valid, 2))
        self.assertFalse(retention_feasible(occupied, protected, invalid_budget, 2))
        self.assertFalse(retention_feasible(occupied, protected, invalid_protection, 2))

    def test_one_shared_normalizer_includes_synapse_and_record_poles(self):
        read, posterior = shared_posterior_read(
            query=self.query,
            weights=self.weights,
            synaptic_score=0.0,
            synaptic_value=(0.0, 0.0),
            cells=(self.cell,),
            histories=(self.history,),
            occupied=(True,),
            scope=self.scope,
            retention=RetentionChoice((True,)),
        )
        self.assertEqual(set(posterior), {
            ("synaptic", None, None),
            ("record", 0, False),
            ("record", 0, True),
        })
        self.assertTrue(isclose(sum(posterior.values()), 1.0, abs_tol=1e-14))
        expected = tuple(
            posterior[("record", 0, False)] * (a - b)
            + posterior[("record", 0, True)] * (a + b)
            for a, b in zip(self.cell.value_mean, self.cell.value_contrast)
        )
        self.assertTrue(all(isclose(x, y, rel_tol=1e-13) for x, y in zip(read, expected)))

    def test_set_and_lrc_remove_candidates_before_same_partition(self):
        denied = SharedCell(
            **{**self.cell.__dict__,
               "handle": SourceHandle(99, 3, 12345, 2, 100, 108, 15, True)}
        )
        read, posterior = shared_posterior_read(
            query=self.query,
            weights=self.weights,
            synaptic_score=0.0,
            synaptic_value=(1.0, 2.0),
            cells=(self.cell, denied),
            histories=(self.history, self.history),
            occupied=(True, True),
            scope=self.scope,
            retention=RetentionChoice((True, True)),
        )
        self.assertFalse(any(key[1] == 1 for key in posterior if key[0] == "record"))
        self.assertAlmostEqual(sum(posterior.values()), 1.0)

    def test_all_rows_can_be_rejected_without_losing_normalization(self):
        read, posterior = shared_posterior_read(
            query=self.query,
            weights=self.weights,
            synaptic_score=0.0,
            synaptic_value=(3.0, -2.0),
            cells=(self.cell,),
            histories=(self.history,),
            occupied=(False,),
            scope=self.scope,
            retention=RetentionChoice((False,)),
        )
        self.assertEqual(read, (3.0, -2.0))
        self.assertEqual(posterior, {("synaptic", None, None): 1.0})


    def test_lrc_source_read_rejects_wrong_token_span_length(self):
        witness = SourceReadWitness(
            handle=self.cell.handle,
            observed_digest=12345,
            observed_tokenizer_revision=2,
            observed_start=100,
            observed_end=108,
            token_ids=(1, 2, 3),
            key_payload=(0.9, 0.1),
            value_payload=(6.0, -2.0),
        )
        exact_cell = SharedCell(
            **{**self.cell.__dict__, "source_read": witness}
        )
        exact_scope = QueryScope(7, 3, 25, 30, 108, exact_only=True)
        self.assertFalse(cell_eligible(exact_scope, exact_cell))

    def test_source_read_payload_becomes_the_same_record_cell_value(self):
        witness = SourceReadWitness(
            handle=self.cell.handle,
            observed_digest=12345,
            observed_tokenizer_revision=2,
            observed_start=100,
            observed_end=108,
            token_ids=tuple(range(100, 108)),
            key_payload=(0.9, 0.1),
            value_payload=(6.0, -2.0),
        )
        exact_cell = SharedCell(
            **{**self.cell.__dict__, "source_read": witness}
        )
        exact_scope = QueryScope(7, 3, 25, 30, 108, exact_only=True)
        read, posterior = shared_posterior_read(
            query=self.query,
            weights=self.weights,
            synaptic_score=-1.0,
            synaptic_value=(0.0, 0.0),
            cells=(exact_cell,),
            histories=(self.history,),
            occupied=(True,),
            scope=exact_scope,
            retention=RetentionChoice((True,)),
        )
        self.assertIn(("record", 0, True), posterior)
        self.assertTrue(isclose(sum(posterior.values()), 1.0))
        self.assertGreater(read[0], 0.0)

    def test_two_hops_mix_posteriors_over_the_same_support(self):
        first_read, first_posterior = shared_posterior_read(
            query=self.query,
            weights=self.weights,
            synaptic_score=0.0,
            synaptic_value=(0.0, 0.0),
            cells=(self.cell,),
            histories=(self.history,),
            occupied=(True,),
            scope=self.scope,
            retention=RetentionChoice((True,)),
        )
        refined = FactorQuery(
            content=(0.25, 0.75),
            entity=(0.6, 0.4),
            relation=(0.2, 0.8),
        )
        second_read, second_posterior = shared_posterior_read(
            query=refined,
            weights=self.weights,
            synaptic_score=0.3,
            synaptic_value=(0.5, -0.5),
            cells=(self.cell,),
            histories=(self.history,),
            occupied=(True,),
            scope=self.scope,
            retention=RetentionChoice((True,)),
        )
        for gate in (0.0, 0.25, 0.5, 1.0):
            read, posterior = two_hop_shared_read(
                first_read, first_posterior,
                second_read, second_posterior, gate
            )
            self.assertEqual(set(posterior), set(first_posterior))
            self.assertAlmostEqual(sum(posterior.values()), 1.0)
            expected_read = tuple(
                (1.0 - gate) * a + gate * b
                for a, b in zip(first_read, second_read)
            )
            self.assertTrue(all(
                isclose(a, b, rel_tol=1e-13, abs_tol=1e-13)
                for a, b in zip(read, expected_read)
            ))
            for atom in posterior:
                expected_p = (
                    (1.0 - gate) * first_posterior[atom]
                    + gate * second_posterior[atom]
                )
                self.assertTrue(isclose(posterior[atom], expected_p, abs_tol=1e-14))

    def test_two_hop_mixed_value_map_recovers_mixed_read_expectation(self):
        atoms = (
            ("synaptic", None, None),
            ("record", 0, True),
            ("zero", 1, False),
        )
        first_posterior = {atoms[0]: 0.7, atoms[1]: 0.3, atoms[2]: 0.0}
        second_posterior = {atoms[0]: 0.2, atoms[1]: 0.8, atoms[2]: 0.0}
        first_values = {
            atoms[0]: (0.0, 2.0),
            atoms[1]: (3.0, -2.0),
            atoms[2]: (100.0, 100.0),
        }
        second_values = {
            atoms[0]: (1.0, -1.0),
            atoms[1]: (4.0, 5.0),
            atoms[2]: (200.0, 200.0),
        }
        gate = 0.4
        first_read = tuple(
            sum(first_posterior[a] * first_values[a][j] for a in atoms)
            for j in range(2)
        )
        second_read = tuple(
            sum(second_posterior[a] * second_values[a][j] for a in atoms)
            for j in range(2)
        )
        expected_read, expected_posterior = two_hop_shared_read(
            first_read, first_posterior, second_read, second_posterior, gate
        )
        posterior, values = two_hop_mixture_value_map(
            first_posterior, first_values, second_posterior, second_values, gate
        )
        self.assertEqual(posterior, expected_posterior)
        recovered_read = tuple(
            sum(posterior[a] * values[a][j] for a in atoms)
            for j in range(2)
        )
        for actual, expected in zip(recovered_read, expected_read):
            self.assertTrue(isclose(actual, expected, rel_tol=1e-13, abs_tol=1e-13))
        self.assertEqual(values[atoms[2]], (0.0, 0.0))

    def test_two_hop_rejects_different_supports_and_unbounded_gate(self):
        first_read, first_posterior = shared_posterior_read(
            query=self.query, weights=self.weights,
            synaptic_score=0.0, synaptic_value=(0.0, 0.0),
            cells=(self.cell,), histories=(self.history,), occupied=(True,),
            scope=self.scope, retention=RetentionChoice((True,))
        )
        with self.assertRaises(ValueError):
            two_hop_shared_read(
                first_read, first_posterior,
                first_read, {("synaptic", None, None): 1.0}, 0.5
            )
        with self.assertRaises(ValueError):
            two_hop_shared_read(
                first_read, first_posterior,
                first_read, first_posterior, 1.1
            )


    def test_equal_first_two_moments_do_not_imply_equal_query_reads(self):
        # Distribution A: {-1, 0, +1}, each with mass 1/3.
        keys_a = (-1.0, 0.0, 1.0)
        mass_a = (1 / 3, 1 / 3, 1 / 3)
        # Distribution B: {-2, 0, +2}, masses {1/12, 5/6, 1/12}.
        keys_b = (-2.0, 0.0, 2.0)
        mass_b = (1 / 12, 5 / 6, 1 / 12)
        mean_a = sum(k * w for k, w in zip(keys_a, mass_a))
        mean_b = sum(k * w for k, w in zip(keys_b, mass_b))
        second_a = sum(k * k * w for k, w in zip(keys_a, mass_a))
        second_b = sum(k * k * w for k, w in zip(keys_b, mass_b))
        self.assertEqual(mean_a, mean_b)
        self.assertEqual(second_a, second_b)
        read_a = scalar_softmax_read(keys_a, keys_a, mass_a, query=1.0)
        read_b = scalar_softmax_read(keys_b, keys_b, mass_b, query=1.0)
        self.assertGreater(abs(read_a - read_b), 0.05)

    def test_source_payload_sha256_verification_detects_mutation(self):
        payload = b"source version 4: verified interval bytes"
        digest = __import__("hashlib").sha256(payload).hexdigest()
        self.assertTrue(verify_source_payload_digest(payload, digest))
        self.assertFalse(verify_source_payload_digest(payload + b"!", digest))
        with self.assertRaises(ValueError):
            verify_source_payload_digest(payload, "not-a-digest")

    def test_set_estimated_utility_regret_is_bounded_by_two_budget_eps(self):
        occupied = (True, True, True, True, True)
        protected = (True, False, False, False, False)
        budget = 3
        epsilon = 0.075
        cases = (
            ((1.0, 0.9, 0.6, 0.3, 0.1), (0.95, 0.95, 0.55, 0.35, 0.15)),
            ((1.0, -0.2, 0.7, 0.6, 0.05), (0.95, -0.15, 0.75, 0.55, 0.0)),
            ((0.8, 0.7, 0.6, 0.5, 0.4), (0.75, 0.75, 0.55, 0.55, 0.35)),
        )
        for true_scores, estimated_scores in cases:
            self.assertTrue(all(
                abs(a - b) <= epsilon
                for a, b in zip(true_scores, estimated_scores)
            ))
            chosen = optimal_retention_choice(
                occupied, protected, estimated_scores, budget
            )
            actual_optimum = optimal_retention_choice(
                occupied, protected, true_scores, budget
            )
            chosen_utility = total_retention_utility(true_scores, chosen.keep)
            optimal_utility = total_retention_utility(
                true_scores, actual_optimum.keep
            )
            self.assertLessEqual(
                optimal_utility - chosen_utility, 2 * budget * epsilon + 1e-12
            )

    def test_one_training_objective_combines_all_memory_supervision(self):
        terms = UnifiedLossTerms(
            token_cross_entropy=1.25,
            exact_counterfactual=0.8,
            source_counterfactual=0.4,
        )
        expected = 1.25 + 0.03 * 0.8 + 0.03 * 0.4
        self.assertTrue(isclose(unified_objective(terms), expected, abs_tol=1e-14))
        self.assertGreaterEqual(unified_objective(terms), terms.token_cross_entropy)



    def test_set_optimizer_is_optimal_against_all_feasible_subsets(self):
        occupied = (True, True, True, True, False)
        protected = (True, False, False, False, False)
        scores = (0.25, 2.0, -1.0, 1.0, 100.0)
        budget = 3
        choice = optimal_retention_choice(occupied, protected, scores, budget)
        self.assertTrue(retention_feasible(occupied, protected, choice, budget))
        selected_utility = total_retention_utility(scores, choice.keep)
        feasible_utilities = []
        for candidate in product((False, True), repeat=len(scores)):
            candidate_choice = RetentionChoice(tuple(candidate))
            if retention_feasible(occupied, protected, candidate_choice, budget):
                feasible_utilities.append(total_retention_utility(scores, candidate))
        self.assertEqual(selected_utility, max(feasible_utilities))
        self.assertEqual(choice.keep, (True, True, False, True, False))

    def test_set_optimizer_rejects_protected_overflow_and_empty_protection(self):
        with self.assertRaises(ValueError):
            optimal_retention_choice(
                (True, True, True), (True, True, False), (1.0, 2.0, 3.0), 1
            )
        with self.assertRaises(ValueError):
            optimal_retention_choice(
                (True, False), (False, True), (1.0, 2.0), 1
            )

    def test_set_utility_is_the_same_collapsed_cmt_facpa_row_score(self):
        utility = retention_utility(
            self.weights, self.query, self.cell, self.history
        )
        base = shared_cell_base_logit(
            self.weights, self.query, self.cell, self.history
        )
        contrast = sum(
            a * b for a, b in zip(self.query.content, self.cell.key_contrast)
        )
        collapsed = log(self.cell.mass) + base + log(
            (exp(contrast) + exp(-contrast)) / 2.0
        )
        self.assertTrue(isclose(utility, collapsed, rel_tol=1e-13, abs_tol=1e-13))


if __name__ == "__main__":
    unittest.main()
