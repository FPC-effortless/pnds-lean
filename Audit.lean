import Mathlib

import PNDS.Softmax
import PNDS.PathVerification
import PNDS.Registration
import PNDS.Scaling
import PNDS.Statistics
import PNDS.Causal
import PNDS.UnifiedTACOSM
import PNDS.TACOSMVariantContracts
import PNDS.WSUAUnified

/- Axiom audit. CI fails if any proof in the PNDS tree depends on an admitted
   goal, and prints the axioms of each top-level theorem so that hidden
   assumptions are visible. -/

#check @PNDS.Softmax.distractorShare_le
#check @PNDS.Softmax.distractorShare_le_one
#check @PNDS.PathVerification.V_P_antitone
#check @PNDS.PathVerification.V_P_tendsto_zero
#check @PNDS.Registration.Register_iff_allGates
#check @PNDS.Registration.bayes_inversion
#check @PNDS.Scaling.distractors_in_topK_eq_recall
#check @PNDS.Scaling.distractors_in_topK_eq
#check @PNDS.Scaling.distractors_in_topK_le_of_recall
#check @PNDS.Scaling.distractors_in_topK_ge_of_missed
#check @PNDS.Scaling.recall_one_iff
#check @PNDS.Scaling.distractors_in_topK_eq_iff_recall_one
#check @PNDS.Statistics.three_seeds_cannot_reach_0p05
#check @PNDS.Statistics.six_seeds_reach_0p05
#check @PNDS.Statistics.minP_oneSided_antitone
#check @PNDS.Statistics.minP_twoSided_antitone

#print axioms PNDS.Softmax.distractorShare_le
#print axioms PNDS.Softmax.distractorShare_le_one
#print axioms PNDS.PathVerification.V_P_antitone
#print axioms PNDS.PathVerification.V_P_tendsto_zero
#print axioms PNDS.Registration.Register_iff_allGates
#print axioms PNDS.Registration.bayes_inversion
#print axioms PNDS.Scaling.distractors_in_topK_eq_recall
#print axioms PNDS.Scaling.distractors_in_topK_eq
#print axioms PNDS.Scaling.distractors_in_topK_le_of_recall
#print axioms PNDS.Scaling.distractors_in_topK_ge_of_missed
#print axioms PNDS.Scaling.recall_one_iff
#print axioms PNDS.Scaling.distractors_in_topK_eq_iff_recall_one
#print axioms PNDS.Statistics.three_seeds_cannot_reach_0p05
#print axioms PNDS.Statistics.six_seeds_reach_0p05
#print axioms PNDS.Statistics.minP_oneSided_antitone
#print axioms PNDS.Statistics.minP_twoSided_antitone

/-! New PNDS foundation v1 operator contracts: explicit kernel axiom audit. -/
#check @PNDS.UnifiedTACOSM.gated_interval
#check @PNDS.UnifiedTACOSM.gated_error
#check @PNDS.UnifiedTACOSM.run_compose
#check @PNDS.UnifiedTACOSM.compose_assoc
#check @PNDS.UnifiedTACOSM.source_end_mass_normalized
#check @PNDS.UnifiedTACOSM.source_end_mass_nonnegative
#check @PNDS.UnifiedTACOSM.quadratic_zero
#check @PNDS.UnifiedTACOSM.synthetic_not_real_qualification
#check @PNDS.UnifiedTACOSM.development_not_independent_qualification
#print axioms PNDS.UnifiedTACOSM.gated_interval
#print axioms PNDS.UnifiedTACOSM.gated_error
#print axioms PNDS.UnifiedTACOSM.run_compose
#print axioms PNDS.UnifiedTACOSM.compose_assoc
#print axioms PNDS.UnifiedTACOSM.source_end_mass_normalized
#print axioms PNDS.UnifiedTACOSM.source_end_mass_nonnegative
#print axioms PNDS.UnifiedTACOSM.quadratic_zero
#print axioms PNDS.UnifiedTACOSM.synthetic_not_real_qualification
#print axioms PNDS.UnifiedTACOSM.development_not_independent_qualification

/-! Per-variant dual-formulation exact-real and indexing checks; source parity OPEN. -/
#check @PNDS.VariantContracts.indexed_count
#check @PNDS.VariantContracts.translatedCDF_at_median
#check @PNDS.VariantContracts.bitemporal_known_after_record_start
#check @PNDS.VariantContracts.weightedWindow_zero
#check @PNDS.VariantContracts.edgeDiscrepancy_nonnegative
#print axioms PNDS.VariantContracts.indexed_count
#print axioms PNDS.VariantContracts.translatedCDF_at_median
#print axioms PNDS.VariantContracts.bitemporal_known_after_record_start
#print axioms PNDS.VariantContracts.weightedWindow_zero
#print axioms PNDS.VariantContracts.edgeDiscrepancy_nonnegative


/-! Unified WSUA exact-real operator contracts; full graph/source refinement remains OPEN. -/
#check @PNDS.WSUAUnified.synRead_residualWrite
#check @PNDS.WSUAUnified.residualWrite_error
#check @PNDS.WSUAUnified.residualWrite_exact_on_unit_address
#check @PNDS.WSUAUnified.residualWrite_preserves_orthogonal_query
#check @PNDS.WSUAUnified.residualWrite_error_contract
#check @PNDS.WSUAUnified.rankOneErase_energy
#check @PNDS.WSUAUnified.rankOneErase_nonexpansive
#check @PNDS.WSUAUnified.diagonalDecay_energy_bound
#check @PNDS.WSUAUnified.leftDiagonalDecay_frobenius_bound
#check @PNDS.WSUAUnified.leftRankOneErase_frobenius_nonexpansive
#check @PNDS.WSUAUnified.synapticPrecondition_frobenius_bound
#check @PNDS.WSUAUnified.residualWrite_postErase_additive
#check @PNDS.WSUAUnified.unifiedSynapticOperator_address_error
#check @PNDS.WSUAUnified.synapticWriteByMix_as_residualTarget
#check @PNDS.WSUAUnified.synapticWriteByMix_additive_endpoint
#check @PNDS.WSUAUnified.synapticWriteByMix_residual_endpoint
#check @PNDS.WSUAUnified.synRead_synapticWriteByMix
#check @PNDS.WSUAUnified.synapticWriteByMix_convex_endpoints
#check @PNDS.WSUAUnified.synapticWriteByMix_oldReadCoefficient_bounds
#check @PNDS.WSUAUnified.synapticWriteByMix_address_read
#check @PNDS.WSUAUnified.synapticPrecondition_frobenius_nonexpansive
#check @PNDS.WSUAUnified.unifiedSynapticOperatorWithMix
#check @PNDS.WSUAUnified.unifiedSynapticOperatorWithMix
#check @PNDS.WSUAUnified.decay_then_erase_energy_bound
#check @PNDS.WSUAUnified.merge_second_moment
#check @PNDS.WSUAUnified.merge_mixed_moment
#check @PNDS.WSUAUnified.equal_two_pole_mean
#check @PNDS.WSUAUnified.equal_two_pole_variance
#check @PNDS.WSUAUnified.expCosh_pos
#check @PNDS.WSUAUnified.twoPole_partition_factor
#check @PNDS.WSUAUnified.twoPole_log_partition_collapse
#check @PNDS.WSUAUnified.twoPole_value_collapse
#check @PNDS.WSUAUnified.Joint.mismatched_source_handle_rejected
#check @PNDS.WSUAUnified.Joint.facpa_exponential_factorization
#check @PNDS.WSUAUnified.Joint.cmt_cell_log_partition
#check @PNDS.WSUAUnified.Joint.cmt_cell_value_collapse
#check @PNDS.WSUAUnified.Joint.retention_respects_budget
#check @PNDS.WSUAUnified.Joint.retention_preserves_protected
#check @PNDS.WSUAUnified.Joint.jointPartition_pos
#check @PNDS.WSUAUnified.Joint.jointProbability_nonneg
#check @PNDS.WSUAUnified.Joint.jointProbability_normalized
#check @PNDS.WSUAUnified.Joint.ineligible_record_has_zero_probability
#check @PNDS.WSUAUnified.Joint.systemStep_advances_one_event
#check @PNDS.WSUAUnified.Joint.JointInnovation
#check @PNDS.WSUAUnified.Joint.JointStateProposal
#check @PNDS.WSUAUnified.Joint.jointInnovationFromHops
#check @PNDS.WSUAUnified.Joint.SystemKernel.jointUpdate
#check @PNDS.WSUAUnified.Joint.SystemKernel.jointUpdateValid
#check @PNDS.WSUAUnified.Joint.sourceReadVisible
#check @PNDS.WSUAUnified.Joint.evidenceAtQuery
#check @PNDS.WSUAUnified.Joint.atomEligible_evidenceAtQuery
#check @PNDS.WSUAUnified.Joint.twoHopProbability_nonneg
#check @PNDS.WSUAUnified.Joint.twoHopProbability_normalized
#check @PNDS.WSUAUnified.Joint.twoHop_gate_coefficients_sum
#check @PNDS.WSUAUnified.Joint.twoHop_gate_coefficients_nonneg
#check @PNDS.WSUAUnified.Joint.twoHop_record_probability_nonneg
#check @PNDS.WSUAUnified.Joint.unifiedObjective_dominates_token_loss
#check @PNDS.WSUAUnified.Joint.unifiedObjective_nonneg
#check @PNDS.WSUAUnified.Joint.sourceRead_strict_prefix
#check @PNDS.WSUAUnified.Joint.sourceRead_token_count
#check @PNDS.WSUAUnified.Joint.sourceRead_base_value
#check @PNDS.WSUAUnified.Joint.sourceRead_base_key
#check @PNDS.WSUAUnified.Joint.retentionOptimal_is_feasible
#check @PNDS.WSUAUnified.Joint.retentionOptimal_maximizes
#check @PNDS.WSUAUnified.Joint.safeNormalize_norm_sq_le_one
#check @PNDS.WSUAUnified.Joint.cogTwoHopRefine_content_norm_sq_le_one
#check @PNDS.WSUAUnified.Joint.cogTwoHopRefine_preserves_entity
#check @PNDS.WSUAUnified.Joint.cogTwoHopRefine_preserves_relation
#check @PNDS.WSUAUnified.Joint.retentionOptimal_is_feasible
#check @PNDS.WSUAUnified.Joint.retentionOptimal_maximizes
#check @PNDS.WSUAUnified.Joint.safeNormalize_norm_sq_le_one
#check @PNDS.WSUAUnified.Joint.cogTwoHopRefine_content_norm_sq_le_one
#check @PNDS.WSUAUnified.Joint.sourceRead_strict_prefix
#check @PNDS.WSUAUnified.Joint.sourceRead_token_count
#check @PNDS.WSUAUnified.Joint.atomEligible_evidenceAtQuery
#check @PNDS.WSUAUnified.Joint.twoHopProbability_nonneg
#check @PNDS.WSUAUnified.Joint.twoHopProbability_normalized
#check @PNDS.WSUAUnified.Joint.twoHop_gate_coefficients_sum
#check @PNDS.WSUAUnified.Joint.twoHop_gate_coefficients_nonneg
#check @PNDS.WSUAUnified.Joint.twoHop_record_probability_nonneg
#check @PNDS.WSUAUnified.Joint.unifiedObjective_dominates_token_loss
#check @PNDS.WSUAUnified.Joint.unifiedObjective_nonneg
#check @PNDS.WSUAUnified.recordVisible_rejects_future_known_fact
#check @PNDS.WSUAUnified.zero_contrast_pole_identity

#print axioms PNDS.WSUAUnified.synRead_residualWrite
#print axioms PNDS.WSUAUnified.residualWrite_error
#print axioms PNDS.WSUAUnified.residualWrite_exact_on_unit_address
#print axioms PNDS.WSUAUnified.residualWrite_preserves_orthogonal_query
#print axioms PNDS.WSUAUnified.residualWrite_error_contract
#print axioms PNDS.WSUAUnified.rankOneErase_energy
#print axioms PNDS.WSUAUnified.rankOneErase_nonexpansive
#print axioms PNDS.WSUAUnified.diagonalDecay_energy_bound
#print axioms PNDS.WSUAUnified.leftDiagonalDecay_frobenius_bound
#print axioms PNDS.WSUAUnified.leftRankOneErase_frobenius_nonexpansive
#print axioms PNDS.WSUAUnified.synapticPrecondition_frobenius_bound
#print axioms PNDS.WSUAUnified.residualWrite_postErase_additive
#print axioms PNDS.WSUAUnified.unifiedSynapticOperator_address_error
#print axioms PNDS.WSUAUnified.synapticWriteByMix_as_residualTarget
#print axioms PNDS.WSUAUnified.synapticWriteByMix_additive_endpoint
#print axioms PNDS.WSUAUnified.synapticWriteByMix_residual_endpoint
#print axioms PNDS.WSUAUnified.synRead_synapticWriteByMix
#print axioms PNDS.WSUAUnified.synapticWriteByMix_convex_endpoints
#print axioms PNDS.WSUAUnified.synapticWriteByMix_oldReadCoefficient_bounds
#print axioms PNDS.WSUAUnified.synapticWriteByMix_address_read
#print axioms PNDS.WSUAUnified.synapticPrecondition_frobenius_nonexpansive
#print axioms PNDS.WSUAUnified.decay_then_erase_energy_bound
#print axioms PNDS.WSUAUnified.merge_second_moment
#print axioms PNDS.WSUAUnified.merge_mixed_moment
#print axioms PNDS.WSUAUnified.equal_two_pole_mean
#print axioms PNDS.WSUAUnified.equal_two_pole_variance
#print axioms PNDS.WSUAUnified.twoPole_partition_factor
#print axioms PNDS.WSUAUnified.twoPole_log_partition_collapse
#print axioms PNDS.WSUAUnified.twoPole_value_collapse
#print axioms PNDS.WSUAUnified.Joint.mismatched_source_handle_rejected
#print axioms PNDS.WSUAUnified.Joint.facpa_exponential_factorization
#print axioms PNDS.WSUAUnified.Joint.cmt_cell_log_partition
#print axioms PNDS.WSUAUnified.Joint.cmt_cell_value_collapse
#print axioms PNDS.WSUAUnified.Joint.retention_respects_budget
#print axioms PNDS.WSUAUnified.Joint.retention_preserves_protected
#print axioms PNDS.WSUAUnified.Joint.jointPartition_pos
#print axioms PNDS.WSUAUnified.Joint.jointProbability_nonneg
#print axioms PNDS.WSUAUnified.Joint.jointProbability_normalized
#print axioms PNDS.WSUAUnified.Joint.ineligible_record_has_zero_probability
#print axioms PNDS.WSUAUnified.Joint.jointInnovationFromHops
#print axioms PNDS.WSUAUnified.Joint.systemStep_advances_one_event
#print axioms PNDS.WSUAUnified.Joint.sourceReadVisible
#print axioms PNDS.WSUAUnified.Joint.atomEligible_evidenceAtQuery
#print axioms PNDS.WSUAUnified.Joint.twoHopProbability_nonneg
#print axioms PNDS.WSUAUnified.Joint.twoHopProbability_normalized
#print axioms PNDS.WSUAUnified.Joint.twoHop_record_probability_nonneg
#print axioms PNDS.WSUAUnified.Joint.unifiedObjective_dominates_token_loss
#print axioms PNDS.WSUAUnified.Joint.unifiedObjective_nonneg
#print axioms PNDS.WSUAUnified.Joint.sourceRead_strict_prefix
#print axioms PNDS.WSUAUnified.Joint.sourceRead_token_count
#print axioms PNDS.WSUAUnified.Joint.retentionOptimal_maximizes
#print axioms PNDS.WSUAUnified.Joint.safeNormalize_norm_sq_le_one
#print axioms PNDS.WSUAUnified.Joint.cogTwoHopRefine_content_norm_sq_le_one
#print axioms PNDS.WSUAUnified.Joint.cogTwoHopRefine_preserves_entity
#print axioms PNDS.WSUAUnified.Joint.cogTwoHopRefine_preserves_relation
#print axioms PNDS.WSUAUnified.Joint.retentionOptimal_is_feasible
#print axioms PNDS.WSUAUnified.Joint.retentionOptimal_maximizes
#print axioms PNDS.WSUAUnified.Joint.safeNormalize_norm_sq_le_one
#print axioms PNDS.WSUAUnified.Joint.cogTwoHopRefine_content_norm_sq_le_one
#print axioms PNDS.WSUAUnified.Joint.sourceRead_strict_prefix
#print axioms PNDS.WSUAUnified.Joint.sourceRead_token_count
#print axioms PNDS.WSUAUnified.Joint.atomEligible_evidenceAtQuery
#print axioms PNDS.WSUAUnified.Joint.twoHopProbability_nonneg
#print axioms PNDS.WSUAUnified.Joint.twoHopProbability_normalized
#print axioms PNDS.WSUAUnified.Joint.twoHop_record_probability_nonneg
#print axioms PNDS.WSUAUnified.Joint.unifiedObjective_dominates_token_loss
#print axioms PNDS.WSUAUnified.Joint.unifiedObjective_nonneg
#print axioms PNDS.WSUAUnified.recordVisible_rejects_future_known_fact
#print axioms PNDS.WSUAUnified.zero_contrast_pole_identity

#check @PNDS.WSUAUnified.synapticWriteByMix_interference_factorization
#check @PNDS.WSUAUnified.synapticWriteByMix_orthogonal_query_invariant
#check @PNDS.WSUAUnified.synapticWriteByMix_fixed_point_scaled_target
#print axioms PNDS.WSUAUnified.synapticWriteByMix_interference_factorization
#print axioms PNDS.WSUAUnified.synapticWriteByMix_orthogonal_query_invariant
#print axioms PNDS.WSUAUnified.synapticWriteByMix_fixed_point_scaled_target
#check @PNDS.WSUAUnified.Joint.twoHopValue
#check @PNDS.WSUAUnified.Joint.twoHopProbability_mul_twoHopValue
#check @PNDS.WSUAUnified.Joint.twoHopRead_is_posterior_expectation
#check @PNDS.WSUAUnified.Joint.JointInnovation.readIsPosteriorExpectation
#print axioms PNDS.WSUAUnified.Joint.twoHopProbability_mul_twoHopValue
#print axioms PNDS.WSUAUnified.Joint.twoHopRead_is_posterior_expectation
