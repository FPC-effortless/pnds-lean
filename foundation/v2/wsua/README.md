# WSUA Unified mathematical formalization — v2

**Mathematical home:** FPC-effortless/pnds-lean  
**Implementation and empirical evidence:** FPC-effortless/woyengi-research-evidence  
**Formal entrypoint:** PNDS/WSUAUnified.lean  
**Unified operator specification:** [JOINT-OPERATOR.md](JOINT-OPERATOR.md)
**11-workstream register:** [ESTABLISHMENT-REGISTER.md](ESTABLISHMENT-REGISTER.md)

## Architectural rule

WSUA is one mathematical system, not a pipeline or a merger of independent memory modules. Its shared state is

\[
\mathcal M_t=(r_t,W_t,S_t,R_t,H_t,p_t),
\]

with recurrent/workspace state, one associative matrix, one finite typed/moment record table, bounded per-row history statistics, and an absolute cursor.

COG contributes the recurrent query/state maps. FACPA contributes entity/relation factors to the common row score. CMT describes each compressed cell by centroid/contrast poles. SET constrains which rows may participate under one protected fixed-capacity budget. WD-1-derived plasticity updates the one synaptic matrix. LRC contributes provenance-checked source references carried by the same records. Within each query evaluation, synaptic and eligible record atoms compete in one shared partition. The two COG query hops have separate query-conditioned normalizers over the same eligibility support; their normalized posteriors and reads are mixed. A posterior-conditioned mixed atom-value map makes the final read exactly the expectation of that mixed posterior. One `JointInnovation` enters the single product-state update.

No FACPA/CMT/SET/LRC memory banks, independent output heads, or separate reader normalizers are introduced. The functional neuroscience analogy remains an analogy, not a claim of biological consciousness.

## Formalized exact-real contracts

The existing Lean module includes:

- Key-by-value associative reads and predictive-residual write identities, including address-local error reduction and orthogonal-query invariance.
- Symmetric rank-one erase energy identity and conditional non-expansion.
- Grouped diagonal decay, vector energy and full-matrix Frobenius bounds.
- One composed synaptic operator: decay → erase → residual write.
- Weighted moment and covariance merge identities.
- Equal-mass CMT two-pole log-partition collapse to log-cosh and value collapse to tanh.
- Typed source/version and bitemporal visibility.

The new PNDS.WSUAUnified.Joint layer defines:

- One factorized content/entity/relation query score.
- One shared cell schema containing both CMT moments and optional LRC provenance handle.
- A SET retention feasibility constraint over the same finite row table.
- A common atom set containing one synaptic candidate and the two poles of each eligible record.
- One partition function, one normalized posterior and one posterior-weighted read.
- A parameterized product-state transition with one `JointInnovation`, one non-synaptic product proposal, and the explicit ordered synaptic decay → erase → continuous-write update.
- A posterior-conditioned value map and Lean identity proving that the two-hop mixed read is the expectation of the mixed posterior.
- Post-transition theorems for protected rows, retained rows and the shared occupied-slot budget.
- A frozen-affine composition/associativity law, adjacent-span coverage conservation, Gibbs common-offset invariance and SET regret bound under uniformly bounded utility-prediction error.

The paired standard-library Python references are in foundation/v2/wsua/. Tests use exact rational arithmetic where applicable and numerical comparisons for exponential/logarithmic identities.

## Evidence boundary

The source-bound WD-1-aligned WSUA audit and the open-evolution implementation are not the same thing as a trained, fully integrated model. The open source path is an untrained sequential reference. External LRC source registration and indexed source-byte lookup are not yet implemented in WSUA. FACPA's behavioral evidence is not proof of autonomous exact retrieval. CMT's identities apply to the stated equal-mass two-pole construction. SET's feasible-set theorem does not yet prove that the learned retention policy optimizes future utility.

The formalization proves selected mathematical contracts and defines one parameterized joint product-state schema. It does not yet prove that the concrete PyTorch graph refines that schema, that source-query cursor binding covers every path, that the trained model learns all paths, or that it improves exact-source recall.

## What remains open

- Source-to-Lean refinement for every learned projection, gate, mask, update, gradient and optimizer step.
- Exact record merge invariants for mass, source, version, interval, coverage and restoration.
- Exact record merge invariants for mass, source, version, interval, coverage and restoration.
- Real LRC registry, authenticated digest/offset resolution, source permission and strict-prefix proof.
- Full causal read-before-write and counterfactual noninterference.
- Full nonlinear recurrence stability and legal parallel-scan boundary.
- Finite-precision and hardware equivalence.
- Independent multi-seed long-context training, source-exclusive free-generation recall and cost per successful task.

## Run checks

    python3 -m unittest discover -s tests -p 'test_wsua_math.py' -v
    python3 -m unittest discover -s tests -p 'test_wsua_joint_operator.py' -v
    lake build 'PNDS' 'Audit'

The current branch head passed the configured Lean 4 / Mathlib build, no-sorry scan and axiom audit in [run 51481645482](https://github.com/FPC-effortless/pnds-lean/actions/runs/51481645482), commit `591ef7b6c6d18735a641ab7abe1478a42fe8ce9b`. That run passed 9 foundation tests, 12 variant-math tests, 30 WSUA math tests and 20 joint-operator tests. The audit includes the new transition invariants, affine and coverage theorems, Gibbs shift invariance and SET regret result. This verifies the formal/reference contracts at that commit, not the concrete trained PyTorch model, whole-system causality or external LRC runtime.
