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

COG contributes the recurrent query/state maps. FACPA contributes entity/relation factors to the common row score. CMT describes each compressed cell by centroid/contrast poles. SET constrains which rows may participate under one protected fixed-capacity budget. WD-1-derived plasticity updates the one synaptic matrix. LRC contributes provenance-checked source references carried by the same records. All evidence competes in one partition function and produces one posterior-weighted read. The same read is consumed by the recurrent, synaptic, record and history updates.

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
- A parameterized single state transition that passes the same query, evidence posterior and read to recurrent/workspace evolution, synaptic plasticity, record commitment and bounded-history adaptation.

The paired standard-library Python references are in foundation/v2/wsua/. Tests use exact rational arithmetic where applicable and numerical comparisons for exponential/logarithmic identities.

## Evidence boundary

The source-bound WD-1-aligned WSUA audit and the open-evolution implementation are not the same thing as a trained, fully integrated model. The open source path is an untrained sequential reference. External LRC source registration and indexed source-byte lookup are not yet implemented in WSUA. FACPA's behavioral evidence is not proof of autonomous exact retrieval. CMT's identities apply to the stated equal-mass two-pole construction. SET's feasible-set theorem does not yet prove that the learned retention policy optimizes future utility.

The formalization therefore proves selected mathematical contracts and defines one joint operator schema. It does not yet prove the concrete PyTorch graph refines that schema, nor that the trained model learns all paths or improves exact-source recall.

## What remains open

- Source-to-Lean refinement for every learned projection, gate, mask, update, gradient and optimizer step.
- A proved optimal retention/admission policy, including protected overflow, eviction and tie-breaking.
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

The joint operator layer passed the configured Lean 4 / Mathlib build, no-sorry check and axiom audit in [run 51464784451](https://github.com/FPC-effortless/pnds-lean/actions/runs/51464784451), commit `73c157636851618303bcb9de59e00d6273136580`. That run passed 9 foundation tests, 12 variant-math tests, 24 WSUA operator tests and 8 joint-operator tests. The theorem audit reported only Lean's standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`) for the joint theorems; no admitted theorem was used. This verifies the current joint mathematical schema, not the concrete trained PyTorch model or an external LRC runtime.
