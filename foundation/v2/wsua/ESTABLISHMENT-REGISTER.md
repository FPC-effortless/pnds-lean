# WSUA Unified — 11-workstream establishment register

**Variant:** `WSUA-UNIFIED-MATH-001`  
**Formal branch:** `wsua-unified-formalization-001`  
**PR:** [#120 — draft](https://github.com/FPC-effortless/pnds-lean/pull/120)  
**Register snapshot:** commit `591ef7b6c6d18735a641ab7abe1478a42fe8ce9b`  
**Verification:** [branch-head CI run 51481645482](https://github.com/FPC-effortless/pnds-lean/actions/runs/51481645482) passed on commit `591ef7b6c6d18735a641ab7abe1478a42fe8ce9b`; 9 foundation, 12 variant-math, 30 WSUA math and 20 joint-operator tests passed; Lean build, no-`sorry` scan and axiom audit succeeded. The theorem statuses below are limited to the stated mathematical scope, not the trained runtime.

## Status vocabulary

- **LEAN_PENDING_CI** — a complete Lean theorem or definition has been added but the exact current branch-head build has not passed.
- **PYTHON_REFERENCE_TESTED** — a reference implementation/test passed; this is not a trained-model result.
- **SOURCE_AUDITED** — the pinned source/checkpoint was inspected; this does not imply source-to-Lean refinement.
- **OPEN** — the mathematical, implementation or empirical acceptance criterion is not yet met.
- **FAILED** — a preregistered acceptance condition was tested and not met. Do not silently turn failures into provisional passes.

## The 11 workstreams

### 1. Product-state safety and useful-memory retention

**Current status:** CI_VERIFIED for explicit post-step row/capacity theorems; useful-memory lower bound OPEN.

Added to `PNDS/WSUAUnified.lean`:

- `systemStep_preserves_protected`: a protected row remains unchanged and occupied after the parameterized transition.
- `systemStep_preserves_retained`: a row selected by the same SET retention mask remains unchanged and occupied.
- `systemStep_respects_capacity`: the resulting occupied-row count remains within the same shared retention budget.

These are conditional on `SystemKernel.jointUpdateValid`. They prove the transition contract, not that a trained updater actually satisfies it or that the retained rows are useful. The next proof must connect the kernel contract to a concrete lifecycle implementation and establish a lower bound on future-task recoverability, not merely upper bounds on state magnitude.

### 2. SET future-utility prediction and decision regret

**Current status:** CI_VERIFIED for a conditional regret theorem; predictor quality OPEN.

Added:

- `totalRetentionUtility_estimation_error`: if every row utility estimate has absolute error at most `epsilon`, the utility error of one selected table is bounded by `slots * epsilon`.
- `retention_estimate_regret_bound`: if the estimated-utility choice is optimal among the feasible choices, true-utility regret is at most `2 * slots * epsilon`.

This states what a learned future-use estimator must deliver. It does not establish that the current priority/usage/novelty/interference features predict tomorrow's retrieval demand. A real study must forecast future queries from a chronological split and report calibration, regret, protected-overflow rate and actual future task success.

### 3. CMT query-dependent compression error

**Current status:** PYTHON_REFERENCE_TESTED on the preceding test run; general error bound and safe consolidation policy OPEN.

The joint-operator tests include a counterexample with two weighted key distributions having the same first moment and second raw moment but different query-conditioned softmax reads. Therefore mean/variance conservation is not enough to guarantee retrieval preservation.

The next theorem should bound
`|read_original(q) - read_compressed(q)|`
over a declared query domain, including value reconstruction error and the global partition denominator. A useful admission rule must connect that bound to downstream output/loss, not just latent moment error. No universal bound is claimed yet.

### 4. Shared-posterior calibration

**Current status:** CI_VERIFIED for common-shift invariance; source-family calibration OPEN.

Added `gibbsProbability_common_shift_invariant`: adding the same scalar to every atom logit leaves normalized Gibbs probabilities unchanged. A common intercept cannot correct systematic domination of synaptic evidence over record poles.

Calibration must operate on relative score families, temperatures or learned normalization. The required evaluation stratifies atom scores/probabilities by source family, age, row mass, compression ratio, query type and memory condition. It must report calibration error, entropy, source-family contribution and exact-source recall, not only posterior normalization.

### 5. LRC source-byte integrity and exact-prefix retrieval

**Current status:** PYTHON_REFERENCE_TESTED for SHA-256 byte comparison; full LRC authentication and runtime OPEN.

Added `verify_source_payload_digest` and a test that correct bytes pass while a single-byte mutation fails. Existing Lean contracts check source/version metadata, digest equality as a witness field, tokenizer revision/span equality, token-count consistency, permission metadata and strict prior-prefix bounds.

The actual hash parser, registry, source permission authority, tokenizer offset mapping, source-byte resolution, indexed retrieval and transfer accounting are not implemented by these contracts. A digest supplied as a witness field is not itself an authenticated source. The runtime must compute the digest over retrieved bytes and bind the result to a trusted registry and version.

### 6. Record lifecycle, coverage and merge conservation

**Current status:** CI_VERIFIED for adjacent-span conservation; full lifecycle OPEN.

Added `CoverageSpan`, `mergeAdjacentCoverage`, `mergeAdjacentCoverage_preserves_length` and endpoint preservation. The operation only merges half-open spans whose endpoints are adjacent.

This does not yet establish mass, coverage, version and byte conservation across the complete lifecycle. Remaining cases include nonadjacent refusal, duplicate/overlapping spans, supersession, tombstones, expiry, protected overflow, compaction, serialization and exact restoration.

### 7. Whole-system causal noninterference

**Current status:** OPEN.

Existing record-level contracts reject facts not yet known as of the query and source spans that extend past the query cursor. Query refinement preserves the nominal row-eligibility support.

The current `SystemKernel.makeScope` still receives only the input and has no theorem binding `QueryScope.queryPosition` to `SystemState.cursor`. Add that state-to-scope invariant before treating the record prefix predicate as enforced by the transition. The whole system must also prove that future or unauthorized information cannot reach output through synaptic writes, recurrent state, workspace, row history, source caches, counterfactual targets, optimizer state, stale carries or document-boundary mistakes. Required controls include future-token, wrong-source, wrong-version, bystander, sham, erase, restore and restart tests. A record mask alone is not a system-wide causal proof.

### 8. Source-to-Lean/Python refinement

**Current status:** SOURCE_AUDITED; complete refinement OPEN.

The pinned trained WSUA audit describes an 885,672-parameter model with width 96, FF width 384, a 24-dimensional synaptic key/value space and a 72-row physical record budget (56 committed plus 16 pending). The actual chunked recurrence performs grouped decay, rank-one erase and additive write; its two query reads use the same prior synaptic matrix. The current checkpoint's records contain projected representations, not raw lexical token identity or authenticated source/version pointers. The workspace code evaluates both GRU ticks even when the output gate suppresses the second result.

The formal candidate adds typed LRC references, a shared typed record schema, a parameterized product-state updater and a continuous synaptic write mix. Those are proposed semantics, not already-established facts about the trained checkpoint. The refinement ledger must map each source tensor, projection, gate, mask, recurrence, score, update, decoder and state field, and explicitly label changed semantics.

### 9. Floating-point, gradient, optimizer and serialization refinement

**Current status:** OPEN.

Exact-real Lean identities do not prove fp32/fp16/bfloat16 behavior, reduction order, rounding error, gradient equality, Adam first/second moments, RNG restoration, chunk-boundary equality or serialized carry identity.

The required bridge is a source-pinned differential harness: real source checkpoints, fixed inputs/carries, forward logits and decisions, gradients, clipped gradients, optimizer state/update, saved weights, carry bytes and fresh-process restore. Exact equality is required for semantics-preserving execution rewrites where feasible; changed architectures require declared tolerances and independent capability tests.

### 10. Structured affine composition and parallel-scan legality

**Current status:** CI_VERIFIED for frozen affine composition; whole-WSUA scan legality OPEN.

Added `AffineTransition`, `affineCompose`, execution correctness and associativity at the state-map level. This establishes the algebraic scan law for frozen affine maps.

It does not prove that WSUA's coefficient generation is state-independent. In the actual source, grouped diagonal decay and rank-one erasure are ordered and generally noncommuting; write/admission/workspace decisions depend on model inputs and boundary state. A useful scan must additionally bound diagonal-plus-low-rank rank growth, storage, composition work, gradients and chunk-split numerical error. No whole-WSUA parallel speedup is claimed.

### 11. Full empirical capability and resource evaluation

**Current status:** OPEN for the integrated unified candidate.

The source audit's existing matched Shakespeare comparison used one seed and did not establish equal compute. It reports WSUA 14,242 / 45,056 top-1 hits (31.61%) and NLL 3.56312, but the study does not establish arbitrary factual recall or robust source-specific long-distance retrieval; several correct-versus-wrong-source comparisons have intervals crossing zero. The native synaptic path is important in ablation, while old-record coverage can fall sharply as contexts exceed the bounded table.

No integrated candidate has yet passed matched multi-seed long-document training, free-generation exact-source recall with wrong/sham/erase/restore/bystander controls, physical-state byte accounting, prefill/decode measurement, cost-per-successful-task comparison or the target capability threshold. Those outcomes must be reported from actual runs with hardware, data, exposure, optimizer, checkpoint, bytes and uncertainty pinned.

## Current technical conclusions

1. The formal candidate has a stronger common product-state specification than a set of independent memory callbacks.
2. The synaptic mixed-write coefficient has a target-scaling issue at intermediate values; its equilibrium is scaled unless the target convention is adjusted.
3. The two-hop mixed posterior/read expectation identity is now part of `JointInnovation` as a Lean field invariant, but the conditional value map still requires source/runtime refinement.
4. Equal first and second moments do not imply identical query-conditioned reads.
5. A normalized shared posterior is not automatically calibrated.
6. Stable/bounded state does not imply useful retained memory.
7. Frozen affine associativity is not a proof that the actual nonlinear/state-dependent WSUA recurrence can be scanned.
8. No trained integrated WSUA capability or compute advantage is established by this branch.

## Evidence anchors

- [Joint operator](JOINT-OPERATOR.md)
- [Full specification](SPEC.md)
- [Proof obligations](PROOF_OBLIGATIONS.md)
- [Lean module](https://github.com/FPC-effortless/pnds-lean/blob/wsua-unified-formalization-001/PNDS/WSUAUnified.lean)
- [Python joint reference](joint_operator.py)
- [Joint operator tests](../../tests/test_wsua_joint_operator.py)
- [Canonical trained-source audit](https://github.com/FPC-effortless/woyengi-research-evidence/blob/22e0552d0a81dc462e8d04d87e808cf5f798b7a0/research/SUA-WD1-ALIGNED-001/UNIFIED-EVOLUTION-ARCHITECTURAL-AUDIT-AND-EVOLUTION.md)
- [Canonical architecture contract](https://github.com/FPC-effortless/woyengi-research-evidence/blob/c2a35f258be67275f1b08c409ecea320a32e1cf3/research/SUA-WD1-ALIGNED-001/ARCHITECTURAL-CONTRACT.md)

No merge, deployment, paid compute or new model fit is authorized or represented by this register.
