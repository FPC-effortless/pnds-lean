# WSUA Unified proof and qualification obligations

Status vocabulary: **PROVED_LEAN_EXACT_REAL**, **PYTHON_REFERENCE_TESTED**, **SOURCE_MAPPING_PINNED**, **CI_VERIFIED**, **PARTIAL**, **OPEN**, **FAILED**. These states are not interchangeable.

| ID | Mathematical scope | Lean / Python status in this branch | Still required |
|---|---|---|---|
| WSUA-M001 | Key-by-value dot/read algebra | Lean exact identities; Python exact Fraction tests | Match every tensor layout and normalization to pinned source |
| WSUA-M002 | Predictive-residual write error factor | Exact Lean theorem; exact Python reference tests | Run full candidate against actual original checkpoint; preserve old additive baseline |
| WSUA-M003 | Orthogonal-query noninterference | Exact Lean theorem; Python Fraction test | Source-level causal test, overlap/interference and trained recall panel |
| WSUA-M004 | Symmetric rank-one erase energy | Exact Lean identity, conditional vector bound and full-matrix Frobenius bound; Python exact tests | Match the erase direction and fixed-gate assumptions to source; full nonlinear Jacobian remains OPEN |
| WSUA-M005 | Grouped decay + erase composition | Exact Lean vector and matrix Frobenius bounds; Python exact tests | Match group-to-coordinate map, signs, finite dtype and actual source |
| WSUA-M006 | Predictive-residual write + moment/covariance merge | Exact Lean residual and moment identities; Python exact tests | Implement merge only for legal same-document adjacent compatible records; verify byte/coverage/version invariants |
| WSUA-M007 | Typed source/version/bitemporal eligibility | Exact Lean predicates; Python tests | Add authenticated IDs and lifecycle/index implementation; test revisions, unknown/future facts and abstention |
| WSUA-M008 | Bounded unified product state | Lean type definition; Python fixed-slot helper | Define complete transition and prove count/byte/overflow and restoration invariants |
| WSUA-M009 | Two-pole identity when contrast is zero | Lean vector identity | Verify native role masks and numerical normalization; no trained behavior inferred |
| WSUA-M010 | Full recurrence stability/Jacobian | OPEN | State-dependent gates, feedback, non-normal products, repeated updates, disturbance propagation and retained-useful-information lower bound |
| WSUA-M011 | Causal read-before-write whole graph | OPEN | Source-level prefix/noninterference proof for all branches, including pending/committed record boundaries |
| WSUA-M012 | Associative/parallel scan legality | OPEN for full WSUA | Derive only a coefficient-independent affine subgraph; prove ordered composition, gradients, exact state and chunk-split invariance |
| WSUA-M013 | Full source-to-Lean/Python refinement | OPEN | Exact PyTorch blob mapping, tensor shapes, forward/backward/Adam, masks, dtypes, finite-precision error, restart and RNG parity |
| WSUA-M014 | CMT equal-mass two-pole log-cosh/tanh collapse | Lean exact-real identities; Python comparison tests | Verify native score/normalization convention and global denominator against the original checkpoint; measure full-workload performance separately |
| WSUA-M015 | WSUA full-model recall, capability and cost | OPEN | Independent real long-document training, source-exclusive generated recall, wrong/sham/erase/restore/bystander controls, matched cost at a fixed capability threshold |

## Mathematical caveats that must remain attached

1. Residual-write exactness is at a fixed mathematical snapshot `(S,f,y,η)`. In the actual model, address, target and gain can depend on inputs and prior state. The result does not prove the full graph's Jacobian is contractive.
2. The erase theorem bounds Euclidean state energy for one fixed symmetric rank-one operator. It does not establish information-theoretic storage, recall, or non-interference between correlated keys.
3. Moment merging preserves exactly the first and the stated second/cross moments. It does not preserve arbitrary distributions, exact token identity or all future query answers.
4. A typed version field only helps if source/version identities are genuinely known, authenticated and supervised. A learned similarity score is not a source identifier.
5. `Fin slots` gives a finite number of table entries. Physical bytes also include payloads, metadata, allocator/backing overhead, indexes and optional external storage.
6. The residual write adds a key-addressed projection (`fᵀE`) compared with the additive write. No runtime benefit is asserted.
7. A proof over `ℝ` does not guarantee FP32/FP16/BF16/quantized equivalence. Rounding, overflow, cancellation, reduction order, ties and gradients need separate source-matched tests.
8. The nonlinear unified transition cannot inherit COG affine-scan or TAC-OSM affine-filter theorems merely because some individual subexpressions are affine.


## Joint-operator obligations added

| ID | Mathematical scope | Status in this branch | Still required |
|---|---|---|---|
| WSUA-M016 | FACPA entity/relation score as one shared row logit | Lean identity implemented; CI pending | Match the factor projections and scaling to the exact source checkpoint |
| WSUA-M017 | CMT pole logits and exact per-cell log-cosh/tanh collapse | Core Lean theorem passed; shared-cell wrapper CI pending | Validate mass convention, pole construction and global normalizer against the source |
| WSUA-M018 | SET retention feasibility on the single shared table | Lean feasible-set predicates implemented; CI pending | Prove learned policy optimality, tie-breaks, protected overflow and lifecycle safety |
| WSUA-M019 | LRC source handle as same-row provenance constraint | Lean metadata predicate implemented; CI pending | Actual digest verification, offset/tokenizer mapping, authorization, indexed source lookup and strict-prefix refinement |
| WSUA-M020 | One posterior over synaptic atom + eligible shared record poles | Lean common partition and normalized posterior implemented; CI pending | Prove source-to-runtime correspondence and finite-precision normalization |
| WSUA-M021 | One parameterized product-state transition | Lean systemStep and one jointUpdate proposal; CI verified | Refine concrete COG, WD-1 synaptic, record, history and decoder maps; prove post-state invariants, read-before-write and checkpoint/optimizer parity |

The term "implemented" in this table means a mathematical definition or theorem exists in the Lean source. It does not claim an integrated trained WSUA model, a validated external LRC runtime or a scientific capability result.


## Joint operator CI-verified contracts

The following contracts were compiled by Lean and included in the axiom audit in run [51473898412](https://github.com/FPC-effortless/pnds-lean/actions/runs/51473898412), commit `edfa75acefdc9b6edae95d09c66f017b3d4a179e`:

| ID | Mathematical scope | Verified result | Remaining qualification |
|---|---|---|---|
| WSUA-M016 | FACPA entity/relation factor product in a shared row score | Exact exponential factorization | Learned projections, scale and collision behavior against trained source |
| WSUA-M017 | CMT equal-mass cell pole logits and value collapse | Exact log-cosh/tanh identities | Native score convention, mass calibration and global source normalization |
| WSUA-M018 | SET retention feasibility | Protected rows retained; occupied-only; cardinality bounded | A concrete optimizer, utility calibration, ties, overflow and lifecycle implementation |
| WSUA-M019 | LRC same-row source/version/time gate | Metadata eligibility and mismatch rejection | Digest verification, source bytes, tokenizer span, authorization and strict-prefix refinement |
| WSUA-M020 | One posterior over synaptic atom plus eligible row poles | Partition strictly positive; posterior nonnegative and normalized; ineligible rows have zero probability | PyTorch/source refinement and finite-precision normalization |
| WSUA-M021 | One shared product-state transition | One JointInnovation with posterior/value/read expectation invariant; one non-synaptic product proposal; explicit synaptic update; cursor increments once | Concrete source maps, gradients, read-before-write, optimizer and checkpoint parity |

CI run [51481645482](https://github.com/FPC-effortless/pnds-lean/actions/runs/51481645482) at commit `591ef7b6c6d18735a641ab7abe1478a42fe8ce9b` passed Lean compilation, the no-`sorry` scan and theorem audit. Python suites passed 9 foundation, 12 variant-math, 30 WSUA math and 20 joint-operator tests. The new system-step invariants, frozen-affine composition, adjacent-span coverage, Gibbs shift invariance and SET regret results are in the axiom audit; dependencies are Lean's standard foundational axioms.

## Next unified-system proof obligations

| ID | Mathematical scope | Status | Required proof or evidence |
|---|---|---|---|
| WSUA-M022 | COG two-hop query refinement over the same old state and record eligibility support | PARTIAL — Lean CI verified | Query refinement, support invariance, normalized convex mixing and the posterior-conditioned mixed-value expectation identity are proved. Source-refine the conditional value map and its use by the runtime. |
| WSUA-M023 | LRC source-read witness on the same shared row | PARTIAL — Lean CI verified | Source/version, digest/tokenizer/span metadata equality, strict prior-prefix and token-count contracts are represented. Verify real bytes/digests, tokenizer offsets, authorization and external retrieval. |
| WSUA-M024 | One shared training objective | PARTIAL — Lean CI verified | CE + exact-counterfactual + source-counterfactual expression is nonnegative and dominates token CE under nonnegative auxiliary terms. Bind terms to the actual shared trajectory and prove implementation/gradient correspondence. |
| WSUA-M025 | SET retention decision | PARTIAL — Lean CI verified | Feasibility and a maximum-utility contract are specified. A concrete optimizer, utility calibration, ties, overflow, future-use prediction and full lifecycle remain open. |
| WSUA-M026 | Full record lifecycle transition | OPEN | Prove mass/coverage conservation, version supersession, protected overflow, tombstones, expiry, merge legality and restoration. |
| WSUA-M027 | Full trained-model refinement | OPEN | Relate concrete projections, hop-conditioned values, shared scores, record commits, synaptic update, decoder and optimizer to the Lean transition. |
| WSUA-M028 | Mixed-write fixed-point calibration | PROVED_LEAN_EXACT_REAL — CI verified | For a unit address and nonzero gain, prove mix × recalled_value = target; intermediate mix values scale the equilibrium. Training must define the target-scale convention. |
| WSUA-M029 | Cross-query synaptic interference | PROVED_LEAN_EXACT_REAL — CI verified | Exact factorization by gain, address overlap and residual; orthogonal queries are invariant. Prove learned FACPA address-coherence properties and extend the bound across recurrent/record state. |
| WSUA-M030 | Mixed two-hop posterior/read expectation consistency | PROVED_LEAN_EXACT_REAL — CI verified | The mixed posterior and posterior-conditioned atom-value map recover the convexly mixed read exactly; JointInnovation enforces this as a field invariant. The runtime must refine the conditional map. |
| WSUA-M031 | Whole-system causal noninterference | OPEN | Show future or unauthorized information cannot reach output through synaptic state, recurrent state, workspace, history, source cache, counterfactual targets or indirect write paths. |
| WSUA-M032 | Query-dependent CMT compression error | OPEN | Define a query-conditioned error against retained source/token history; derive an admission/consolidation threshold tied to downstream read error, not only moment preservation. |
| WSUA-M033 | Shared posterior calibration | OPEN | Test and bound domination by synaptic versus record poles across age, mass, compression ratio and source type; normalization alone is not calibration. |
| WSUA-M034 | Structured affine composition and scan legality | OPEN | For frozen coefficients, derive diagonal-plus-low-rank composition and rank growth; separately prove whether state-dependent gates can be precomputed without changing the sequential recurrence. |

| WSUA-M035 | Product-state post-step protection and capacity invariants | PROVED_LEAN_EXACT_REAL — CI verified | `systemStep` preserves protected/retained rows and respects the single occupied-slot budget, conditional on the kernel's `jointUpdateValid` contract. Refine that contract to the actual updater and prove useful-memory lower bounds. |
| WSUA-M036 | Frozen affine transition composition | PROVED_LEAN_EXACT_REAL — CI verified | Frozen affine maps compose associatively and their composition applies as sequential execution. Prove whether WSUA coefficient generation is state-independent and bound structured rank/work growth before claiming a scan. |
| WSUA-M037 | Adjacent source-span coverage conservation | PROVED_LEAN_EXACT_REAL — CI verified | Half-open adjacent spans merge with exact endpoints and conserved total length. Integrate the span into each record and prove complete lifecycle, no-overlap/no-gap, mass/version/byte and restore invariants. |
| WSUA-M038 | Shared Gibbs common-offset calibration invariant | PROVED_LEAN_EXACT_REAL — CI verified | A common additive offset on every atom logit leaves normalized probabilities unchanged. Calibrate relative synaptic/record/source score families; measure age, mass, compression and source-type domination. |
| WSUA-M039 | SET utility prediction regret under bounded score error | PROVED_LEAN_EXACT_REAL — CI verified | If every row's estimated future utility differs from true utility by at most ε and the estimated selection is optimal, true regret is at most 2 × slots × ε. Learn and evaluate a future-use predictor with chronological splits and calibrated error bounds. |
| WSUA-M040 | Moment equality versus query-conditioned retrieval | PYTHON_REFERENCE_TESTED | Reference fixture exhibits equal first and second raw moments with different softmax reads. Derive a query-domain compression/read error bound and a safe consolidation threshold; the fixture is not a universal theorem. |
| WSUA-M041 | LRC source-payload byte-integrity diagnostic | PYTHON_REFERENCE_TESTED | SHA-256 verification accepts the pinned payload and rejects a byte mutation. Bind actual runtime bytes to trusted source/version registration, permission, tokenizer offsets and prefix constraints; a digest helper alone is not source authentication. |

The CI receipt applies only to theorem and test scope actually compiled in run 51481645482. It does not prove trained-model behavior, whole-system causality, source refinement or compute superiority.
