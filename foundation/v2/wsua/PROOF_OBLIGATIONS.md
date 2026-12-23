# WSUA Unified proof and qualification obligations

Status vocabulary: **PROVED_LEAN_EXACT_REAL**, **PYTHON_REFERENCE_TESTED**, **SOURCE_MAPPING_PINNED**, **OPEN**, **FAILED**. These states are not interchangeable.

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
| WSUA-M021 | One transition sharing the same posterior read across all state updates | Parameterized Lean system-step schema implemented; CI pending | Refine concrete COG, WD-1 synaptic, record, history and decoder maps; prove read-before-write and checkpoint/optimizer parity |

The term "implemented" in this table means a mathematical definition or theorem exists in the Lean source. It does not claim an integrated trained WSUA model, a validated external LRC runtime or a scientific capability result.
