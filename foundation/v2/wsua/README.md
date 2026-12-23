# WSUA Unified mathematical formalization — v2 (initial)

**Mathematical home:** `FPC-effortless/pnds-lean`  
**Implementation and empirical evidence:** `FPC-effortless/woyengi-research-evidence`  
**Scope:** exact-real operator contracts for the single unified WSUA state. This is an additive formalization; it does not create a new neural architecture or replace existing WSUA research.

## Why this layer exists

The unified WSUA proposal is a shared state and shared memory lifecycle, not six independent memory modules. The mathematical state interface is

\[
\mathcal M_t=(r_t,S_t,R_t,p_t,W_t),
\]

where `r` is recurrent context, `S` is one associative matrix, `R` is one fixed-slot typed record table, `p` is the absolute cursor/coverage position, and `W` is boundary workspace. The Lean `UnifiedState` structure fixes these as one product state. It does **not** define a complete transition function because the full unified candidate's record, recurrent, readout and lifecycle semantics are not yet source-complete.

The functional neuroscience descriptions (COG as active workspace, FACPA-like addressing, CMT-like consolidation, SET-like selection and WD-1-derived plasticity) are analogies. They are not biological claims and are not represented as separate state banks here.

## Formalized operators

`PNDS/WSUAUnified.lean` and `foundation/v2/wsua/wsua_math.py` provide paired Lean/Python definitions for the following.

1. **Key-by-value synaptic read and predictive-residual write.**
   \[
   \operatorname{read}(S,q)=S^\top q,\qquad
   S'=S+\eta f(y-S^\top f)^\top.
   \]
   The write error at its own address is multiplied by `1 - η‖f‖²`. A unit address with unit gain recovers the written value exactly in real arithmetic. Any query orthogonal to `f` is unaffected by this rank-one write. The residual update is an opt-in mathematical candidate; the trained WSUA baseline remains the additive write until separately qualified.

2. **Symmetric rank-one erase and grouped diagonal decay.**
   \[
   E(x)=(I-\beta ee^\top)x,\qquad D(x)_i=d_i x_i.
   \]
   Lean proves the exact energy identity for `E` and a conditional non-expansion bound when `0≤β≤1` and `‖e‖²≤1`. For `0≤d_i≤ρ`, it proves `‖D x‖²≤ρ²‖x‖²`. These results lift to the full key-by-value matrix through a squared-Frobenius bound. The composed synaptic operator is explicitly defined as grouped decay → symmetric erase → residual write. This is a fixed-coefficient state-energy bound, not a memory-retention, capacity, recall or full-Jacobian theorem.

3. **Moment-preserving consolidation and CMT two-pole collapse.**
   The shared record-table merge uses normalized mass weights and between-centroid terms:
   \[
   \mu=a\mu_L+b\mu_R,\quad
   v=a v_L+b v_R+ab(\mu_L-\mu_R)^2,
   \]
   \[
   c=a c_L+b c_R+ab(k_L-k_R)(y_L-y_R).
   \]
   Lean proves preservation of the weighted raw second moment and raw mixed moment when `a+b=1`. It also proves the equal-mass CMT two-pole log-partition collapse to `log(n)+a+log(cosh(b))` and the weighted value collapse to `mean+contrast*tanh(b)`, using explicit exponential definitions. This does not prove preservation of arbitrary higher moments, exact key/value records, or non-adjacent merges.

4. **Typed record visibility.**
   A record is eligible only when source ID and version match, valid-time contains the queried world time, and record-time is no later than the as-of time. Future-known facts, wrong sources and wrong versions are excluded by construction. This formalizes a proposed schema contract; the current trained WSUA checkpoint does not yet provide verified lexical source/version identities.

5. **One bounded product state.**
   `UnifiedState` holds recurrent state, the one synaptic matrix, a `Fin slots` record table, a cursor and workspace. The table has a static slot bound by type. This says nothing about how much information those slots preserve.

## What is intentionally not claimed

- No theorem says the complete nonlinear WSUA recurrence is associative or parallel-scan safe. Its state-dependent gates and grouped decay/erase order must not be collapsed into an affine scan without a separate derivation.
- No full neural graph, PyTorch source-to-Lean refinement, gradient/Adam, finite-precision, checkpoint restoration or GPU equivalence has been proved.
- No theorem proves autonomous exact historical recall, source attribution, interference resistance, long-context learning, or useful retention from a fixed number of records.
- No empirical speedup, memory-cost reduction, intelligence gain or compute multiplier follows from these identities.
- The CMT log-cosh two-pole read collapse, full COG scan conditions, FACPA factorization, SET selected-row adjoint and WACM hardware reductions remain separate proof obligations; they are not silently promoted by importing another architecture's result.

## Run checks

Commands:
- python3 -m unittest discover -s tests -p 'test_wsua_math.py' -v
- lake build 'PNDS' 'Audit'

**CI verification: PASSED** on commit `c49fa04721048a9952d90991278ede35ce448c86` (run [51452435250](https://github.com/FPC-effortless/pnds-lean/actions/runs/51452435250)). The configured Lean 4 / Mathlib build compiled `PNDS.WSUAUnified`, generated its required `.olean`, completed the axiom audit, and passed the no-`sorry` check. The Python suites also passed: 9 foundation tests, 12 variant-math tests and 21 WSUA reference tests. The WSUA theorem audit lists only Lean's standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`); no project-admitted WSUA theorem was found.
