# WSUA Unified — typed mathematical specification v2.0.0

## 1. Variant identity and boundary

Variant ID: `WSUA-UNIFIED-MATH-001`

This specification is pinned to the current source/evidence snapshot in `manifest.json`. It formalizes a proposed unified operator overlay for the WD-1-aligned WSUA line. It is not the archived TAC-host WSUA experiment, not native WD-1, and not a claim that the current trained 885,672-parameter WSUA checkpoint already implements the full unified schema.

### Product state

Let dimensions `h,k,v,n` denote recurrent/workspace width, synaptic address width, synaptic value width and maximum record slots. Define

\[
\begin{aligned}
r_t&\in\mathbb R^h, & W_t&\in\mathbb R^h,\\
S_t&\in\mathbb R^{k\times v},&
R_t&\in(\operatorname{Option}(\operatorname{Record}))^n,\\
p_t&\in\mathbb N,\qquad&
\mathcal M_t&=(r_t,S_t,R_t,p_t,W_t).
\end{aligned}
\]

One record carries typed identity/version and temporal fields. The record array is fixed-capacity; exact payloads, metadata, indexes and any external backing must all be included in physical byte accounting. The state definition does not imply exact retention of every stream position.

## 2. Synaptic operator

### Read convention

The matrix is key-by-value. For query/address `q∈ℝ^k`:

\[
\operatorname{read}(S,q)_j=\sum_{i=1}^k q_i S_{ij}
\quad\text{or}\quad \operatorname{read}(S,q)=S^\top q.
\]

### Native erase/decay plus additive baseline

For a fixed coefficient snapshot:

\[
D_t=\operatorname{diag}(d_{t,1},\ldots,d_{t,k}),\quad
E_t=(I-\beta_t e_t e_t^\top)D_tS_{t-1}.
\]

The trained chunked baseline writes additively:

\[
S_t^{\text{add}}=E_t+\eta_t f_t y_t^\top.
\]

`D_t` is grouped diagonal retention; `e_t` is the erase direction; `f_t` is the write/address direction; `y_t` is the projected value. Coefficients and gates may be state/input-dependent in the actual network.

### Residual-write candidate (not promoted)

\[
S_t^{\text{res}}=E_t+\eta_t f_t(y_t-E_t^\top f_t)^\top.
\]

For fixed `E,f,y,η`, this is equivalent to

\[
S_t^{\text{res}}=(I-\eta_t f_tf_t^\top)E_t+
                 \eta_t f_ty_t^\top.
\]

For each value coordinate `j`:

\[
y_{t,j}-\operatorname{read}(S_t^{\text{res}},f_t)_j
=(1-\eta_t\|f_t\|_2^2)
 (y_{t,j}-\operatorname{read}(E_t,f_t)_j).
\]

Thus an address-local error is reduced when `0\le1-\eta_t\|f_t\|^2\le1`. If `\eta_t=1` and `\|f_t\|_2=1`, the addressed value is exact in real arithmetic. For any `u` with `u^\top f_t=0`, the write leaves `u^\top S_t` unchanged. None of these pointwise identities establish general memory capacity or retrieval under learned routing.

### Conditional energy bounds

For `0≤β≤1` and `\|e\|₂≤1`:

\[
\|(I-\beta ee^\top)x\|_2^2
=\|x\|_2^2-\beta(2-\beta\|e\|_2^2)(e^\top x)^2
\le\|x\|_2^2.
\]

For diagonal factors `0≤d_i≤ρ`:

\[
\|Dx\|_2^2\le\rho^2\|x\|_2^2.
\]

Therefore the fixed-coefficient vector composition obeys the same `ρ²` energy bound when rank-one erase follows diagonal decay. The Lean module lifts the two inequalities to the squared Frobenius energy of the entire key-by-value matrix by summing the columnwise bounds. It defines the unified synaptic operator as `residualWrite (rankOneErase (diagonalDecay S))`. This is still only a fixed-coefficient state-energy bound, not a complete nonlinear recurrent Jacobian result. For finite-precision implementation, sigmoid saturation, rounding and reduction order require a separate analysis.

## 3. Shared record-table consolidation

For compatible record populations with normalized nonnegative weights `a,b` (the Lean raw-moment identities require only `a+b=1`):

\[
\mu=a\mu_L+b\mu_R,
\]
\[
\sigma^2=a\sigma_L^2+b\sigma_R^2+ab(\mu_L-\mu_R)^2.
\]

This gives exact preservation of the weighted raw second moment:

\[
\sigma^2+\mu^2
=a(\sigma_L^2+\mu_L^2)+b(\sigma_R^2+\mu_R^2).
\]

For a key/value pair, covariance merges as

\[
C=aC_L+bC_R+ab(k_L-k_R)(y_L-y_R),
\]

so the weighted raw mixed moment `C+μ_k μ_y` is conserved. For equal masses at two poles `\mu-c` and `\mu+c`, the proxy centroid is `\mu` and its between-pole variance is `c²`. These statements do not recover arbitrary higher moments or the original exact sequence. The CMT two-pole log-partition is also formally collapsed from the symmetric logits `a±b+log(n/2)` to `log(n)+a+log(expCosh(b))`, and the softmax-weighted value is collapsed to `mean+contrast*expTanh(b)`. Here `expCosh` and `expTanh` are defined explicitly from exponentials, so the normalization convention is unambiguous. Merge admissibility still requires same-document adjacency, compatible identity/version and stable mass/coverage bookkeeping; those lifecycle rules are not inferred from the moment identities.

## 4. Typed source/version and bitemporal visibility

Each typed record has source ID, version ID, valid-time interval `[validFrom, validUntil)` and record-time `knownAt`. For requested source `s`, version `v`, world time `t` and as-of time `τ`:

\[
\operatorname{visible}(r;s,v,t,\tau)\iff
r.source=s\land r.version=v\land
r.validFrom\le t<r.validUntil\land r.knownAt\le\tau.
\]

This prevents use of information not yet known at query time and separates when a fact is valid from when it became available. The version parameter is explicitly requested; this predicate does not itself compute a latest-version index or prove source authenticity. The current trained WSUA source lacks verified original-token/source/version payloads; implementation and trained evaluation remain open.

## 5. Read-before-write and causal ordering

The intended event ordering is:

\[
\text{read prior state}\rightarrow\text{compute current output}
\rightarrow\text{commit current write}.
\]

An event at position `t` may read only state generated from positions `<t`. The Lean read/write identities above are algebraic and do not by themselves prove a model's actual tensor program satisfies this order. A future whole-graph proof must map every read, write, mask, target and counterfactual branch to the source and prove the prefix invariant.

## 6. Parallel execution boundary

A scan is admissible only for an input-derived affine subgraph whose coefficients are fixed independently of the state being scanned. The actual WSUA recurrence combines grouped decay, rank-one erase, state-dependent write/admission and record decisions; `D` and rank-one factors need not commute. No whole-WSUA scan theorem is stated here. The affine identities already in `PNDS.UnifiedTACOSM` are not imported as proof that this nonlinear memory transition parallelizes.

## 7. Objectives and missing semantics

The mathematical state interface must ultimately specify:
- token/input embedding and projection to address/value;
- feature, entity/relation routing and normalization;
- fast/recurrent state and workspace update, including exact step gating;
- synaptic read, two-hop refinement and readout selection;
- record admission, protection, eviction, expiry, version supersession and interval merge;
- absolute cursor, per-record coverage and pending-versus-committed semantics;
- prediction loss and exact/wrong-source/erase counterfactual losses;
- gradients, optimizer updates, serialization and restoration.

These full semantics are not yet formalized as a single `step : State → Input → State × Output` function. Whole-model formalization status is therefore **OPEN**.


## 8. One joint evidence operator (not a fusion pipeline)

The joint operator extension is specified in JOINT-OPERATOR.md and the namespace PNDS.WSUAUnified.Joint.

For one query q=(q_c,q_e,q_r), each shared record row has one base score

\[
a_i=q_c^\top\mu_{k,i}
+\lambda_e q_e^\top e_i+\lambda_r q_r^\top r_i
+\lambda_p P_i+\lambda_u U_i+\lambda_n N_i
-\lambda_I I_i+\lambda_\rho \rho_i.
\]

Its CMT poles have logits

\[
\ell_i^\pm=a_i\pm q_c^\top\delta_{k,i}+\log(m_i/2).
\]

A row is eligible only if its source/version/time contract passes, its SET retention bit is active within the shared capacity budget, and any attached LRC source handle is permitted and temporally valid. An exact-only request cannot use an anonymous row. The synaptic matrix contributes one additional candidate.

All eligible poles and the synaptic candidate share one partition function

\[
Z=\sum_{a\in\Omega}\exp(\ell_a),\quad
\pi_a=\exp(\ell_a)/Z,\quad
z=\sum_{a\in\Omega}\pi_a v_a.
\]

The same z and row-marginal probabilities drive the COG recurrent/workspace update, the synaptic update, record commitment and bounded history update. This is one state transition with one evidence posterior; it is not a series of independent FACPA/CMT/SET/LRC readers. The kernel's concrete learned maps remain parameters to be source-refined and qualified.

The Lean layer proves the equal-mass two-pole collapse and defines the shared finite evidence measure, its nonnegative normalized posterior, eligibility filtering and one-step state interface. External LRC lookup, learned SET optimality and the full PyTorch refinement remain open.


## 9. Machine-checked joint operator status

The PNDS.WSUAUnified.Joint namespace is compiled and axiom-audited in CI run [51464784451](https://github.com/FPC-effortless/pnds-lean/actions/runs/51464784451), commit 73c157636851618303bcb9de59e00d6273136580. The build passed its required module checks and no-sorry scan. Python reference suites passed 9 foundation, 12 variant-math, 24 WSUA and 8 joint-operator tests.

This confirms the definitions and theorems in the verified commit. It does not make the parameterized SystemKernel a source-refined implementation or assert that any trained checkpoint uses the complete joint operator.
