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

### Continuous additive/residual write coefficient

The branch formalizes the continuous rule

\[
S'=S+\eta f(y-\rho S^\top f)^\top,\qquad 0\le\rho\le1.
\]

For a unit address, the addressed read follows

\[
x'=(1-\eta\rho)x+\eta y.
\]

At a fixed point with nonzero gain, Lean proves

\[
\rho x^*=y.
\]

Thus for \(0<\rho<1\), the equilibrium is \(x^*=y/\rho\), not the unscaled target \(y\). At \(\rho=0\), the rule is additive and has no finite fixed point for a nonzero target; at \(\rho=1\), it is the standard residual write. The coefficient is not a target-unbiased interpolation gate. Intermediate values require an explicit target-scale convention or calibration, and bounded one-step coefficients alone do not prove convergence.

Lean contract: `synapticWriteByMix_fixed_point_scaled_target`.

### Cross-address interference

For a write at address \(f\) and a second query \(u\), the read change is

\[
\Delta\operatorname{read}(u)
=\eta(u^\top f)(y-\rho S^\top f).
\]

For each value coordinate, its magnitude factors as

\[
\left|\Delta\operatorname{read}(u)_j\right|
=|\eta|\,|u^\top f|\,|y_j-\rho(S^\top f)_j|.
\]

Orthogonal query/write directions therefore have exactly zero interference for this operator. This motivates measuring FACPA address coherence, but does not prove that learned addresses become low-coherence or that recurrent/record-mediated interference is controlled.

Lean contracts: `synapticWriteByMix_interference_factorization` and `synapticWriteByMix_orthogonal_query_invariant`.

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

A parameterized Lean `systemStep : State → Input → State × Output` now exists. It evaluates first-hop shared evidence, refines the query with COG, evaluates the same row/slot eligibility support again, builds one `JointInnovation`, calls one `jointUpdate` for a coupled recurrent/workspace/record/history/output proposal, applies the explicit synaptic decay/erase/write operator, and advances the cursor once. The `jointUpdateValid` contract requires protected and retained rows to remain unchanged and occupied and caps the proposed occupied count at the shared budget. This is a mathematical transition schema, not a concrete source-refined implementation: learned maps remain abstract, and the full trained-model refinement remains **OPEN**.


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

The system transition evaluates the same prior row/slot eligibility support twice: first at query `q1`, then at the COG-refined query `q2`. Each query evaluation has its own common partition over the synaptic candidate and eligible record poles. The two normalized atom posteriors and their reads are convexly mixed by a bounded hop coefficient. Therefore the two-hop implementation does **not** share one partition function across both hops; it uses distinct query-conditioned normalizers `Z(q1)` and `Z(q2)` over the same nominal support.

The mixed read is now made consistent with the mixed posterior by defining a posterior-conditioned value for each atom. If \(\pi_1,\pi_2\) are the two hop posteriors and \(v_1,v_2\) their query-conditioned values, then

\[
\pi_{\mathrm{mix}}(a)=(1-\alpha)\pi_1(a)+\alpha\pi_2(a),
\]

\[
v_{\mathrm{mix}}(a)=
\begin{cases}
\dfrac{(1-\alpha)\pi_1(a)v_1(a)+\alpha\pi_2(a)v_2(a)}{\pi_{\mathrm{mix}}(a)},
&\pi_{\mathrm{mix}}(a)>0,\\
0,&\pi_{\mathrm{mix}}(a)=0.
\end{cases}
\]

Lean proves the pointwise mass/value identity and hence

\[
z_{\mathrm{mix}}=\sum_a\pi_{\mathrm{mix}}(a)v_{\mathrm{mix}}(a).
\]

`JointInnovation` now carries this value map and the proof field `readIsPosteriorExpectation`. This closes the two-hop expectation identity at the mathematical innovation boundary. The mixed value is posterior-conditioned, not simply the first- or second-hop static value. The concrete PyTorch refinement must preserve this construction; that implementation obligation remains open.

The Lean layer proves equal-mass two-pole collapse, per-query shared posterior normalization, fixed-support two-hop convex mixing with a consistent mixed value map, and a parameterized product-state transition. External source-byte authentication, a concrete retention optimizer and the full PyTorch refinement remain open.


## 9. Additional transition, lifecycle and execution contracts

The current Lean revision adds explicit post-transition properties:

- protected rows remain unchanged and occupied;
- rows selected by the SET mask remain unchanged and occupied;
- the post-state occupied count remains within the same shared slot budget;
- merging adjacent half-open coverage spans preserves total covered length;
- frozen affine maps compose associatively as state transformations;
- adding a common offset to every Gibbs logit leaves its posterior unchanged;
- if every per-row retention utility estimate is within `ε` of true utility, an estimated-optimal selection has true-utility regret at most `2 × slots × ε`.

These are conditional mathematical contracts. In particular, the SET regret bound assumes a uniform per-row prediction-error bound and an optimizer that maximizes estimated utility; no learned future-use predictor has yet been shown to meet that assumption. The affine law is for frozen coefficients only and does not establish that the state-dependent WSUA recurrence admits a low-rank parallel scan. The coverage theorem is for adjacent span primitives, not the full record lifecycle.

The current `SystemKernel.makeScope` still needs a proof tying the produced `QueryScope.queryPosition` to the prior state's absolute cursor. Whole-system causal noninterference remains open.

## 9. Machine-checked joint operator status

The current Lean module and theorem audit passed CI run [51473898412](https://github.com/FPC-effortless/pnds-lean/actions/runs/51473898412), commit `edfa75acefdc9b6edae95d09c66f017b3d4a179e`. The required roots compiled, the no-`sorry` scan was clean, and the axiom-audit step completed. Python suites passed 9 foundation, 12 variant-math, 30 WSUA math and 17 joint-operator tests. The audited scope includes the mixed-write fixed-point/interference theorems, the parameterized product-state transition and the two-hop read-expectation identity. Source refinement, whole-system causality and trained-model claims remain open.

This confirms the definitions and theorems in the verified commit. It does not make the parameterized SystemKernel a source-refined implementation or assert that any trained checkpoint uses the complete joint operator.
