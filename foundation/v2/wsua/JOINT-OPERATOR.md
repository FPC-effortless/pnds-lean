# WSUA Unified — one joint mathematical operator

**Variant:** `WSUA-UNIFIED-MATH-001`  
**Formal namespace:** `PNDS.WSUAUnified.Joint`  
**Implementation lineage:** `FPC-effortless/woyengi-research-evidence/research/SUA-WD1-ALIGNED-001`

## 1. Architectural rule

COG, FACPA, CMT, SET, WD-1 synaptic plasticity and LRC are not independent memory banks, serial processors, or separately normalized readers. They are mathematical roles in one shared state transition.

The shared state is

\[
\mathcal M_t=(r_t,W_t,S_t,R_t,H_t,p_t),
\]

where `r_t` and `W_t` are recurrent/workspace coordinates, `S_t` is the one associative matrix, `R_t` is the one finite typed/moment record table, `H_t` contains bounded per-row statistics, and `p_t` is the absolute cursor. No separate FACPA/CMT/SET/LRC state is permitted by this model.

## 2. One address and one score

COG's current state and the present input produce one factorized query:

\[
q_t=(q_t^c,q_t^e,q_t^r)
  =\mathcal Q_\theta(r_t,W_t,x_t).
\]

For a shared row `i`, FACPA's address contribution is

\[
a_i^{\mathrm{FACPA}}
  =(q_t^e)^\top e_i+(q_t^r)^\top r_i.
\]

This is one scalar score term on the same row. Its exponential factorizes exactly:

\[
e^{a_i^{\mathrm{FACPA}}}
=e^{(q_t^e)^\top e_i}e^{(q_t^r)^\top r_i}.
\]

The row's common base logit is

\[
\begin{aligned}
a_i={}&(q_t^c)^\top\mu_{k,i}
+\lambda_e(q_t^e)^\top e_i
+\lambda_r(q_t^r)^\top r_i\\
&+\lambda_p P_i+\lambda_u U_i+\lambda_n N_i
-\lambda_I I_i+\lambda_\rho \rho_i.
\end{aligned}
\]

Here the last five terms are bounded history statistics: priority, use, novelty, interference and retention. They are not a separate SET score or a separate COG controller. They contribute to the same row logit and retention utility.

## 3. CMT is the representation of a row, not another archive

A compressed cell stores one centroid and one contrast:

\[
(\mu_k,\delta_k,\mu_v,\delta_v,m).
\]

It represents two symmetric poles in the same coordinates:

\[
k_i^\pm=\mu_{k,i}\pm\delta_{k,i},\qquad
v_i^\pm=\mu_{v,i}\pm\delta_{v,i}.
\]

Their shared logits are

\[
\ell_i^\pm
=a_i\pm(q_t^c)^\top\delta_{k,i}+\log(m_i/2).
\]

The Lean theorem `cmt_cell_log_partition` proves the equal-mass collapse:

\[
\log(e^{\ell_i^+}+e^{\ell_i^-})
=\log m_i+a_i+\log\cosh((q_t^c)^\top\delta_{k,i}).
\]

The value averaged under those two pole weights is

\[
\mu_{v,i}+\delta_{v,i}
\tanh((q_t^c)^\top\delta_{k,i}),
\]

proved coordinatewise by `cmt_cell_value_collapse`. Thus the poles are an exact internal representation of one cell. They are not two extra memory stores. Unequal masses, higher-order moments and arbitrary merges need separate derivations.

## 4. SET and LRC constrain the same support

A record pole may enter the common evidence support only if its row is occupied, retained under the shared slot budget, and valid for the requested source, version and time.

SET is represented by one retention choice `keep_i` subject to:

\[
\begin{aligned}
&\text{protected}_i\Rightarrow\text{keep}_i,\\
&\text{keep}_i\Rightarrow\text{occupied}_i,\\
&\sum_i\mathbf 1[\text{keep}_i]\le B.
\end{aligned}
\]

The Lean predicate `retentionFeasible` and its budget/protection theorems encode these invariants.

LRC does not add a second neural memory. The same row may carry an optional source handle containing source/version identity, digest, tokenizer revision, token interval, availability time and permission. A handle must agree with the row's source/version, have a valid nonempty interval, be available as of the query time and be permitted. An exact-only query cannot use an anonymous row.

Important limitation: these Lean predicates formalize the metadata contract; they do not verify actual source bytes or implement an external posting index. The authentic LRC reader experiment is a separate bounded extractive-reader study. External source registration, digest readback, indexed lookup, transfer accounting and source-exclusive WSUA recall remain open integration work.

## 5. One finite evidence measure and one normalizer

The common atom set is

\[
\Omega_t=\{\text{synaptic atom}\}
\cup\{(i,-),(i,+):i\text{ is eligible}\}.
\]

The synaptic atom is the read from the one shared associative matrix. Record atoms are the CMT poles from the same shared table. All atoms compete in one partition function:

\[
Z_t=\sum_{a\in\Omega_t}e^{\ell_t(a)},\qquad
\pi_t(a)=\frac{e^{\ell_t(a)}}{Z_t}.
\]

The shared read is

\[
z_t=\sum_{a\in\Omega_t}\pi_t(a)v_t(a).
\]

Lean proves that the sentinel synaptic atom makes `Z_t>0`, that posterior weights are nonnegative, and that their sum is exactly one. An ineligible or unretained row receives zero probability. There is no separately normalized FACPA read, CMT read, SET read or LRC read.

## 6. One state transition

`SystemKernel` supplies the learned maps (projections, gates, recurrence and decoder), while `systemStep` binds them into one mathematical operation:

\[
\begin{aligned}
q_t&=\mathcal Q(r_t,W_t,x_t),\\
\pi_t&=\operatorname{Gibbs}(q_t,\mathcal M_t,\text{one shared support}),\\
z_t&=\sum_a\pi_t(a)v_t(a),\\
(r_{t+1},W_{t+1})&=\mathcal C(r_t,W_t,x_t,z_t),\\
S_{t+1}&=\mathcal P(S_t,q_t,x_t,z_t),\\
(R_{t+1},H_{t+1})&=\mathcal L(R_t,H_t,q_t,x_t,\pi_t,z_t),\\
p_{t+1}&=p_t+1.
\end{aligned}
\]

The same `q_t`, `π_t` and `z_t` feed recurrence, synaptic plasticity, record commitment and history adaptation. `systemStep_advances_one_event` proves the cursor advances exactly once. The maps are evaluated from the same prior state; the architecture's read-before-write rule remains mandatory.

This is the formal joint-operator interface. It is not yet a source-to-Lean proof of every PyTorch gate, nor evidence that all these learned paths contribute causally in a trained checkpoint.

## 7. What is not a runtime memory component

- **WACM / GraphOpt:** semantics-preserving rewrites and execution policies for this operator. They must prove state/output equivalence before any speed claim.
- **Y geometry / alternative arithmetic:** candidate coordinate representations for the same state and score. A change of coordinates must preserve the declared inner products, moments and update semantics, or be treated as a new numerical approximation with its own error bound.
- **Veritas:** the proof, test and audit system. It verifies the operator; it is not an additional cognitive memory.

## 8. Required next proofs and qualification

1. Prove the concrete learned query, workspace and decoder maps refine the source-bound WSUA code.
2. Specify the retention optimizer, not just its feasible set: optimality, tie-breaking, protected overflow and eviction stability.
3. Prove complete record merge conservation for mass, centroid, variance, covariance, source, version, interval and coverage.
4. Add LRC's real digest/index lookup and prove source-byte, tokenizer-offset, permission and strict-prefix correspondence.
5. Prove causal read-before-write for all branches and counterfactuals.
6. Prove the complete nonlinear recurrence's stability and the legal scan boundary; no affine-scan claim follows from isolated affine subexpressions.
7. Prove a source-matched refinement for gradients, optimizer state, finite precision, checkpoint restoration and chunk boundaries.
8. Establish learned contribution using independent true/wrong/absent/sham/erase/restore/bystander controls and free-generation exact-source recall.
9. Measure physical bytes, training cost, prefill, decode and cost per successful task. No algebraic identity alone is a speedup.

The formal status is therefore **joint operator schema with several exact component theorems**, not a completed or trained unified WSUA model.
