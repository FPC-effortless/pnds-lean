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

## 5. One finite evidence space per query evaluation

For one query, the common atom set is

\[
\Omega_t=\{\text{synaptic atom}\}
\cup\{(i,-),(i,+):i\text{ is eligible}\}.
\]

The synaptic atom is the read candidate from the one associative matrix. Record atoms are the CMT poles from the same shared table. At each query evaluation, all candidates use one partition:

\[
Z(q)=\sum_{a\in\Omega_t}\exp(\ell_q(a)),\qquad
\pi_q(a)=\frac{\exp(\ell_q(a))}{Z(q)}.
\]

Lean proves the sentinel synaptic atom makes each partition strictly positive, the posterior is nonnegative and normalized, and an ineligible or unretained row receives zero probability. There is no separately normalized FACPA, CMT, SET or LRC reader within a single query evaluation.

The parameterized `systemStep` is two-hop. It evaluates the shared support at `q1`, forms a first read, refines the query to `q2`, and evaluates the same row/slot eligibility support again. Support identity follows from `atomEligible_evidenceAtQuery`, but the two query evaluations have distinct partition functions `Z(q1)` and `Z(q2)`. The gate then mixes the two normalized posteriors and their reads by a convex coefficient. It is inaccurate to describe this as one normalizer shared across both hops.

To preserve the expectation identity when atom values are query-dependent, the formalization defines a posterior-conditioned mixed value for every atom:

\[
v_{\mathrm{mix}}(a)=
\frac{(1-\alpha)\pi_1(a)v_1(a)+\alpha\pi_2(a)v_2(a)}
{(1-\alpha)\pi_1(a)+\alpha\pi_2(a)}
\]

when the mixed mass is positive, and zero when that mass is zero. Lean proves that multiplying this value by the mixed posterior recovers the two hop-weighted value contributions, and that the sum over atoms equals the convexly mixed read. `JointInnovation` stores the resulting value map and carries the proof field `readIsPosteriorExpectation`.

This closes the expectation identity as an exact-real mathematical contract. The value map is conditional on the mixed posterior; it is not a static value shared unchanged by both hops. A concrete runtime must compute or faithfully refine this value map. Source-level implementation correspondence remains open.

## 6. One parameterized product-state transition

`SystemKernel` supplies the learned maps and proof contracts. `systemStep` binds them into one transition:

\[
\begin{aligned}
q_1&=\mathcal Q(r_t,W_t,x_t),\\
E_1&=\operatorname{Evidence}(q_1,\mathcal M_t),\\
z_1&=\operatorname{JointRead}(E_1),\\
q_2&=\operatorname{COGRefine}(q_1,z_1),\\
E_2&=\operatorname{EvidenceAtQuery}(E_1,q_2),\\
\mathcal I_t&=\operatorname{MixHops}(E_1,E_2,\alpha),\\
P_t&=\operatorname{JointUpdate}(\mathcal M_t,x_t,\mathcal I_t),\\
S_{t+1}&=\operatorname{DecayEraseWrite}(S_t,q_2,x_t,\mathcal I_t),\\
\mathcal M_{t+1}&=(P_t.r,P_t.W,S_{t+1},P_t.R,P_t.H,p_t+1).
\end{aligned}
\]

The non-synaptic coordinates—recurrent state, workspace, shared cells, occupied bits, history and output—are proposed by one `jointUpdate` product-state function, not separate COG/record/history/decoder callbacks. The synaptic coordinate is updated explicitly by the ordered decay → erase → continuous-write operator. `jointUpdateValid` requires protected and retained rows to remain unchanged and occupied and caps the proposed occupied-row count at the same retention budget. `systemStep_advances_one_event` proves a one-event cursor advance.

This is stronger than separate subsystem update callbacks, but it remains a parameterized mathematical interface. The projections, gates, score/value maps and product-state updater are not yet refined to the actual trained PyTorch graph. It also does not prove complete nonlinear contraction or whole-system causal noninterference.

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

The formal status is **CI-verified parameterized product-state schema with exact component algebra**, not a source-refined or trained unified WSUA model. Mixed-write fixed points, cross-address interference and two-hop posterior/read expectation consistency now have exact Lean contracts; whole-system causality, nonlinear stability, implementation refinement and compute advantage remain open.
