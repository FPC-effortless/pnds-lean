import Mathlib

/-!
# WSUA Unified: exact-real operator contracts

This module formalizes only mathematical operators explicitly specified for the
unified WSUA candidate. It does not claim that the candidate's complete PyTorch
graph, trained behavior, floating-point execution, memory capacity, or speed
has been proved.

State orientation is key-by-value: S maps key coordinates to value coordinates.
A query q reads Sᵀq. A write along address f changes S by
  η f (y - Sᵀ f)ᵀ.
The record table is bounded by its Fin-indexed slot count. Source/version and
valid-time predicates are contracts for the proposed typed record schema, not
claims that the currently trained checkpoint already stores those fields.
-/

namespace PNDS.WSUAUnified

abbrev Vec (n : Nat) := Fin n → ℝ
abbrev SynMatrix (keyDim valueDim : Nat) := Fin keyDim → Fin valueDim → ℝ

/-- A frozen affine state transition x ↦ A x + b. State-dependent
    coefficient generation is deliberately outside this definition. -/
structure AffineTransition (n : Nat) where
  linear : (Vec n) →ₗ[ℝ] Vec n
  offset : Vec n

def affineApply {n : Nat} (T : AffineTransition n) (x : Vec n) : Vec n :=
  T.linear x + T.offset

/-- Sequential composition: outer after inner. -/
def affineCompose {n : Nat} (outer inner : AffineTransition n) :
    AffineTransition n :=
  { linear := outer.linear.comp inner.linear
    offset := outer.linear inner.offset + outer.offset }

theorem affineCompose_apply {n : Nat}
    (outer inner : AffineTransition n) (x : Vec n) :
    affineApply (affineCompose outer inner) x =
      affineApply outer (affineApply inner x) := by
  simp [affineApply, affineCompose, LinearMap.comp_apply, add_assoc]

/-- Frozen affine maps compose associatively. This is necessary for a
    parallel scan, but does not prove that WSUA's state-dependent gates
    can be frozen or that low-rank factors remain bounded under composition. -/
theorem affineCompose_assoc_apply {n : Nat}
    (a b c : AffineTransition n) (x : Vec n) :
    affineApply (affineCompose a (affineCompose b c)) x =
      affineApply (affineCompose (affineCompose a b) c) x := by
  simp [affineApply, affineCompose, LinearMap.comp_apply, map_add, add_assoc]

def vadd {n : Nat} (x y : Vec n) : Vec n := fun i => x i + y i
def vsub {n : Nat} (x y : Vec n) : Vec n := fun i => x i - y i
def vsmul {n : Nat} (a : ℝ) (x : Vec n) : Vec n := fun i => a * x i

def dot {n : Nat} (x y : Vec n) : ℝ := ∑ i, x i * y i

theorem dot_comm {n : Nat} (x y : Vec n) : dot x y = dot y x := by
  unfold dot
  apply Finset.sum_congr rfl
  intro i hi
  ring

theorem dot_add_right {n : Nat} (x y z : Vec n) :
    dot x (vadd y z) = dot x y + dot x z := by
  simp [dot, vadd, Finset.sum_add_distrib, mul_add]

theorem dot_sub_right {n : Nat} (x y z : Vec n) :
    dot x (vsub y z) = dot x y - dot x z := by
  simp [dot, vsub, Finset.sum_sub_distrib, mul_sub]

theorem dot_smul_right {n : Nat} (x : Vec n) (a : ℝ) (y : Vec n) :
    dot x (vsmul a y) = a * dot x y := by
  unfold dot vsmul
  calc
    (∑ i, x i * (a * y i)) = ∑ i, a * (x i * y i) := by
      apply Finset.sum_congr rfl
      intro i hi
      ring
    _ = a * ∑ i, x i * y i := by
      rw [Finset.mul_sum]

theorem dot_add_left {n : Nat} (x y z : Vec n) :
    dot (vadd x y) z = dot x z + dot y z := by
  calc
    dot (vadd x y) z = dot z (vadd x y) := dot_comm _ _
    _ = dot z x + dot z y := dot_add_right _ _ _
    _ = dot x z + dot y z := by rw [dot_comm z x, dot_comm z y]

theorem dot_sub_left {n : Nat} (x y z : Vec n) :
    dot (vsub x y) z = dot x z - dot y z := by
  calc
    dot (vsub x y) z = dot z (vsub x y) := dot_comm _ _
    _ = dot z x - dot z y := dot_sub_right _ _ _
    _ = dot x z - dot y z := by rw [dot_comm z x, dot_comm z y]

theorem dot_smul_left {n : Nat} (a : ℝ) (x y : Vec n) :
    dot (vsmul a x) y = a * dot x y := by
  calc
    dot (vsmul a x) y = dot y (vsmul a x) := dot_comm _ _
    _ = a * dot y x := dot_smul_right _ _ _
    _ = a * dot x y := by rw [dot_comm y x]

theorem dot_self_nonneg {n : Nat} (x : Vec n) : 0 ≤ dot x x := by
  unfold dot
  apply Finset.sum_nonneg
  intro i hi
  simpa [pow_two] using sq_nonneg (x i)

/-- Read a key-addressed associative matrix: the returned vector is Sᵀq. -/
def synRead {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (q : Vec keyDim) : Vec valueDim :=
  fun j => dot q (fun i => S i j)

/-- Predictive-residual write in key-by-value orientation.
    This is an opt-in candidate replacement, not the current trained default. -/
def residualWrite {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) : SynMatrix keyDim valueDim :=
  fun i j => S i j + η * (y j - synRead S f j) * f i

/-- A rank-one residual write changes every query only through its projection
    onto the write direction. -/
theorem synRead_residualWrite {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (f u : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) (j : Fin valueDim) :
    synRead (residualWrite S f y η) u j =
      synRead S u j + η * dot u f * (y j - synRead S f j) := by
  change
    (∑ i, u i * (S i j + η * (y j - dot f (fun k => S k j)) * f i)) =
      (∑ i, u i * S i j) +
        η * (∑ i, u i * f i) * (y j - (∑ i, f i * S i j))
  let δ : ℝ := y j - (∑ i, f i * S i j)
  have hsum :
      (∑ i, u i * (η * δ * f i)) = η * dot u f * δ := by
    calc
      (∑ i, u i * (η * δ * f i)) =
          ∑ i, (η * δ) * (u i * f i) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
      _ = (η * δ) * dot u f := by
            unfold dot
            rw [← Finset.mul_sum]
      _ = η * dot u f * δ := by ring
  calc
    (∑ i, u i * (S i j + η * δ * f i)) =
        (∑ i, u i * S i j) + (∑ i, u i * (η * δ * f i)) := by
          rw [← Finset.sum_add_distrib]
          apply Finset.sum_congr rfl
          intro i hi
          ring
    _ = (∑ i, u i * S i j) + η * dot u f * δ := by rw [hsum]
    _ = (∑ i, u i * S i j) + η * dot u f *
          (y j - (∑ i, f i * S i j)) := by rfl

/-- The write error at its own address is multiplied by (1 - η‖f‖²).
    This is exact over ℝ. -/
theorem residualWrite_error {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) (j : Fin valueDim) :
    y j - synRead (residualWrite S f y η) f j =
      (1 - η * dot f f) * (y j - synRead S f j) := by
  calc
    y j - synRead (residualWrite S f y η) f j =
        y j - (synRead S f j + η * dot f f *
          (y j - synRead S f j)) := by
            rw [synRead_residualWrite]
    _ = (1 - η * dot f f) * (y j - synRead S f j) := by ring

/-- Unit-norm, unit-strength residual write recovers the written value exactly
    at its own address in exact real arithmetic. -/
theorem residualWrite_exact_on_unit_address {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) (j : Fin valueDim)
    (hη : η = 1) (hunit : dot f f = 1) :
    synRead (residualWrite S f y η) f j = y j := by
  rw [hη]
  have herror := residualWrite_error S f y 1 j
  rw [hunit] at herror
  simp at herror
  linarith

/-- A query orthogonal to the write direction is unchanged by a residual write. -/
theorem residualWrite_preserves_orthogonal_query {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (f u : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) (j : Fin valueDim)
    (horth : dot u f = 0) :
    synRead (residualWrite S f y η) u j = synRead S u j := by
  rw [synRead_residualWrite]
  rw [horth]
  ring

/-- If the residual gain lies in [0,1], the address-local prediction error
    cannot increase. This is not a claim about full-model gradients. -/
theorem residualWrite_error_contract {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) (j : Fin valueDim)
    (hlo : 0 ≤ 1 - η * dot f f) (hhi : 1 - η * dot f f ≤ 1) :
    |y j - synRead (residualWrite S f y η) f j| ≤
      |y j - synRead S f j| := by
  rw [residualWrite_error, abs_mul]
  have hfactor : |1 - η * dot f f| ≤ 1 := by
    rw [abs_of_nonneg hlo]
    exact hhi
  calc
    |1 - η * dot f f| * |y j - synRead S f j| ≤
        1 * |y j - synRead S f j| :=
          mul_le_mul_of_nonneg_right hfactor (abs_nonneg _)
    _ = |y j - synRead S f j| := by ring

/-- Symmetric rank-one erase/retain operator (I - βeeᵀ)x. -/
def rankOneErase {n : Nat} (e x : Vec n) (β : ℝ) : Vec n :=
  fun i => x i - β * dot e x * e i

/-- Exact energy identity for the symmetric rank-one erase. -/
theorem rankOneErase_energy {n : Nat} (e x : Vec n) (β : ℝ) :
    dot (rankOneErase e x β) (rankOneErase e x β) =
      dot x x - β * (2 - β * dot e e) * (dot e x) ^ 2 := by
  let c : ℝ := β * dot e x
  change dot (vsub x (vsmul c e)) (vsub x (vsmul c e)) =
      dot x x - β * (2 - β * dot e e) * (dot e x) ^ 2
  calc
    dot (vsub x (vsmul c e)) (vsub x (vsmul c e)) =
        dot x x - dot x (vsmul c e) -
          dot (vsmul c e) x + dot (vsmul c e) (vsmul c e) := by
            rw [dot_sub_left, dot_sub_right, dot_sub_right]
            ring
    _ = dot x x - c * dot x e - c * dot e x +
          c * (c * dot e e) := by
            simp only [dot_smul_right, dot_smul_left]
    _ = dot x x - β * (2 - β * dot e e) * (dot e x) ^ 2 := by
          dsimp [c]
          rw [dot_comm x e]
          ring

/-- For a normalized erase direction and β∈[0,1], rank-one erasure
    is non-expansive in Euclidean energy. -/
theorem rankOneErase_nonexpansive {n : Nat}
    (e x : Vec n) (β : ℝ)
    (hβ : 0 ≤ β ∧ β ≤ 1) (he : dot e e ≤ 1) :
    dot (rankOneErase e x β) (rankOneErase e x β) ≤ dot x x := by
  rw [rankOneErase_energy]
  have he0 : 0 ≤ dot e e := dot_self_nonneg e
  have hβe : β * dot e e ≤ 1 := by nlinarith
  have hcoef : 0 ≤ β * (2 - β * dot e e) := by nlinarith
  have hterm : 0 ≤ β * (2 - β * dot e e) * (dot e x) ^ 2 :=
    mul_nonneg hcoef (sq_nonneg (dot e x))
  linarith

/-- Diagonal grouped decay, represented coordinatewise. -/
def diagonalDecay {n : Nat} (d : Fin n → ℝ) (x : Vec n) : Vec n :=
  fun i => d i * x i

/-- Coordinatewise decay factors bounded by ρ contract squared Euclidean
    energy by at most ρ². -/
theorem diagonalDecay_energy_bound {n : Nat}
    (d : Fin n → ℝ) (x : Vec n) (ρ : ℝ)
    (hρ : 0 ≤ ρ)
    (hd0 : ∀ i, 0 ≤ d i)
    (hdρ : ∀ i, d i ≤ ρ) :
    dot (diagonalDecay d x) (diagonalDecay d x) ≤
      ρ ^ 2 * dot x x := by
  unfold dot diagonalDecay
  have hsum :
      (∑ i : Fin n, (d i * x i) * (d i * x i)) ≤
        ∑ i : Fin n, ρ ^ 2 * (x i * x i) := by
    apply Finset.sum_le_sum
    intro i hi
    have hd2 : (d i) ^ 2 ≤ ρ ^ 2 := by nlinarith [hd0 i, hdρ i, hρ]
    have hx2 : 0 ≤ (x i) ^ 2 := sq_nonneg (x i)
    calc
      (d i * x i) * (d i * x i) = (d i) ^ 2 * (x i) ^ 2 := by ring
      _ ≤ ρ ^ 2 * (x i) ^ 2 :=
        mul_le_mul_of_nonneg_right hd2 hx2
      _ = ρ ^ 2 * (x i * x i) := by ring
  calc
    (∑ i : Fin n, (d i * x i) * (d i * x i)) ≤
        ∑ i : Fin n, ρ ^ 2 * (x i * x i) := hsum
    _ = ρ ^ 2 * ∑ i : Fin n, x i * x i := by
        simp [Finset.mul_sum]

/-- Composition of grouped diagonal decay followed by symmetric rank-one
    erasure. This bounds state energy, not information loss or recall error. -/
theorem decay_then_erase_energy_bound {n : Nat}
    (d : Fin n → ℝ) (x e : Vec n) (ρ β : ℝ)
    (hρ : 0 ≤ ρ)
    (hd0 : ∀ i, 0 ≤ d i)
    (hdρ : ∀ i, d i ≤ ρ)
    (hβ : 0 ≤ β ∧ β ≤ 1)
    (he : dot e e ≤ 1) :
    dot (rankOneErase e (diagonalDecay d x) β)
        (rankOneErase e (diagonalDecay d x) β) ≤
      ρ ^ 2 * dot x x := by
  calc
    dot (rankOneErase e (diagonalDecay d x) β)
        (rankOneErase e (diagonalDecay d x) β) ≤
        dot (diagonalDecay d x) (diagonalDecay d x) :=
      rankOneErase_nonexpansive e (diagonalDecay d x) β hβ he
    _ ≤ ρ ^ 2 * dot x x :=
      diagonalDecay_energy_bound d x ρ hρ hd0 hdρ

/-- Squared Frobenius energy of a key-by-value associative matrix. -/
def matrixFrobeniusSq {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) : ℝ :=
  ∑ j, dot (fun i => S i j) (fun i => S i j)

/-- Apply grouped diagonal retention on the key-coordinate (row) axis. -/
def leftDiagonalDecay {keyDim valueDim : Nat}
    (d : Fin keyDim → ℝ) (S : SynMatrix keyDim valueDim) :
    SynMatrix keyDim valueDim :=
  fun i j => d i * S i j

/-- Apply symmetric rank-one erasure to every value column of the matrix. -/
def leftRankOneErase {keyDim valueDim : Nat}
    (e : Vec keyDim) (S : SynMatrix keyDim valueDim) (β : ℝ) :
    SynMatrix keyDim valueDim :=
  fun i j => S i j - β * dot e (fun k => S k j) * e i

theorem leftDiagonalDecay_frobenius_bound {keyDim valueDim : Nat}
    (d : Fin keyDim → ℝ) (S : SynMatrix keyDim valueDim) (ρ : ℝ)
    (hρ : 0 ≤ ρ)
    (hd0 : ∀ i, 0 ≤ d i)
    (hdρ : ∀ i, d i ≤ ρ) :
    matrixFrobeniusSq (leftDiagonalDecay d S) ≤
      ρ ^ 2 * matrixFrobeniusSq S := by
  unfold matrixFrobeniusSq
  have hsum :
      (∑ j : Fin valueDim,
        dot (fun i => d i * S i j) (fun i => d i * S i j)) ≤
        ∑ j : Fin valueDim, ρ ^ 2 * dot (fun i => S i j) (fun i => S i j) := by
    apply Finset.sum_le_sum
    intro j hj
    have hcol := diagonalDecay_energy_bound d (fun i => S i j) ρ hρ hd0 hdρ
    simpa [diagonalDecay] using hcol
  calc
    (∑ j : Fin valueDim,
      dot (fun i => d i * S i j) (fun i => d i * S i j)) ≤
        ∑ j : Fin valueDim, ρ ^ 2 * dot (fun i => S i j) (fun i => S i j) := hsum
    _ = ρ ^ 2 * ∑ j : Fin valueDim,
        dot (fun i => S i j) (fun i => S i j) := by
          simp [Finset.mul_sum]

theorem leftRankOneErase_frobenius_nonexpansive {keyDim valueDim : Nat}
    (e : Vec keyDim) (S : SynMatrix keyDim valueDim) (β : ℝ)
    (hβ : 0 ≤ β ∧ β ≤ 1) (he : dot e e ≤ 1) :
    matrixFrobeniusSq (leftRankOneErase e S β) ≤ matrixFrobeniusSq S := by
  unfold matrixFrobeniusSq
  apply Finset.sum_le_sum
  intro j hj
  have hcol := rankOneErase_nonexpansive e (fun i => S i j) β hβ he
  simpa [leftRankOneErase, rankOneErase] using hcol

/-- The single pre-write memory transform used by the unified synaptic
    operator: grouped decay followed by a symmetric rank-one erase. -/
def synapticPrecondition {keyDim valueDim : Nat}
    (d : Fin keyDim → ℝ) (e : Vec keyDim)
    (S : SynMatrix keyDim valueDim) (β : ℝ) :
    SynMatrix keyDim valueDim :=
  leftRankOneErase e (leftDiagonalDecay d S) β

/-- Frobenius-energy bound for the fixed-coefficient pre-write transform. -/
theorem synapticPrecondition_frobenius_bound {keyDim valueDim : Nat}
    (d : Fin keyDim → ℝ) (e : Vec keyDim)
    (S : SynMatrix keyDim valueDim) (ρ β : ℝ)
    (hρ : 0 ≤ ρ)
    (hd0 : ∀ i, 0 ≤ d i)
    (hdρ : ∀ i, d i ≤ ρ)
    (hβ : 0 ≤ β ∧ β ≤ 1)
    (he : dot e e ≤ 1) :
    matrixFrobeniusSq (synapticPrecondition d e S β) ≤
      ρ ^ 2 * matrixFrobeniusSq S := by
  calc
    matrixFrobeniusSq (synapticPrecondition d e S β) ≤
        matrixFrobeniusSq (leftDiagonalDecay d S) :=
      leftRankOneErase_frobenius_nonexpansive e (leftDiagonalDecay d S) β hβ he
    _ ≤ ρ ^ 2 * matrixFrobeniusSq S :=
      leftDiagonalDecay_frobenius_bound d S ρ hρ hd0 hdρ

/-- Exact decomposition of residual writing into a rank-one post-erase
    along f followed by the ordinary additive write. -/
theorem residualWrite_postErase_additive {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) (i : Fin keyDim) (j : Fin valueDim) :
    residualWrite S f y η i j =
      rankOneErase f (fun k => S k j) η i + η * y j * f i := by
  simp [residualWrite, rankOneErase, synRead]
  ring

/-- One continuous synaptic write operation. The residual-mix coefficient
    interpolates between the trained additive endpoint (0) and the
    predictive-residual endpoint (1) without creating another matrix. -/
def synapticWriteByMix {keyDim valueDim : Nat}
    (mix : ℝ) (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) : SynMatrix keyDim valueDim :=
  fun i j => S i j + η * (y j - mix * synRead S f j) * f i

theorem synapticWriteByMix_as_residualTarget {keyDim valueDim : Nat}
    (mix : ℝ) (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) :
    synapticWriteByMix mix S f y η =
      residualWrite S f (fun j => y j + (1 - mix) * synRead S f j) η := by
  funext i j
  change
    S i j + η * (y j - mix * synRead S f j) * f i =
      S i j + η *
        ((y j + (1 - mix) * synRead S f j) - synRead S f j) * f i
  ring

theorem synapticWriteByMix_additive_endpoint {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) :
    synapticWriteByMix 0 S f y η =
      (fun i j => S i j + η * f i * y j) := by
  funext i j
  simp [synapticWriteByMix, synRead]
  ring

theorem synapticWriteByMix_residual_endpoint {keyDim valueDim : Nat}
    (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) :
    synapticWriteByMix 1 S f y η = residualWrite S f y η := by
  funext i j
  simp [synapticWriteByMix, residualWrite, synRead]

theorem synRead_synapticWriteByMix {keyDim valueDim : Nat}
    (mix : ℝ) (S : SynMatrix keyDim valueDim)
    (f u : Vec keyDim) (y : Vec valueDim) (η : ℝ)
    (j : Fin valueDim) :
    synRead (synapticWriteByMix mix S f y η) u j =
      synRead S u j +
        η * dot u f * (y j - mix * synRead S f j) := by
  rw [synapticWriteByMix_as_residualTarget]
  calc
    synRead (residualWrite S f
        (fun k => y k + (1 - mix) * synRead S f k) η) u j =
        synRead S u j +
          η * dot u f *
            ((y j + (1 - mix) * synRead S f j) - synRead S f j) :=
      synRead_residualWrite S f u
        (fun k => y k + (1 - mix) * synRead S f k) η j
    _ = synRead S u j +
        η * dot u f * (y j - mix * synRead S f j) := by ring

theorem synapticWriteByMix_convex_endpoints {keyDim valueDim : Nat}
    (mix : ℝ) (S : SynMatrix keyDim valueDim) (f : Vec keyDim)
    (y : Vec valueDim) (η : ℝ) (i : Fin keyDim) (j : Fin valueDim) :
    synapticWriteByMix mix S f y η i j =
      (1 - mix) *
        (synapticWriteByMix 0 S f y η i j) +
      mix * (synapticWriteByMix 1 S f y η i j) := by
  simp [synapticWriteByMix, residualWrite, synRead]
  ring

theorem synapticWriteByMix_oldReadCoefficient_bounds
    {keyDim valueDim : Nat}
    (mix gain : ℝ) (f : Vec keyDim)
    (hmix0 : 0 ≤ mix) (hmix1 : mix ≤ 1)
    (hgain0 : 0 ≤ gain)
    (hgainNorm : gain * dot f f ≤ 1) :
    0 ≤ 1 - gain * mix * dot f f ∧
      1 - gain * mix * dot f f ≤ 1 := by
  have hnorm : 0 ≤ dot f f := dot_self_nonneg f
  have hprod : 0 ≤ gain * dot f f := mul_nonneg hgain0 hnorm
  have hbound : gain * mix * dot f f ≤ 1 := by
    have hmul := mul_le_mul_of_nonneg_left hmix1 hprod
    nlinarith
  constructor <;> nlinarith

theorem synapticWriteByMix_address_read
    {keyDim valueDim : Nat}
    (mix : ℝ) (S : SynMatrix keyDim valueDim)
    (f : Vec keyDim) (y : Vec valueDim) (η : ℝ)
    (j : Fin valueDim) :
    synRead (synapticWriteByMix mix S f y η) f j =
      (1 - η * mix * dot f f) * synRead S f j +
        η * dot f f * y j := by
  rw [synRead_synapticWriteByMix]
  ring

/-- The effect of one mixed write on another query is exactly its address
    overlap times the residual-like write payload. This exposes the precise
    cross-memory interference coefficient. -/
theorem synapticWriteByMix_interference_factorization
    {keyDim valueDim : Nat}
    (mix : ℝ) (S : SynMatrix keyDim valueDim)
    (f u : Vec keyDim) (y : Vec valueDim) (η : ℝ)
    (j : Fin valueDim) :
    |synRead (synapticWriteByMix mix S f y η) u j - synRead S u j| =
      |η| * |dot u f| * |y j - mix * synRead S f j| := by
  calc
    |synRead (synapticWriteByMix mix S f y η) u j - synRead S u j| =
        |η * dot u f * (y j - mix * synRead S f j)| := by
          rw [synRead_synapticWriteByMix]
          congr 1
          ring
    _ = |η| * |dot u f| * |y j - mix * synRead S f j| := by
          simp only [abs_mul]

/-- Orthogonal query directions are unaffected by a mixed write, not merely
    by the residual-write endpoint. -/
theorem synapticWriteByMix_orthogonal_query_invariant
    {keyDim valueDim : Nat}
    (mix : ℝ) (S : SynMatrix keyDim valueDim)
    (f u : Vec keyDim) (y : Vec valueDim) (η : ℝ)
    (horth : dot u f = 0) :
    synRead (synapticWriteByMix mix S f y η) u =
      synRead S u := by
  funext j
  rw [synRead_synapticWriteByMix]
  simp [horth]

/-- For a unit address, every nonzero-gain fixed point of the mixed write
    satisfies mix * recalled_value = target. Thus intermediate mix values
    do not generally estimate the unscaled target; only mix = 1 has the
    intended residual-write fixed point for arbitrary nonzero targets. -/
theorem synapticWriteByMix_fixed_point_scaled_target
    {keyDim valueDim : Nat}
    (mix η : ℝ) (S : SynMatrix keyDim valueDim)
    (f : Vec keyDim) (y : Vec valueDim)
    (j : Fin valueDim)
    (hunit : dot f f = 1) (hη : η ≠ 0)
    (hfixed :
      synRead (synapticWriteByMix mix S f y η) f j =
        synRead S f j) :
    mix * synRead S f j = y j := by
  have hstep := synapticWriteByMix_address_read mix S f y η j
  rw [hunit, hfixed] at hstep
  have hzero :
      η * (y j - mix * synRead S f j) = 0 := by
    nlinarith [hstep]
  rcases mul_eq_zero.mp hzero with heta | hres
  · exact False.elim (hη heta)
  · linarith


theorem synapticPrecondition_frobenius_nonexpansive
    {keyDim valueDim : Nat}
    (d : Fin keyDim → ℝ) (e : Vec keyDim)
    (S : SynMatrix keyDim valueDim) (ρ β : ℝ)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (hd0 : ∀ i, 0 ≤ d i) (hdρ : ∀ i, d i ≤ ρ)
    (hβ : 0 ≤ β ∧ β ≤ 1) (he : dot e e ≤ 1) :
    matrixFrobeniusSq (synapticPrecondition d e S β) ≤
      matrixFrobeniusSq S := by
  have h := synapticPrecondition_frobenius_bound
    d e S ρ β hρ0 hd0 hdρ hβ he
  have hS : 0 ≤ matrixFrobeniusSq S := by
    unfold matrixFrobeniusSq
    apply Finset.sum_nonneg
    intro j hj
    exact dot_self_nonneg _
  have hρsq : ρ ^ 2 ≤ 1 := by nlinarith
  have hscale : ρ ^ 2 * matrixFrobeniusSq S ≤
      matrixFrobeniusSq S := by
    simpa using mul_le_mul_of_nonneg_right hρsq hS
  exact le_trans h hscale

/-- One unified synaptic matrix operator: decay, erase, then a single
    predictive-residual write. It is a synaptic-state operator, not the
    complete recurrent/record/workspace model transition. -/
def unifiedSynapticOperator {keyDim valueDim : Nat}
    (d : Fin keyDim → ℝ) (e f : Vec keyDim)
    (S : SynMatrix keyDim valueDim) (β η : ℝ) (y : Vec valueDim) :
    SynMatrix keyDim valueDim :=
  residualWrite (synapticPrecondition d e S β) f y η

/-- The single WD-1-derived synaptic map in the joint WSUA transition:
    one preconditioned associative matrix followed by the continuous residual
    correction. rho=0 is the additive baseline; rho=1 is predictive residual. -/
def unifiedSynapticOperatorWithMix {keyDim valueDim : Nat}
    (mix : ℝ) (d : Fin keyDim → ℝ) (e f : Vec keyDim)
    (S : SynMatrix keyDim valueDim) (β η : ℝ) (y : Vec valueDim) :
    SynMatrix keyDim valueDim :=
  synapticWriteByMix mix (synapticPrecondition d e S β) f y η

theorem unifiedSynapticOperator_address_error {keyDim valueDim : Nat}
    (d : Fin keyDim → ℝ) (e f : Vec keyDim)
    (S : SynMatrix keyDim valueDim) (β η : ℝ) (y : Vec valueDim)
    (j : Fin valueDim) :
    y j - synRead (unifiedSynapticOperator d e f S β η y) f j =
      (1 - η * dot f f) *
        (y j - synRead (synapticPrecondition d e S β) f j) := by
  exact residualWrite_error (synapticPrecondition d e S β) f y η j

/-- Weighted centroid of two compatible record cells. Weights are normalized
    masses, not arbitrary learned scores. -/
def mergedMean (a b μL μR : ℝ) : ℝ := a * μL + b * μR

/-- Pooled variance includes the between-centroid correction term. -/
def mergedVariance (a b μL μR varL varR : ℝ) : ℝ :=
  a * varL + b * varR + a * b * (μL - μR) ^ 2

/-- The merge preserves the weighted raw second moment when a+b=1. -/
theorem merge_second_moment {a b μL μR varL varR : ℝ}
    (hab : a + b = 1) :
    mergedVariance a b μL μR varL varR +
      (mergedMean a b μL μR) ^ 2 =
      a * (varL + μL ^ 2) + b * (varR + μR ^ 2) := by
  have hb : b = 1 - a := by linarith
  rw [hb]
  unfold mergedVariance mergedMean
  ring

/-- Pooled covariance includes the between-centroid cross term. -/
def mergedCovariance (a b keyL keyR valueL valueR covL covR : ℝ) : ℝ :=
  a * covL + b * covR + a * b * (keyL - keyR) * (valueL - valueR)

/-- The merge preserves the weighted raw mixed moment when a+b=1. -/
theorem merge_mixed_moment {a b keyL keyR valueL valueR covL covR : ℝ}
    (hab : a + b = 1) :
    mergedCovariance a b keyL keyR valueL valueR covL covR +
      mergedMean a b keyL keyR * mergedMean a b valueL valueR =
      a * (covL + keyL * valueL) + b * (covR + keyR * valueR) := by
  have hb : b = 1 - a := by linarith
  rw [hb]
  unfold mergedCovariance mergedMean
  ring

/-- Equal-mass two-pole proxy: its centroid is μ. -/
theorem equal_two_pole_mean (μ c : ℝ) :
    mergedMean (1 / 2) (1 / 2) (μ - c) (μ + c) = μ := by
  unfold mergedMean
  ring

/-- Equal-mass two-pole proxy: its variance is c² (assuming zero within-pole
    variance). This is only a property of the two-point proxy. -/
theorem equal_two_pole_variance (μ c : ℝ) :
    mergedVariance (1 / 2) (1 / 2) (μ - c) (μ + c) 0 0 = c ^ 2 := by
  unfold mergedVariance
  ring

/-- Explicit exponential form of cosh, avoiding any convention about
    normalization in the CMT two-pole derivation. -/
noncomputable def expCosh (x : ℝ) : ℝ := (Real.exp x + Real.exp (-x)) / 2

/-- Explicit exponential form of tanh. -/
noncomputable def expTanh (x : ℝ) : ℝ :=
  (Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))

theorem expCosh_pos (x : ℝ) : 0 < expCosh x := by
  unfold expCosh
  have hp : 0 < Real.exp x := Real.exp_pos x
  have hn : 0 < Real.exp (-x) := Real.exp_pos (-x)
  positivity

/-- The normalized equal-mass two-pole log-sum-exp used by the CMT
    collapsed-read identity. The mass n is required to be positive. -/
noncomputable def twoPoleLogPartition (n a b : ℝ) : ℝ :=
  Real.log (
    Real.exp (a + b + Real.log (n / 2)) +
    Real.exp (a - b + Real.log (n / 2)))

/-- Before taking logarithms, the two poles factor into mass × common
    amplitude × the explicit cosh term. -/
theorem twoPole_partition_factor {n : ℝ} (hn : 0 < n) (a b : ℝ) :
    Real.exp (a + b + Real.log (n / 2)) +
      Real.exp (a - b + Real.log (n / 2)) =
      n * Real.exp a * expCosh b := by
  have hn2 : 0 < n / 2 := by positivity
  have hplus :
      Real.exp (a + b + Real.log (n / 2)) =
        Real.exp a * Real.exp b * (n / 2) := by
    calc
      Real.exp (a + b + Real.log (n / 2)) =
          Real.exp ((a + b) + Real.log (n / 2)) := by congr 1
      _ = Real.exp (a + b) * Real.exp (Real.log (n / 2)) :=
        Real.exp_add _ _
      _ = Real.exp a * Real.exp b * (n / 2) := by
        rw [Real.exp_add, Real.exp_log hn2]
  have hminus :
      Real.exp (a - b + Real.log (n / 2)) =
        Real.exp a * Real.exp (-b) * (n / 2) := by
    calc
      Real.exp (a - b + Real.log (n / 2)) =
          Real.exp ((a + -b) + Real.log (n / 2)) := by congr 1 <;> ring
      _ = Real.exp (a + -b) * Real.exp (Real.log (n / 2)) :=
        Real.exp_add _ _
      _ = Real.exp a * Real.exp (-b) * (n / 2) := by
        rw [Real.exp_add, Real.exp_log hn2]
  rw [hplus, hminus]
  unfold expCosh
  ring

/-- Exact CMT two-pole log-sum-exp collapse:
    log(exp(a+b+log(n/2)) + exp(a-b+log(n/2)))
    = log(n) + a + log(cosh(b)). -/
theorem twoPole_log_partition_collapse {n : ℝ}
    (hn : 0 < n) (a b : ℝ) :
    twoPoleLogPartition n a b =
      Real.log n + a + Real.log (expCosh b) := by
  apply Real.exp_injective
  unfold twoPoleLogPartition
  calc
    Real.exp (Real.log (
        Real.exp (a + b + Real.log (n / 2)) +
        Real.exp (a - b + Real.log (n / 2)))) =
        Real.exp (a + b + Real.log (n / 2)) +
          Real.exp (a - b + Real.log (n / 2)) := by
            rw [Real.exp_log]
            positivity
    _ = n * Real.exp a * expCosh b := twoPole_partition_factor hn a b
    _ = Real.exp (Real.log n + a + Real.log (expCosh b)) := by
          symm
          calc
            Real.exp (Real.log n + a + Real.log (expCosh b)) =
                Real.exp (Real.log n + a) *
                  Real.exp (Real.log (expCosh b)) := by
                    rw [show Real.log n + a + Real.log (expCosh b) =
                      (Real.log n + a) + Real.log (expCosh b) by ring,
                      Real.exp_add]
            _ = (Real.exp (Real.log n) * Real.exp a) *
                  Real.exp (Real.log (expCosh b)) := by
                    rw [Real.exp_add]
            _ = (n * Real.exp a) * expCosh b := by
                    rw [Real.exp_log hn, Real.exp_log (expCosh_pos b)]
            _ = n * Real.exp a * expCosh b := by ring

/-- Exact softmax-weighted value of two symmetric poles. -/
noncomputable def twoPoleValue (a b mean contrast : ℝ) : ℝ :=
  (Real.exp (a + b) * (mean + contrast) +
    Real.exp (a - b) * (mean - contrast)) /
  (Real.exp (a + b) + Real.exp (a - b))

/-- CMT two-pole value collapse to mean + contrast × tanh(b). -/
theorem twoPole_value_collapse (a b mean contrast : ℝ) :
    twoPoleValue a b mean contrast = mean + contrast * expTanh b := by
  have hplus : Real.exp (a + b) = Real.exp a * Real.exp b :=
    Real.exp_add a b
  have hminus : Real.exp (a - b) = Real.exp a * Real.exp (-b) := by
    calc
      Real.exp (a - b) = Real.exp (a + -b) := by congr 1 <;> ring
      _ = Real.exp a * Real.exp (-b) := Real.exp_add a (-b)
  have hnum :
      Real.exp (a + b) * (mean + contrast) +
        Real.exp (a - b) * (mean - contrast) =
      Real.exp a *
        (Real.exp b * (mean + contrast) +
          Real.exp (-b) * (mean - contrast)) := by
    rw [hplus, hminus]
    ring
  have hden :
      Real.exp (a + b) + Real.exp (a - b) =
        Real.exp a * (Real.exp b + Real.exp (-b)) := by
    rw [hplus, hminus]
    ring
  have ha : Real.exp a ≠ 0 := ne_of_gt (Real.exp_pos a)
  have hb : Real.exp b + Real.exp (-b) ≠ 0 := by positivity
  unfold twoPoleValue expTanh
  rw [hnum, hden]
  field_simp [ha, hb]
  ring

/-- A versioned record's temporal identity contract. knownAt is record-time;
    validFrom/validUntil are world-time. -/
structure RecordVersion where
  sourceId : Nat
  versionId : Nat
  validFrom : Nat
  validUntil : Nat
  knownAt : Nat
  deriving DecidableEq, Repr

/-- A record is eligible only for the requested source/version, a valid-time
    interval, and information known by the query's as-of time. -/
def recordVisible (r : RecordVersion) (source version validTime asOf : Nat) : Prop :=
  r.sourceId = source ∧
  r.versionId = version ∧
  r.validFrom ≤ validTime ∧
  validTime < r.validUntil ∧
  r.knownAt ≤ asOf

theorem recordVisible_has_exact_source (r : RecordVersion)
    (source version validTime asOf : Nat)
    (h : recordVisible r source version validTime asOf) :
    r.sourceId = source := h.1

theorem recordVisible_has_exact_version (r : RecordVersion)
    (source version validTime asOf : Nat)
    (h : recordVisible r source version validTime asOf) :
    r.versionId = version := h.2.1

theorem recordVisible_rejects_future_known_fact (r : RecordVersion)
    (source version validTime asOf : Nat)
    (hfuture : asOf < r.knownAt) :
    ¬ recordVisible r source version validTime asOf := by
  intro h
  exact (not_le_of_gt hfuture) h.2.2.2.2
/-- A half-open interval of source positions represented by one record. -/
structure CoverageSpan where
  start : Nat
  stop : Nat
  deriving DecidableEq, Repr

def coverageLength (s : CoverageSpan) : Nat := s.stop - s.start

/-- Only adjacent half-open source spans may be coalesced by this operation. -/
def mergeAdjacentCoverage (left right : CoverageSpan)
    (hadj : left.stop = right.start) : CoverageSpan :=
  { start := left.start, stop := right.stop }

theorem mergeAdjacentCoverage_preserves_length
    (left right : CoverageSpan)
    (hl : left.start ≤ left.stop)
    (hr : right.start ≤ right.stop)
    (hadj : left.stop = right.start) :
    coverageLength (mergeAdjacentCoverage left right hadj) =
      coverageLength left + coverageLength right := by
  simp [coverageLength, mergeAdjacentCoverage]
  omega

theorem mergeAdjacentCoverage_preserves_endpoints
    (left right : CoverageSpan) (hadj : left.stop = right.start) :
    (mergeAdjacentCoverage left right hadj).start = left.start ∧
      (mergeAdjacentCoverage left right hadj).stop = right.stop := by
  simp [mergeAdjacentCoverage]


/-- The unified state is one product state, not separate COG/FACPA/CMT/SET
    memory banks. Dimensions and slot budget are explicit type parameters. -/
structure UnifiedState (hidden keyDim valueDim slots : Nat) where
  recurrent : Vec hidden
  synaptic : SynMatrix keyDim valueDim
  records : Fin slots → Option RecordVersion
  cursor : Nat
  workspace : Vec hidden

/-- Bounded slot indexing is represented directly by Fin slots; this type
    does not assert that all historical information is retained in those slots. -/
abbrev RecordTable (slots : Nat) := Fin slots → Option RecordVersion

/-- Identity of the reused first pole when a merged-cell contrast is exactly
    zero. This only proves algebraic equality of the vectors. -/
theorem zero_contrast_pole_identity {n : Nat}
    (key contrast : Vec n) (hzero : ∀ i, contrast i = 0) :
    (fun i => key i - contrast i) = key := by
  funext i
  simp [hzero i]

end PNDS.WSUAUnified


/-!
## One joint WSUA operator

The mechanisms called COG, FACPA, CMT, SET and LRC are not separate memories or
serial subsystems in this formalization. They are, respectively, the recurrent
coordinates of one state, factors in one address score, the moment coordinates
of one record cell, constraints on the one shared candidate support, and
provenance conditions on references carried by those same cells.

All candidate values (record poles and the associative synaptic read) enter one
finite evidence measure, one partition function and one posterior-weighted
read. That same read and row posterior are passed to the state-update maps.
-/

namespace PNDS.WSUAUnified.Joint

/-- One query has content, entity and relation coordinates. -/
structure FactorQuery (keyDim factorDim : Nat) where
  content : Vec keyDim
  entity : Vec factorDim
  relation : Vec factorDim

/-- A bounded external citation. It is a pointer into an authorized source,
    not another learned memory bank. -/
structure SourceHandle where
  sourceId : Nat
  versionId : Nat
  digest : Nat
  tokenizerRevision : Nat
  tokenStart : Nat
  tokenEnd : Nat
  knownAt : Nat
  permitted : Bool
  deriving DecidableEq, Repr

/-- One read witness returned by the external source verifier. The vectors
    are the ordinary WSUA key/value projections of this source span, not a
    second neural memory. The verifier is a trusted boundary: Lean checks the
    witness metadata and strict-prefix constraints, not the cryptographic hash
    implementation or source-byte parser itself. -/
structure SourceReadWitness (keyDim valueDim : Nat) where
  handle : SourceHandle
  observedDigest : Nat
  observedTokenizerRevision : Nat
  observedStart : Nat
  observedEnd : Nat
  tokenIds : Array Nat
  keyPayload : Vec keyDim
  valuePayload : Vec valueDim
  digestMatches : observedDigest = handle.digest
  tokenizerMatches : observedTokenizerRevision = handle.tokenizerRevision
  startMatches : observedStart = handle.tokenStart
  endMatches : observedEnd = handle.tokenEnd
  tokenCountMatches :
    tokenIds.size = handle.tokenEnd - handle.tokenStart

structure QueryScope where
  sourceId : Nat
  versionId : Nat
  validTime : Nat
  asOf : Nat
  queryPosition : Nat
  exactOnly : Bool
  deriving DecidableEq, Repr

def sourceHandleValid (h : SourceHandle) (r : RecordVersion)
    (asOf queryPosition : Nat) : Prop :=
  h.sourceId = r.sourceId ∧
  h.versionId = r.versionId ∧
  0 < h.tokenizerRevision ∧
  h.tokenStart < h.tokenEnd ∧
  h.tokenEnd ≤ queryPosition ∧
  h.knownAt ≤ asOf ∧
  h.permitted = true

def sourceReadVisible {keyDim valueDim : Nat}
    (scope : QueryScope) (record : RecordVersion)
    (read : SourceReadWitness keyDim valueDim) : Prop :=
  sourceHandleValid read.handle record scope.asOf scope.queryPosition ∧
  read.observedDigest = read.handle.digest ∧
  read.observedTokenizerRevision = read.handle.tokenizerRevision ∧
  read.observedStart = read.handle.tokenStart ∧
  read.observedEnd = read.handle.tokenEnd ∧
  read.tokenIds.size = read.handle.tokenEnd - read.handle.tokenStart

/-- One shared record cell. A CMT cell stores its centroid and contrast in
    the same key/value coordinates. It does not create another archive. -/
structure SharedCell (keyDim factorDim valueDim : Nat) where
  keyMean : Vec keyDim
  keyContrast : Vec keyDim
  entityKey : Vec factorDim
  relationKey : Vec factorDim
  valueMean : Vec valueDim
  valueContrast : Vec valueDim
  mass : ℝ
  lifecycle : RecordVersion
  handle : Option SourceHandle
  sourceRead : Option (SourceReadWitness keyDim valueDim)

/-- Bounded history statistics attached to each shared record row. -/
structure HistorySignal where
  priority : ℝ
  usage : ℝ
  novelty : ℝ
  interference : ℝ
  retention : ℝ

structure ScoreWeights where
  entity : ℝ
  relation : ℝ
  priority : ℝ
  usage : ℝ
  novelty : ℝ
  interference : ℝ
  retention : ℝ

/-- LRC is an admissibility condition on a row's source handle. Latent rows
    without a source handle remain usable for approximate associative reads;
    an exact-only query must have a valid external source handle. -/
def sourceReferenceAllowed {keyDim factorDim valueDim : Nat}
    (scope : QueryScope) (cell : SharedCell keyDim factorDim valueDim) : Prop :=
  match cell.handle with
  | none =>
      cell.sourceRead = none ∧ scope.exactOnly = false
  | some h =>
      sourceHandleValid h cell.lifecycle scope.asOf scope.queryPosition ∧
      match cell.sourceRead with
      | none => scope.exactOnly = false
      | some read =>
          read.handle = h ∧ sourceReadVisible scope cell.lifecycle read

/-- A row is in the shared candidate support only when its source/version,
    world-time validity, record-time availability and external source
    reference (when present) all agree. -/
noncomputable def cellEligible {keyDim factorDim valueDim : Nat}
    (scope : QueryScope) (cell : SharedCell keyDim factorDim valueDim) : Prop :=
  0 < cell.mass ∧
  recordVisible cell.lifecycle scope.sourceId scope.versionId
      scope.validTime scope.asOf ∧
    sourceReferenceAllowed scope cell

theorem mismatched_source_handle_rejected {keyDim factorDim valueDim : Nat}
    (scope : QueryScope) (cell : SharedCell keyDim factorDim valueDim)
    (h : SourceHandle) (hh : cell.handle = some h)
    (hwrong : h.sourceId ≠ cell.lifecycle.sourceId ∨
      h.versionId ≠ cell.lifecycle.versionId) :
    ¬ sourceReferenceAllowed scope cell := by
  simp only [sourceReferenceAllowed, hh]
  intro hallowed
  rcases hallowed.1 with ⟨hsource, hversion, _, _, _, _, _⟩
  rcases hwrong with hs | hv
  · exact hs hsource
  · exact hv hversion

/-- FACPA's factorized address contribution. Entity and relation are scored
    against the same row and are added before the common normalization. -/
def facpaScore {keyDim factorDim valueDim : Nat}
    (q : FactorQuery keyDim factorDim)
    (cell : SharedCell keyDim factorDim valueDim) : ℝ :=
  dot q.entity cell.entityKey + dot q.relation cell.relationKey

theorem facpa_exponential_factorization {keyDim factorDim valueDim : Nat}
    (q : FactorQuery keyDim factorDim)
    (cell : SharedCell keyDim factorDim valueDim) :
    Real.exp (facpaScore q cell) =
      Real.exp (dot q.entity cell.entityKey) *
        Real.exp (dot q.relation cell.relationKey) := by
  unfold facpaScore
  exact Real.exp_add _ _

/-- Use the verified external source projection when available;
    otherwise use the learned/compressed centroid in this same shared row. -/
def cellBaseKey {keyDim factorDim valueDim : Nat}
    (cell : SharedCell keyDim factorDim valueDim) : Vec keyDim :=
  match cell.sourceRead with
  | none => cell.keyMean
  | some read => read.keyPayload

def cellBaseValue {keyDim factorDim valueDim : Nat}
    (cell : SharedCell keyDim factorDim valueDim) : Vec valueDim :=
  match cell.sourceRead with
  | none => cell.valueMean
  | some read => read.valuePayload

/-- The common row score: content address, factorized relational address and
    bounded history statistics all contribute to the same scalar energy. -/
def sharedCellBaseLogit {keyDim factorDim valueDim : Nat}
    (w : ScoreWeights) (q : FactorQuery keyDim factorDim)
    (cell : SharedCell keyDim factorDim valueDim)
    (history : HistorySignal) : ℝ :=
  dot q.content (cellBaseKey cell) +
    w.entity * dot q.entity cell.entityKey +
    w.relation * dot q.relation cell.relationKey +
    w.priority * history.priority +
    w.usage * history.usage +
    w.novelty * history.novelty -
    w.interference * history.interference +
    w.retention * history.retention

def poleKey {keyDim factorDim valueDim : Nat}
    (cell : SharedCell keyDim factorDim valueDim) (positive : Bool) : Vec keyDim :=
  if positive then vadd cell.keyMean cell.keyContrast
  else vsub cell.keyMean cell.keyContrast

def poleValue {keyDim factorDim valueDim : Nat}
    (cell : SharedCell keyDim factorDim valueDim) (positive : Bool) : Vec valueDim :=
  if positive then vadd (cellBaseValue cell) cell.valueContrast
  else vsub (cellBaseValue cell) cell.valueContrast

/-- The total score of a compressed cell after summing its two CMT
    poles. This is the exact row evidence score, not an independent SET head. -/
noncomputable def sharedCellCollapsedLogit {keyDim factorDim valueDim : Nat}
    (w : ScoreWeights) (q : FactorQuery keyDim factorDim)
    (cell : SharedCell keyDim factorDim valueDim)
    (history : HistorySignal) : ℝ :=
  Real.log cell.mass + sharedCellBaseLogit w q cell history +
    Real.log (expCosh (dot q.content cell.keyContrast))

/-- CMT's equal-mass contrast poles are two atoms generated from one cell. -/
noncomputable def cmtPoleLogit {keyDim factorDim valueDim : Nat}
    (w : ScoreWeights) (q : FactorQuery keyDim factorDim)
    (cell : SharedCell keyDim factorDim valueDim)
    (history : HistorySignal) (positive : Bool) : ℝ :=
  sharedCellBaseLogit w q cell history +
    (if positive then dot q.content cell.keyContrast
     else - dot q.content cell.keyContrast) +
    Real.log (cell.mass / 2)

theorem cmt_cell_log_partition {keyDim factorDim valueDim : Nat}
    (w : ScoreWeights) (q : FactorQuery keyDim factorDim)
    (cell : SharedCell keyDim factorDim valueDim)
    (history : HistorySignal) (hmass : 0 < cell.mass) :
    Real.log (Real.exp (cmtPoleLogit w q cell history true) +
      Real.exp (cmtPoleLogit w q cell history false)) =
      sharedCellCollapsedLogit w q cell history := by
  simpa [cmtPoleLogit, twoPoleLogPartition, sharedCellCollapsedLogit] using
    (twoPole_log_partition_collapse (n := cell.mass) hmass
      (sharedCellBaseLogit w q cell history)
      (dot q.content cell.keyContrast))

/-- An authenticated source-read witness can only refer to tokens strictly
    before the current query cursor (tokenEnd is exclusive). -/
theorem sourceRead_strict_prefix {keyDim valueDim : Nat}
    (scope : QueryScope) (record : RecordVersion)
    (read : SourceReadWitness keyDim valueDim)
    (h : sourceReadVisible scope record read) :
    read.handle.tokenEnd ≤ scope.queryPosition := by
  rcases h with ⟨hhandle, _, _, _, _⟩
  rcases hhandle with ⟨_, _, _, _, hprefix, _, _⟩
  exact hprefix
/-- When an eligible shared row carries an external read, its source span
    is strictly prior to the scope cursor. This lifts the witness-level
    prefix property to the actual shared-cell eligibility predicate. -/
theorem cellEligible_sourceRead_strict_prefix
    {keyDim factorDim valueDim : Nat}
    (scope : QueryScope) (cell : SharedCell keyDim factorDim valueDim)
    (read : SourceReadWitness keyDim valueDim)
    (hcell : cellEligible scope cell)
    (hread : cell.sourceRead = some read) :
    read.handle.tokenEnd ≤ scope.queryPosition := by
  rcases hcell with ⟨_, _, hallowed⟩
  cases hh : cell.handle with
  | none =>
      simp [sourceReferenceAllowed, hh, hread] at hallowed
  | some handle =>
      simp [sourceReferenceAllowed, hh, hread] at hallowed
      rcases hallowed with ⟨_, _, hvisible⟩
      exact sourceRead_strict_prefix scope cell.lifecycle read hvisible


/-- A present external payload replaces the base centroid inside the same
    shared row; it is not returned on a separate output path. -/
theorem sourceRead_token_count {keyDim factorDim valueDim : Nat}
    (scope : QueryScope) (record : RecordVersion)
    (read : SourceReadWitness keyDim valueDim)
    (h : sourceReadVisible scope record read) :
    read.tokenIds.size = read.handle.tokenEnd - read.handle.tokenStart := by
  rcases h with ⟨_, _, _, _, _, hcount⟩
  exact hcount

theorem sourceRead_base_value {keyDim factorDim valueDim : Nat}
    (cell : SharedCell keyDim factorDim valueDim)
    (read : SourceReadWitness keyDim valueDim)
    (h : cell.sourceRead = some read) :
    cellBaseValue cell = read.valuePayload := by
  simp [cellBaseValue, h]

theorem sourceRead_base_key {keyDim factorDim valueDim : Nat}
    (cell : SharedCell keyDim factorDim valueDim)
    (read : SourceReadWitness keyDim valueDim)
    (h : cell.sourceRead = some read) :
    cellBaseKey cell = read.keyPayload := by
  simp [cellBaseKey, h]


theorem cmt_cell_value_collapse {keyDim factorDim valueDim : Nat}
    (w : ScoreWeights) (q : FactorQuery keyDim factorDim)
    (cell : SharedCell keyDim factorDim valueDim)
    (history : HistorySignal) (j : Fin valueDim) :
    twoPoleValue (sharedCellBaseLogit w q cell history)
      (dot q.content cell.keyContrast) (cell.valueMean j)
      (cell.valueContrast j) =
      cell.valueMean j +
        cell.valueContrast j * expTanh (dot q.content cell.keyContrast) := by
  exact twoPole_value_collapse _ _ _ _

/-- SET retention is a constraint on the same finite set of record rows. -/
structure RetentionChoice (slots : Nat) where
  keep : Fin slots → Bool

def retentionFeasible {slots : Nat}
    (occupied isProtected : Fin slots → Bool)
    (choice : RetentionChoice slots) (budget : Nat) : Prop :=
  (∀ i, isProtected i = true → choice.keep i = true) ∧
  (∀ i, choice.keep i = true → occupied i = true) ∧
  (Finset.univ.filter (fun i => choice.keep i = true)).card ≤ budget

/-- Utility of a shared row for the current query. It is exactly the
    cell-level log partition score used by the joint posterior. SET therefore
    ranks rows using the same FACPA/CMT/content/history energy. -/
noncomputable def retentionUtility {keyDim factorDim valueDim : Nat}
    (w : ScoreWeights) (q : FactorQuery keyDim factorDim)
    (cell : SharedCell keyDim factorDim valueDim)
    (history : HistorySignal) : ℝ :=
  sharedCellCollapsedLogit w q cell history

noncomputable def totalRetentionUtility {slots : Nat}
    (scores : Fin slots → ℝ) (choice : RetentionChoice slots) : ℝ :=
  ∑ i : Fin slots, if choice.keep i then scores i else 0

/-- A valid SET decision is feasible and maximizes the current shared evidence
    utility over every feasible selection under the same hard slot budget. -/
noncomputable def retentionOptimal {slots : Nat}
    (occupied isProtected : Fin slots → Bool)
    (scores : Fin slots → ℝ) (choice : RetentionChoice slots)
    (budget : Nat) : Prop :=
  retentionFeasible occupied isProtected choice budget ∧
  ∀ alternative, retentionFeasible occupied isProtected alternative budget →
    totalRetentionUtility scores alternative ≤
      totalRetentionUtility scores choice

theorem retentionOptimal_is_feasible {slots : Nat}
    (occupied isProtected : Fin slots → Bool)
    (scores : Fin slots → ℝ) (choice : RetentionChoice slots)
    (budget : Nat)
    (h : retentionOptimal occupied isProtected scores choice budget) :
    retentionFeasible occupied isProtected choice budget :=
  h.1

theorem retentionOptimal_maximizes {slots : Nat}
    (occupied isProtected : Fin slots → Bool)
    (scores : Fin slots → ℝ) (choice alternative : RetentionChoice slots)
    (budget : Nat)
    (h : retentionOptimal occupied isProtected scores choice budget)
    (ha : retentionFeasible occupied isProtected alternative budget) :
    totalRetentionUtility scores alternative ≤
      totalRetentionUtility scores choice :=
  h.2 alternative ha

theorem retention_respects_budget {slots : Nat}
    (occupied isProtected : Fin slots → Bool)
    (choice : RetentionChoice slots) (budget : Nat)
    (h : retentionFeasible occupied isProtected choice budget) :
    (Finset.univ.filter (fun i => choice.keep i = true)).card ≤ budget :=
  h.2.2

theorem retention_preserves_protected {slots : Nat}
    (occupied isProtected : Fin slots → Bool)
    (choice : RetentionChoice slots) (budget : Nat)
    (h : retentionFeasible occupied isProtected choice budget)
    (i : Fin slots) (hp : isProtected i = true) :
    choice.keep i = true :=
  h.1 i hp
/-- If every row's estimated future utility is within ε of its true utility,
    the utility error of any one selected table is at most slots × ε. -/
theorem totalRetentionUtility_estimation_error
    {slots : Nat}
    (actual estimated : Fin slots → ℝ) (choice : RetentionChoice slots)
    (ε : ℝ) (hε : 0 ≤ ε)
    (herr : ∀ i, |actual i - estimated i| ≤ ε) :
    totalRetentionUtility actual choice ≤
      totalRetentionUtility estimated choice + (slots : ℝ) * ε := by
  unfold totalRetentionUtility
  calc
    (∑ i : Fin slots, if choice.keep i then actual i else 0) ≤
        ∑ i : Fin slots, ((if choice.keep i then estimated i else 0) + ε) := by
          apply Finset.sum_le_sum
          intro i hi
          by_cases hk : choice.keep i = true
          · simp [hk]
            have hbound := (abs_le.mp (herr i)).2
            linarith
          · simp [hk]
            exact hε
    _ = (∑ i : Fin slots, if choice.keep i then estimated i else 0) +
          ∑ i : Fin slots, ε := by
            rw [Finset.sum_add_distrib]
    _ = (∑ i : Fin slots, if choice.keep i then estimated i else 0) +
          (slots : ℝ) * ε := by simp

/-- Retaining rows by estimated utility has at most 2·slots·ε regret
    against the true-utility optimum when all per-row estimates are
    uniformly accurate to ε. This makes explicit what SET needs from a
    learned future-use predictor; current relevance alone is not that proof. -/
theorem retention_estimate_regret_bound
    {slots : Nat}
    (actual estimated : Fin slots → ℝ)
    (best chosen : RetentionChoice slots)
    (ε : ℝ) (hε : 0 ≤ ε)
    (herr : ∀ i, |actual i - estimated i| ≤ ε)
    (hchosen : totalRetentionUtility estimated best ≤
      totalRetentionUtility estimated chosen) :
    totalRetentionUtility actual best ≤
      totalRetentionUtility actual chosen + 2 * (slots : ℝ) * ε := by
  have hbest := totalRetentionUtility_estimation_error
    actual estimated best ε hε herr
  have hchosenErr := totalRetentionUtility_estimation_error
    estimated actual chosen ε hε (by
      intro i
      simpa [abs_sub_comm] using herr i)
  linarith

/-- Project the shared value read back into the content-query coordinate
    system. This is a learned linear map, not an independent memory reader. -/
def projectValueToKey {keyDim valueDim : Nat}
    (P : Fin valueDim → Fin keyDim → ℝ) (z : Vec valueDim) :
    Vec keyDim :=
  fun k => ∑ v : Fin valueDim, z v * P v k

/-- Stable radial normalization. The added unit mass in the denominator
    keeps the map defined even for the zero vector. -/
noncomputable def safeNormalize {n : Nat} (x : Vec n) : Vec n :=
  vsmul (1 / Real.sqrt (1 + dot x x)) x

theorem safeNormalize_norm_sq_le_one {n : Nat} (x : Vec n) :
    dot (safeNormalize x) (safeNormalize x) ≤ 1 := by
  have hx : 0 ≤ dot x x := dot_self_nonneg x
  have hden : 0 < 1 + dot x x := by linarith
  have hs : 0 < Real.sqrt (1 + dot x x) := Real.sqrt_pos.2 hden
  have hs2 : (Real.sqrt (1 + dot x x)) ^ 2 = 1 + dot x x :=
    Real.sq_sqrt (by linarith)
  have hscale :
      (1 / Real.sqrt (1 + dot x x)) *
        (1 / Real.sqrt (1 + dot x x)) =
          1 / (1 + dot x x) := by
    field_simp [ne_of_gt hs]
  have hnorm :
      dot (safeNormalize x) (safeNormalize x) =
        dot x x / (1 + dot x x) := by
    unfold safeNormalize
    calc
      dot (vsmul (1 / Real.sqrt (1 + dot x x)) x)
          (vsmul (1 / Real.sqrt (1 + dot x x)) x) =
        (1 / Real.sqrt (1 + dot x x)) *
          (1 / Real.sqrt (1 + dot x x)) * dot x x := by
            rw [dot_smul_left, dot_smul_right]
            ring
      _ = dot x x / (1 + dot x x) := by
            rw [hscale]
            ring
  rw [hnorm]
  exact (div_le_iff₀ hden).2 (by linarith)

/-- COG's second-hop query is a projected correction to the same content
    query, followed by stable normalization. Entity and relation factors
    remain coordinates of the same query object. -/
noncomputable def cogTwoHopRefine {keyDim factorDim valueDim : Nat}
    (q : FactorQuery keyDim factorDim)
    (P : Fin valueDim → Fin keyDim → ℝ)
    (z : Vec valueDim) (γ : ℝ) : FactorQuery keyDim factorDim :=
  { q with content :=
      safeNormalize (vadd q.content (vsmul γ (projectValueToKey P z))) }

theorem cogTwoHopRefine_content_norm_sq_le_one
    {keyDim factorDim valueDim : Nat}
    (q : FactorQuery keyDim factorDim)
    (P : Fin valueDim → Fin keyDim → ℝ)
    (z : Vec valueDim) (γ : ℝ) :
    dot (cogTwoHopRefine q P z γ).content
      (cogTwoHopRefine q P z γ).content ≤ 1 := by
  simp [cogTwoHopRefine]
  exact safeNormalize_norm_sq_le_one _

theorem cogTwoHopRefine_preserves_entity
    {keyDim factorDim valueDim : Nat}
    (q : FactorQuery keyDim factorDim)
    (P : Fin valueDim → Fin keyDim → ℝ)
    (z : Vec valueDim) (γ : ℝ) :
    (cogTwoHopRefine q P z γ).entity = q.entity := by
  rfl

theorem cogTwoHopRefine_preserves_relation
    {keyDim factorDim valueDim : Nat}
    (q : FactorQuery keyDim factorDim)
    (P : Fin valueDim → Fin keyDim → ℝ)
    (z : Vec valueDim) (γ : ℝ) :
    (cogTwoHopRefine q P z γ).relation = q.relation := by
  rfl

/-- All evidence competes in one finite support. Sum.inl is the single
    synaptic-matrix read; Sum.inr is one contrast pole of a shared record row. -/
abbrev JointAtom (slots : Nat) := Sum Unit (Fin slots × Bool)

structure JointEvidence (slots keyDim factorDim valueDim : Nat) where
  query : FactorQuery keyDim factorDim
  scope : QueryScope
  weights : ScoreWeights
  cells : Fin slots → SharedCell keyDim factorDim valueDim
  history : Fin slots → HistorySignal
  occupied : Fin slots → Bool
  retention : RetentionChoice slots
  synapticScore : ℝ
  synapticValue : Vec valueDim

noncomputable def atomEligible {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim) :
    JointAtom slots → Prop
  | Sum.inl _ => True
  | Sum.inr (i, _) =>
      e.occupied i = true ∧ e.retention.keep i = true ∧
        cellEligible e.scope (e.cells i)

noncomputable def atomScore {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim) :
    JointAtom slots → ℝ
  | Sum.inl _ => e.synapticScore
  | Sum.inr (i, side) =>
      cmtPoleLogit e.weights e.query (e.cells i) (e.history i) side

def atomValue {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim) :
    JointAtom slots → Vec valueDim
  | Sum.inl _ => e.synapticValue
  | Sum.inr (i, side) => poleValue (e.cells i) side

noncomputable def atomWeight {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim)
    (a : JointAtom slots) : ℝ := by
  classical
  exact if atomEligible e a then Real.exp (atomScore e a) else 0

noncomputable def jointPartition {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim) : ℝ :=
  ∑ a : JointAtom slots, atomWeight e a

noncomputable def jointProbability {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim)
    (a : JointAtom slots) : ℝ :=
  atomWeight e a / jointPartition e

noncomputable def jointRead {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim) : Vec valueDim :=
  fun j => ∑ a : JointAtom slots,
    jointProbability e a * atomValue e a j

noncomputable def recordProbability {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim)
    (i : Fin slots) : ℝ :=
  ∑ side : Bool, jointProbability e (Sum.inr (i, side))

theorem atomWeight_nonneg {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim)
    (a : JointAtom slots) : 0 ≤ atomWeight e a := by
  classical
  unfold atomWeight
  by_cases h : atomEligible e a
  · simp [h, le_of_lt (Real.exp_pos (atomScore e a))]
  · simp [h]

theorem jointPartition_pos {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim) :
    0 < jointPartition e := by
  classical
  unfold jointPartition
  have hsent : 0 < atomWeight e (Sum.inl ()) := by
    simp [atomWeight, atomEligible]
    exact Real.exp_pos _
  apply Finset.sum_pos'
  · intro a ha
    exact atomWeight_nonneg e a
  · exact ⟨Sum.inl (), Finset.mem_univ _, hsent⟩

theorem jointProbability_nonneg {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim)
    (a : JointAtom slots) : 0 ≤ jointProbability e a := by
  unfold jointProbability
  exact div_nonneg (atomWeight_nonneg e a) (le_of_lt (jointPartition_pos e))

theorem jointProbability_normalized {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim) :
    ∑ a : JointAtom slots, jointProbability e a = 1 := by
  classical
  unfold jointProbability
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul]
  change jointPartition e * (jointPartition e)⁻¹ = 1
  exact mul_inv_cancel₀ (ne_of_gt (jointPartition_pos e))
/-- Finite Gibbs probability for an arbitrary score family. -/
noncomputable def gibbsProbability {α : Type} [Fintype α] [Nonempty α]
    (score : α → ℝ) (a : α) : ℝ :=
  Real.exp (score a) / ∑ b : α, Real.exp (score b)

theorem gibbsPartition_pos {α : Type} [Fintype α] [Nonempty α]
    (score : α → ℝ) : 0 < ∑ b : α, Real.exp (score b) := by
  apply Finset.sum_pos'
  · intro a ha
    exact le_of_lt (Real.exp_pos (score a))
  · obtain ⟨a⟩ := ‹Nonempty α›
    exact ⟨a, Finset.mem_univ _, Real.exp_pos (score a)⟩

/-- Adding the same scalar to every logit leaves normalized probabilities
    unchanged. Calibration therefore requires relative source-family offsets,
    temperatures or learned score terms—not a global intercept. -/
theorem gibbsProbability_common_shift_invariant
    {α : Type} [Fintype α] [Nonempty α]
    (score : α → ℝ) (offset : ℝ) (a : α) :
    gibbsProbability (fun b => score b + offset) a =
      gibbsProbability score a := by
  unfold gibbsProbability
  have hsum :
      (∑ b : α, Real.exp (score b + offset)) =
        Real.exp offset * (∑ b : α, Real.exp (score b)) := by
    calc
      (∑ b : α, Real.exp (score b + offset)) =
          ∑ b : α, Real.exp (score b) * Real.exp offset := by
            apply Finset.sum_congr rfl
            intro b hb
            rw [Real.exp_add]
      _ = Real.exp offset * (∑ b : α, Real.exp (score b)) := by
            rw [← Finset.sum_mul]
            ring
  rw [Real.exp_add, hsum]
  have hoff : Real.exp offset ≠ 0 := ne_of_gt (Real.exp_pos offset)
  have hbase : (∑ b : α, Real.exp (score b)) ≠ 0 :=
    ne_of_gt (gibbsPartition_pos score)
  field_simp [hoff, hbase]
  ring


/-- Re-evaluate the same shared evidence state under a refined query.
    Only query-dependent score/value fields change; the source, version,
    retention, row and lifecycle support remains fixed. -/
def evidenceAtQuery {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim)
    (q : FactorQuery keyDim factorDim)
    (synapticScore : ℝ) (synapticValue : Vec valueDim) :
    JointEvidence slots keyDim factorDim valueDim :=
  { query := q
    scope := e.scope
    weights := e.weights
    cells := e.cells
    history := e.history
    occupied := e.occupied
    retention := e.retention
    synapticScore := synapticScore
    synapticValue := synapticValue }

theorem atomEligible_evidenceAtQuery {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim)
    (q : FactorQuery keyDim factorDim)
    (synapticScore : ℝ) (synapticValue : Vec valueDim)
    (a : JointAtom slots) :
    atomEligible (evidenceAtQuery e q synapticScore synapticValue) a =
      atomEligible e a := by
  rfl

/-- The two-hop posterior is a convex mixture of two normalized posteriors
    over the identical finite atom type. Each hop uses the same one shared
    synaptic/record support and its own refined query score. -/
noncomputable def twoHopProbability
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (α : ℝ) (a : JointAtom slots) : ℝ :=
  (1 - α) * jointProbability first a +
    α * jointProbability second a

theorem twoHopProbability_nonneg
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (α : ℝ) (a : JointAtom slots)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    0 ≤ twoHopProbability first second α a := by
  unfold twoHopProbability
  apply add_nonneg
  · exact mul_nonneg (by linarith) (jointProbability_nonneg first a)
  · exact mul_nonneg hα0 (jointProbability_nonneg second a)

theorem twoHopProbability_normalized
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (α : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    ∑ a : JointAtom slots, twoHopProbability first second α a = 1 := by
  classical
  unfold twoHopProbability
  calc
    (∑ a : JointAtom slots,
        ((1 - α) * jointProbability first a +
          α * jointProbability second a)) =
        (1 - α) * (∑ a : JointAtom slots, jointProbability first a) +
          α * (∑ a : JointAtom slots, jointProbability second a) := by
            rw [Finset.sum_add_distrib]
            rw [← Finset.mul_sum, ← Finset.mul_sum]
    _ = 1 := by
          rw [jointProbability_normalized, jointProbability_normalized]
          ring

/-- Convexly combine the two reads. Both hops are over the same prior state;
    the gate cannot change the scale by an unconstrained sum. -/
noncomputable def twoHopRead
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (α : ℝ) : Vec valueDim :=
  fun j => (1 - α) * jointRead first j + α * jointRead second j

/-- Posterior-conditioned atom values for the convex two-hop mixture.
    This keeps the marginal atom domain while accounting for query-dependent
    values (notably the synaptic candidate) at each hop. -/
noncomputable def twoHopValue
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (α : ℝ) (a : JointAtom slots) : Vec valueDim :=
  fun j =>
    if h : twoHopProbability first second α a = 0 then 0
    else
      ((1 - α) * jointProbability first a * atomValue first a j +
        α * jointProbability second a * atomValue second a j) /
        twoHopProbability first second α a

/-- Multiplying the mixed posterior mass by its conditional value recovers
    the sum of the two hop-specific posterior-weighted value contributions. -/
theorem twoHopProbability_mul_twoHopValue
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (α : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (a : JointAtom slots) (j : Fin valueDim) :
    twoHopProbability first second α a *
        twoHopValue first second α a j =
      (1 - α) * jointProbability first a * atomValue first a j +
        α * jointProbability second a * atomValue second a j := by
  classical
  unfold twoHopValue
  by_cases hZero : twoHopProbability first second α a = 0
  ·
    have hsum :
        (1 - α) * jointProbability first a +
          α * jointProbability second a = 0 := by
      simpa [twoHopProbability] using hZero
    have hfirst : 0 ≤ (1 - α) * jointProbability first a :=
      mul_nonneg (by linarith) (jointProbability_nonneg first a)
    have hsecond : 0 ≤ α * jointProbability second a :=
      mul_nonneg hα0 (jointProbability_nonneg second a)
    have hfirstZero :
        (1 - α) * jointProbability first a = 0 := by linarith
    have hsecondZero :
        α * jointProbability second a = 0 := by linarith
    simp [hfirstZero, hsecondZero]
  ·
    field_simp [hZero]

/-- The convexly mixed read is exactly the expectation of the mixed
    posterior under the posterior-conditioned atom-value map. -/
theorem twoHopRead_is_posterior_expectation
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (α : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (j : Fin valueDim) :
    twoHopRead first second α j =
      ∑ a : JointAtom slots,
        twoHopProbability first second α a *
          twoHopValue first second α a j := by
  classical
  unfold twoHopRead jointRead
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro a ha
  simpa [mul_assoc] using (twoHopProbability_mul_twoHopValue
    first second α hα0 hα1 a j).symm

noncomputable def twoHopRecordProbability
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (α : ℝ) (i : Fin slots) : ℝ :=
  ∑ side : Bool,
    twoHopProbability first second α (Sum.inr (i, side))

theorem twoHop_gate_coefficients_sum (α : ℝ) :
    (1 - α) + α = 1 := by ring

theorem twoHop_gate_coefficients_nonneg (α : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    0 ≤ 1 - α ∧ 0 ≤ α := by
  exact ⟨by linarith, hα0⟩

theorem twoHop_record_probability_nonneg
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (α : ℝ) (i : Fin slots)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    0 ≤ twoHopRecordProbability first second α i := by
  classical
  unfold twoHopRecordProbability
  apply Finset.sum_nonneg
  intro side hs
  exact twoHopProbability_nonneg first second α (Sum.inr (i, side)) hα0 hα1

theorem ineligible_record_has_zero_probability {slots keyDim factorDim valueDim : Nat}
    (e : JointEvidence slots keyDim factorDim valueDim)
    (i : Fin slots) (hi : ¬ (e.occupied i = true ∧
      e.retention.keep i = true ∧ cellEligible e.scope (e.cells i))) :
    recordProbability e i = 0 := by
  classical
  unfold recordProbability
  apply Finset.sum_eq_zero
  intro side hs
  unfold jointProbability atomWeight atomEligible
  simp [hi]

/-- One training objective for the shared WSUA trajectory.
    The auxiliary exact/source counterfactual terms are applied to the same
    model trajectory; they are not independent architecture-specific losses. -/
structure UnifiedLossTerms where
  tokenCrossEntropy : ℝ
  exactCounterfactual : ℝ
  sourceCounterfactual : ℝ

noncomputable def unifiedObjective (terms : UnifiedLossTerms) : ℝ :=
  terms.tokenCrossEntropy +
    (3 / 100 : ℝ) * terms.exactCounterfactual +
    (3 / 100 : ℝ) * terms.sourceCounterfactual

theorem unifiedObjective_dominates_token_loss
    (terms : UnifiedLossTerms)
    (hExact : 0 ≤ terms.exactCounterfactual)
    (hSource : 0 ≤ terms.sourceCounterfactual) :
    terms.tokenCrossEntropy ≤ unifiedObjective terms := by
  unfold unifiedObjective
  have hw : 0 ≤ (3 / 100 : ℝ) := by norm_num
  nlinarith [
    mul_nonneg hw hExact,
    mul_nonneg hw hSource
  ]

theorem unifiedObjective_nonneg
    (terms : UnifiedLossTerms)
    (hToken : 0 ≤ terms.tokenCrossEntropy)
    (hExact : 0 ≤ terms.exactCounterfactual)
    (hSource : 0 ≤ terms.sourceCounterfactual) :
    0 ≤ unifiedObjective terms := by
  have hmain := unifiedObjective_dominates_token_loss terms hExact hSource
  linarith

/-- One state contains recurrent workspace, the one synaptic matrix, one
    shared typed/moment record table, and bounded per-row statistics. -/
structure SystemState (hidden keyDim factorDim valueDim slots : Nat) where
  recurrent : Vec hidden
  workspace : Vec hidden
  synaptic : SynMatrix keyDim valueDim
  cells : Fin slots → SharedCell keyDim factorDim valueDim
  history : Fin slots → HistorySignal
  occupied : Fin slots → Bool
  isProtected : Fin slots → Bool
  cursor : Nat

/-- The complete shared evidence innovation passed to the one coupled
    state-update operator. Its posterior, read and row marginals are tied
    together; there are no independent memory-specific posterior streams. -/
structure JointInnovation (slots keyDim factorDim valueDim : Nat) where
  evidence : JointEvidence slots keyDim factorDim valueDim
  posterior : JointAtom slots → ℝ
  value : JointAtom slots → Vec valueDim
  read : Vec valueDim
  rowMass : Fin slots → ℝ
  posteriorNonneg : ∀ a, 0 ≤ posterior a
  posteriorNormalized : ∑ a, posterior a = 1
  readIsPosteriorExpectation : ∀ j,
    read j = ∑ a, posterior a * value a j
  rowMassConsistent : ∀ i,
    rowMass i = ∑ side : Bool, posterior (Sum.inr (i, side))

/-- One joint proposal for every non-synaptic coordinate of the state,
    including the active workspace, shared record table, history statistics
    and decoded output. These are fields of one product-state result. -/
structure JointStateProposal
    (hidden keyDim factorDim valueDim slots outputDim : Nat) where
  recurrent : Vec hidden
  workspace : Vec hidden
  cells : Fin slots → SharedCell keyDim factorDim valueDim
  occupied : Fin slots → Bool
  history : Fin slots → HistorySignal
  output : Vec outputDim

/-- Construct the one innovation from two query evaluations of the same
    prior evidence support. Both posterior maps share the same atom type and
    eligibility relation; the gate is convex. -/
noncomputable def jointInnovationFromHops
    {slots keyDim factorDim valueDim : Nat}
    (first second : JointEvidence slots keyDim factorDim valueDim)
    (mix : ℝ) (hmix : 0 ≤ mix ∧ mix ≤ 1) :
    JointInnovation slots keyDim factorDim valueDim where
  evidence := second
  posterior := twoHopProbability first second mix
  value := twoHopValue first second mix
  read := twoHopRead first second mix
  rowMass := twoHopRecordProbability first second mix
  posteriorNonneg := by
    intro a
    exact twoHopProbability_nonneg first second mix a hmix.1 hmix.2
  posteriorNormalized := twoHopProbability_normalized first second mix hmix.1 hmix.2
  readIsPosteriorExpectation := by
    intro j
    exact twoHopRead_is_posterior_expectation
      first second mix hmix.1 hmix.2 j
  rowMassConsistent := by
    intro i
    rfl

/-- One learned joint update over the complete non-synaptic state. COG,
    record commitment, history adaptation and decoding are not exposed as
    independent subsystem callbacks: they jointly propose one product-state
    result from the same prior state and one normalized innovation. -/
structure SystemKernel (hidden inputDim keyDim factorDim valueDim slots outputDim : Nat) where
  makeQuery : Vec hidden → Vec hidden → Vec inputDim →
    FactorQuery keyDim factorDim
  refinementProjection : Fin valueDim → Fin keyDim → ℝ
  refinementGain : ℝ
  refinementGainBounds : 0 ≤ refinementGain ∧ refinementGain ≤ 1
  makeScope : SystemState hidden keyDim factorDim valueDim slots →
    Vec inputDim → QueryScope
  makeScopeCursor : ∀ (M : SystemState hidden keyDim factorDim valueDim slots)
    (x : Vec inputDim), (makeScope M x).queryPosition = M.cursor
  weights : ScoreWeights
  hopMix : ℝ
  hopMixBounds : 0 ≤ hopMix ∧ hopMix ≤ 1
  synapticScore : SynMatrix keyDim valueDim →
    FactorQuery keyDim factorDim → ℝ
  synapticValue : SynMatrix keyDim valueDim →
    FactorQuery keyDim factorDim → Vec valueDim
  synapticDecay : Fin keyDim → ℝ
  synapticDecayRadius : ℝ
  synapticDecayRadiusNonneg : 0 ≤ synapticDecayRadius
  synapticDecayRadiusBound : synapticDecayRadius ≤ 1
  synapticDecayNonneg : ∀ i, 0 ≤ synapticDecay i
  synapticDecayBound : ∀ i, synapticDecay i ≤ synapticDecayRadius
  synapticEraseDirection : FactorQuery keyDim factorDim →
    Vec valueDim → Vec keyDim
  synapticEraseGain : ℝ
  synapticEraseGainBounds : 0 ≤ synapticEraseGain ∧ synapticEraseGain ≤ 1
  synapticEraseDirectionBound :
    ∀ (q : FactorQuery keyDim factorDim) (z : Vec valueDim),
      dot (synapticEraseDirection q z) (synapticEraseDirection q z) ≤ 1
  synapticWriteAddress : FactorQuery keyDim factorDim →
    Vec valueDim → Vec keyDim
  synapticWriteTarget : Vec inputDim → FactorQuery keyDim factorDim →
    Vec valueDim → Vec valueDim
  synapticWriteGain : ℝ
  synapticWriteGainNonneg : 0 ≤ synapticWriteGain
  synapticWriteGainAddressBound :
    ∀ (q : FactorQuery keyDim factorDim) (z : Vec valueDim),
      synapticWriteGain *
        dot (synapticWriteAddress q z) (synapticWriteAddress q z) ≤ 1
  synapticResidualMix : ℝ
  synapticResidualMixBounds :
    0 ≤ synapticResidualMix ∧ synapticResidualMix ≤ 1
  retentionBudget : Nat
  retentionBudgetBound : retentionBudget ≤ slots
  selectRetention : SystemState hidden keyDim factorDim valueDim slots →
    FactorQuery keyDim factorDim → RetentionChoice slots
  retentionValid :
    ∀ (M : SystemState hidden keyDim factorDim valueDim slots)
      (q : FactorQuery keyDim factorDim),
      retentionFeasible M.occupied M.isProtected
        (selectRetention M q) retentionBudget
  retentionOptimal :
    ∀ (M : SystemState hidden keyDim factorDim valueDim slots)
      (q : FactorQuery keyDim factorDim)
      (alternative : RetentionChoice slots),
      retentionFeasible M.occupied M.isProtected alternative retentionBudget →
      totalRetentionUtility
        (fun i => retentionUtility weights q (M.cells i) (M.history i))
        alternative ≤
      totalRetentionUtility
        (fun i => retentionUtility weights q (M.cells i) (M.history i))
        (selectRetention M q)
  jointUpdate :
    SystemState hidden keyDim factorDim valueDim slots →
    Vec inputDim →
    JointInnovation slots keyDim factorDim valueDim →
    JointStateProposal hidden keyDim factorDim valueDim slots outputDim
  jointUpdateValid :
    ∀ (M : SystemState hidden keyDim factorDim valueDim slots)
      (x : Vec inputDim)
      (innovation : JointInnovation slots keyDim factorDim valueDim),
      let proposal := jointUpdate M x innovation
      (∀ i, M.isProtected i = true →
        proposal.cells i = M.cells i ∧ proposal.occupied i = true) ∧
      (∀ i, innovation.evidence.retention.keep i = true →
        proposal.cells i = M.cells i ∧ proposal.occupied i = true) ∧
      (Finset.univ.filter (fun i => proposal.occupied i = true)).card ≤
        retentionBudget
/-- Evidence and refined query consumed by exactly one product-state step. -/
structure SystemStepEvidence (slots keyDim factorDim valueDim : Nat) where
  refinedQuery : FactorQuery keyDim factorDim
  innovation : JointInnovation slots keyDim factorDim valueDim

noncomputable def systemStepEvidence
    {hidden inputDim keyDim factorDim valueDim slots outputDim : Nat}
    (K : SystemKernel hidden inputDim keyDim factorDim valueDim slots outputDim)
    (M : SystemState hidden keyDim factorDim valueDim slots)
    (x : Vec inputDim) : SystemStepEvidence slots keyDim factorDim valueDim := by
  let q1 := K.makeQuery M.recurrent M.workspace x
  let scope := K.makeScope M x
  let retention : RetentionChoice slots := K.selectRetention M q1
  have _hRetention := K.retentionValid M q1
  have _hRetentionOptimal := K.retentionOptimal M q1
  let evidence1 : JointEvidence slots keyDim factorDim valueDim :=
    { query := q1
      scope := scope
      weights := K.weights
      cells := M.cells
      history := M.history
      occupied := M.occupied
      retention := retention
      synapticScore := K.synapticScore M.synaptic q1
      synapticValue := K.synapticValue M.synaptic q1 }
  let z1 := jointRead evidence1
  let q2 := cogTwoHopRefine q1 K.refinementProjection z1 K.refinementGain
  let evidence2 : JointEvidence slots keyDim factorDim valueDim :=
    evidenceAtQuery evidence1 q2
      (K.synapticScore M.synaptic q2) (K.synapticValue M.synaptic q2)
  exact { refinedQuery := q2
          innovation := jointInnovationFromHops evidence1 evidence2
            K.hopMix K.hopMixBounds }

/-- The second-hop evidence used by the state transition is bound to the
    absolute cursor of the prior state; its source-prefix checks cannot use
    an independently chosen future or stale query position. -/
theorem systemStepEvidence_queryPosition_eq_cursor
    {hidden inputDim keyDim factorDim valueDim slots outputDim : Nat}
    (K : SystemKernel hidden inputDim keyDim factorDim valueDim slots outputDim)
    (M : SystemState hidden keyDim factorDim valueDim slots)
    (x : Vec inputDim) :
    (systemStepEvidence K M x).innovation.evidence.scope.queryPosition =
      M.cursor := by
  simp [systemStepEvidence, jointInnovationFromHops, evidenceAtQuery,
    K.makeScopeCursor]

noncomputable def systemStepProposal
    {hidden inputDim keyDim factorDim valueDim slots outputDim : Nat}
    (K : SystemKernel hidden inputDim keyDim factorDim valueDim slots outputDim)
    (M : SystemState hidden keyDim factorDim valueDim slots)
    (x : Vec inputDim) :
    JointStateProposal hidden keyDim factorDim valueDim slots outputDim :=
  K.jointUpdate M x (systemStepEvidence K M x).innovation


/-- One mathematical WSUA transition. All subsystems observe the same prior
    state, the same two-hop shared evidence posterior and the same read.
    A single coupled update proposes recurrent state, workspace, records,
    history and output. The one synaptic matrix is updated by the explicit
    decay/erase/continuous-write operator. -/
noncomputable def systemStep
    {hidden inputDim keyDim factorDim valueDim slots outputDim : Nat}
    (K : SystemKernel hidden inputDim keyDim factorDim valueDim slots outputDim)
    (M : SystemState hidden keyDim factorDim valueDim slots)
    (x : Vec inputDim) :
    SystemState hidden keyDim factorDim valueDim slots × Vec outputDim := by
  let stepEvidence := systemStepEvidence K M x
  let q2 := stepEvidence.refinedQuery
  let innovation := stepEvidence.innovation
  let proposal := systemStepProposal K M x
  let eraseDirection := K.synapticEraseDirection q2 innovation.read
  let writeAddress := K.synapticWriteAddress q2 innovation.read
  let writeTarget := K.synapticWriteTarget x q2 innovation.read
  have _hSynapticPrecondition :=
    synapticPrecondition_frobenius_nonexpansive K.synapticDecay eraseDirection
      M.synaptic K.synapticDecayRadius K.synapticEraseGain
      K.synapticDecayRadiusNonneg K.synapticDecayRadiusBound
      K.synapticDecayNonneg K.synapticDecayBound
      K.synapticEraseGainBounds
      (K.synapticEraseDirectionBound q2 innovation.read)
  have _hResidualMix := K.synapticResidualMixBounds
  have _hWriteGain :=
    K.synapticWriteGainAddressBound q2 innovation.read
  have _hWriteCoefficient :=
    synapticWriteByMix_oldReadCoefficient_bounds (valueDim := valueDim)
      K.synapticResidualMix K.synapticWriteGain writeAddress
      K.synapticResidualMixBounds.1 K.synapticResidualMixBounds.2
      K.synapticWriteGainNonneg _hWriteGain
  let sNext := unifiedSynapticOperatorWithMix K.synapticResidualMix
    K.synapticDecay eraseDirection writeAddress M.synaptic
    K.synapticEraseGain K.synapticWriteGain writeTarget
  let next : SystemState hidden keyDim factorDim valueDim slots :=
    { recurrent := proposal.recurrent
      workspace := proposal.workspace
      synaptic := sNext
      cells := proposal.cells
      history := proposal.history
      occupied := proposal.occupied
      isProtected := M.isProtected
      cursor := M.cursor + 1 }
  exact (next, proposal.output)

/-- Every protected record survives the actual one-step transition. -/
theorem systemStep_preserves_protected
    {hidden inputDim keyDim factorDim valueDim slots outputDim : Nat}
    (K : SystemKernel hidden inputDim keyDim factorDim valueDim slots outputDim)
    (M : SystemState hidden keyDim factorDim valueDim slots)
    (x : Vec inputDim) (i : Fin slots)
    (hp : M.isProtected i = true) :
    (systemStep K M x).1.cells i = M.cells i ∧
      (systemStep K M x).1.occupied i = true := by
  have h := (K.jointUpdateValid M x (systemStepEvidence K M x).innovation).1 i hp
  simpa [systemStep, systemStepProposal] using h

/-- Every row selected by SET's retention mask survives unchanged and
    occupied after the actual product-state transition. -/
theorem systemStep_preserves_retained
    {hidden inputDim keyDim factorDim valueDim slots outputDim : Nat}
    (K : SystemKernel hidden inputDim keyDim factorDim valueDim slots outputDim)
    (M : SystemState hidden keyDim factorDim valueDim slots)
    (x : Vec inputDim) (i : Fin slots)
    (hk : (systemStepEvidence K M x).innovation.evidence.retention.keep i = true) :
    (systemStep K M x).1.cells i = M.cells i ∧
      (systemStep K M x).1.occupied i = true := by
  have h := (K.jointUpdateValid M x (systemStepEvidence K M x).innovation).2.1 i hk
  simpa [systemStep, systemStepProposal] using h

/-- The actual transition respects the same global occupied-slot budget
    used by SET; it cannot allocate a second hidden record table. -/
theorem systemStep_respects_capacity
    {hidden inputDim keyDim factorDim valueDim slots outputDim : Nat}
    (K : SystemKernel hidden inputDim keyDim factorDim valueDim slots outputDim)
    (M : SystemState hidden keyDim factorDim valueDim slots)
    (x : Vec inputDim) :
    (Finset.univ.filter (fun i => (systemStep K M x).1.occupied i = true)).card ≤
      K.retentionBudget := by
  have h := (K.jointUpdateValid M x (systemStepEvidence K M x).innovation).2.2
  simpa [systemStep, systemStepProposal] using h
theorem systemStep_advances_one_event
    {hidden inputDim keyDim factorDim valueDim slots outputDim : Nat}
    (K : SystemKernel hidden inputDim keyDim factorDim valueDim slots outputDim)
    (M : SystemState hidden keyDim factorDim valueDim slots)
    (x : Vec inputDim) :
    (systemStep K M x).1.cursor = M.cursor + 1 := by
  simp [systemStep]

end PNDS.WSUAUnified.Joint
