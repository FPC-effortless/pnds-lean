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

/-- One unified synaptic matrix operator: decay, erase, then a single
    predictive-residual write. It is a synaptic-state operator, not the
    complete recurrent/record/workspace model transition. -/
def unifiedSynapticOperator {keyDim valueDim : Nat}
    (d : Fin keyDim → ℝ) (e f : Vec keyDim)
    (S : SynMatrix keyDim valueDim) (β η : ℝ) (y : Vec valueDim) :
    SynMatrix keyDim valueDim :=
  residualWrite (synapticPrecondition d e S β) f y η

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
          Real.exp ((a + b) + Real.log (n / 2)) := by congr 1 <;> ring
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
