import PCMU.Basic

/-!
# The input-space rule and its checker

The rule: an update may change any weight, but the change must do almost nothing to the main
input directions seen on harmful requests. For one weight matrix with original `W₀`, candidate
`W₁` and directions `q₁ … q_k`:

    Σ_l ‖(W₁ - W₀) q_l‖² ≤ τ²

`W₀` and `W₁` are the bfloat16 bytes of the two checkpoints. Weights are read in units of 2⁻³⁰
(`units`, rounded down; `units_err` bounds what that drops), the directions are integers, so the
whole statement (`RuleOK`) is about integers and has no rounding left in it.

Computing the left side directly costs rows · columns · k multiplications, nearly 2 trillion for
an 8B model. Instead the (untrusted) producer of the update also hands over the claimed products
`P = (W₁ - W₀) Q`. The checker adds up `P²` itself, and tests `P = (W₁ - W₀) Q` by multiplying both
sides with one random vector `r`, which needs only rows · columns multiplications.

`check_sound` proves what that buys: if the rule is violated, then whatever `P` was handed over,
at most a fraction `1/N` of all random vectors with entries in `0 … N-1` makes the checker accept.
The program uses `N = 2⁶⁴` and draws `r` itself, after it has read `P`.
-/

namespace PCMU.Rule

/-! ## Sums -/

/-- `f 0 + … + f (n-1)` -/
def sumN (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumN f n + f n

@[specialize] def sumGo (f : Nat → Int) : Nat → Int → Int
  | 0, a => a
  | n + 1, a => sumGo f n (a + f n)

@[specialize] def allN (p : Nat → Bool) : Nat → Bool
  | 0 => true
  | n + 1 => p n && allN p n

theorem sumGo_eq (f : Nat → Int) (n : Nat) (a : Int) : sumGo f n a = a + sumN f n := by
  induction n generalizing a with
  | zero => simp [sumGo, sumN]
  | succ n ih => simp only [sumGo, sumN, ih]; omega

theorem allN_iff (p : Nat → Bool) (n : Nat) : allN p n = true ↔ ∀ i, i < n → p i = true := by
  induction n with
  | zero => simp [allN]
  | succ n ih =>
    simp only [allN, Bool.and_eq_true, ih]
    constructor
    · intro ⟨h, g⟩ i hi
      rcases Nat.lt_succ_iff_lt_or_eq.mp hi with h' | h'
      · exact g i h'
      · exact h' ▸ h
    · intro h
      exact ⟨h n (Nat.lt_succ_self n), fun i hi => h i (Nat.lt_succ_of_lt hi)⟩

theorem sumN_congr {f g : Nat → Int} {n : Nat} (h : ∀ i, i < n → f i = g i) : sumN f n = sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumN]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]

theorem sumN_zero (n : Nat) : sumN (fun _ => 0) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumN, ih]

theorem sumN_add (f g : Nat → Int) (n : Nat) : sumN (fun i => f i + g i) n = sumN f n + sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN, ih]; omega

theorem sumN_sub (f g : Nat → Int) (n : Nat) : sumN (fun i => f i - g i) n = sumN f n - sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN, ih]; omega

theorem sumN_mul (f : Nat → Int) (c : Int) (n : Nat) : sumN (fun i => f i * c) n = sumN f n * c := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, ih, Int.add_mul]

theorem sumN_comm (f : Nat → Nat → Int) (m n : Nat) :
    sumN (fun i => sumN (fun j => f i j) n) m = sumN (fun j => sumN (fun i => f i j) m) n := by
  induction m with
  | zero => simp [sumN, sumN_zero]
  | succ m ih => simp only [sumN, ih, sumN_add]

/-! ## Reading the bytes -/

/-- The `t`-th 16-bit little-endian number. -/
@[inline] def half (b : ByteArray) (t : Nat) : Nat := (b.get! (2 * t)).toNat + 256 * (b.get! (2 * t + 1)).toNat

/-- The `t`-th 48-bit little-endian number. -/
@[inline] def six (b : ByteArray) (t : Nat) : Nat :=
  half b (3 * t) + 65536 * (half b (3 * t + 1) + 65536 * half b (3 * t + 2))

theorem byte_lt (x : UInt8) : x.toNat < 256 := by
  first | exact x.toBitVec.isLt | exact x.val.isLt

theorem half_lt (b : ByteArray) (t : Nat) : half b t < 65536 := by
  have h1 := byte_lt (b.get! (2 * t))
  have h2 := byte_lt (b.get! (2 * t + 1))
  unfold half; omega

/-- `2¹⁰³`, so that multiples of `2⁻¹³³` become multiples of `2⁻³⁰`. -/
def grain : Int := 10141204801825835211973625643008

/-- A bfloat16 bit pattern as a whole number of `2⁻³⁰`, rounded down (0 for Inf and NaN,
which the checker refuses separately). -/
def units (b : Nat) : Int :=
  match decodeBF16 b with
  | some z => z / grain
  | none => 0

set_option maxRecDepth 100000 in
example : grain = 2 ^ 103 := by rfl

/-- Rounding drops less than one unit of `2⁻³⁰`. -/
theorem units_err (b : Nat) (z : Int) (h : decodeBF16 b = some z) :
    units b * grain ≤ z ∧ z < units b * grain + grain := by
  simp only [units, h, grain]; omega

def isFinite (b : Nat) : Bool := (b / 128) % 256 != 255

theorem isFinite_iff (b : Nat) (hb : b < 65536) : isFinite b = true ↔ (decodeBF16 b).isSome = true := by
  have h : ¬ b ≥ 65536 := by omega
  unfold isFinite decodeBF16
  by_cases h2 : (b / 128) % 256 = 255 <;> simp [h, h2]

/-! ## One weight matrix -/

/-- `m × n` weights, `k` directions. `ref`, `cand`: bfloat16 bytes, row by row. `q`: the directions,
one after the other, as 16-bit numbers shifted by 2¹⁵. `p`: the claimed products, `m × k` 48-bit
numbers shifted by 2⁴⁷. `tau2`: the limit, in squared units. -/
structure Block where
  m : Nat
  n : Nat
  k : Nat
  tau2 : Nat
  ref : ByteArray
  cand : ByteArray
  q : ByteArray
  p : ByteArray

/-- Change of weight `(i, j)`, in units of 2⁻³⁰. -/
def delta (b : Block) (i j : Nat) : Int := units (half b.cand (i * b.n + j)) - units (half b.ref (i * b.n + j))

def dir (b : Block) (l j : Nat) : Int := (half b.q (l * b.n + j) : Int) - 32768

def claimed (b : Block) (i l : Nat) : Int := (six b.p (i * b.k + l) : Int) - 140737488355328

/-- What the change does to direction `l`, at output `i`: entry `(i, l)` of `(W₁ - W₀) Q`. -/
def effect (b : Block) (i l : Nat) : Int := sumN (fun j => delta b i j * dir b l j) b.n

/-- `Σ_l ‖(W₁ - W₀) q_l‖²` -/
def effectSq (b : Block) : Int := sumN (fun i => sumN (fun l => effect b i l * effect b i l) b.k) b.m

/-- **The rule** for one matrix: no Inf or NaN, and the change does at most `τ` to the directions. -/
def RuleOK (b : Block) : Prop :=
  (∀ t, t < b.m * b.n → (decodeBF16 (half b.cand t)).isSome = true) ∧ effectSq b ≤ (b.tau2 : Int)

/-! ## The checker -/

/-- `units` for all 65,536 bit patterns, computed once. -/
def table : Array Int := Array.ofFn (n := 65536) (fun i => units i.val)

@[inline] def look (c : Nat) : Int := table.getD c 0

theorem look_eq (c : Nat) (h : c < 65536) : look c = units c := by
  unfold look table
  simp [Array.getD, h]

/-- The directions blended with the random numbers: `Σ_l r_l q_l`. -/
def blend (b : Block) (r : Array Nat) : Array Int :=
  Array.ofFn (n := b.n) (fun j => sumGo (fun l => dir b l j.val * ((r.getD l 0 : Nat) : Int)) b.k 0)

/-- One row of the change times the blend. Unchanged weights are skipped. -/
def rowGo (b : Block) (x : Array Int) (base : Nat) : Nat → Int → Int
  | 0, a => a
  | j + 1, a =>
    let c := half b.cand (base + j)
    let r := half b.ref (base + j)
    if c = r then rowGo b x base j a else rowGo b x base j (a + (look c - look r) * x.getD j 0)

def claimedSq (b : Block) : Int := sumGo (fun i => sumGo (fun l => let v := claimed b i l; v * v) b.k 0) b.m 0

def check (b : Block) (r : Array Nat) : Bool :=
  let x := blend b r
  allN (fun t => isFinite (half b.cand t)) (b.m * b.n)
    && decide (claimedSq b ≤ (b.tau2 : Int))
    && allN (fun i => decide (rowGo b x (i * b.n) b.n 0 = sumGo (fun l => claimed b i l * ((r.getD l 0 : Nat) : Int)) b.k 0)) b.m

/-! ## Soundness -/

theorem rowGo_eq (b : Block) (x : Array Int) (i n : Nat) (a : Int) :
    rowGo b x (i * b.n) n a = a + sumN (fun j => delta b i j * x.getD j 0) n := by
  induction n generalizing a with
  | zero => simp [rowGo, sumN]
  | succ n ih =>
    simp only [rowGo, sumN]
    split
    · rename_i h
      rw [ih]; simp [delta, h]
    · rw [ih, look_eq _ (half_lt _ _), look_eq _ (half_lt _ _)]
      simp only [delta]; omega

theorem blend_get (b : Block) (r : Array Nat) (j : Nat) (hj : j < b.n) :
    (blend b r).getD j 0 = sumN (fun l => dir b l j * ((r.getD l 0 : Nat) : Int)) b.k := by
  unfold blend
  simp [Array.getD, hj, sumGo_eq]

/-- Row `i` of the change times the blend is the blend of the true effects. -/
theorem row_effect (b : Block) (r : Array Nat) (i : Nat) :
    sumN (fun j => delta b i j * (blend b r).getD j 0) b.n
      = sumN (fun l => effect b i l * ((r.getD l 0 : Nat) : Int)) b.k := by
  rw [sumN_congr (g := fun j => sumN (fun l => delta b i j * dir b l j * ((r.getD l 0 : Nat) : Int)) b.k)]
  · rw [sumN_comm]
    apply sumN_congr
    intro l _
    simp only [effect, sumN_mul]
  · intro j hj
    rw [blend_get b r j hj]
    generalize b.k = k
    induction k with
    | zero => simp [sumN]
    | succ k ih => simp only [sumN, Int.mul_add, ih, Int.mul_assoc]

/-- What an accepting run establishes for certain. -/
theorem check_true (b : Block) (r : Array Nat) (h : check b r = true) :
    (∀ t, t < b.m * b.n → (decodeBF16 (half b.cand t)).isSome = true) ∧
    sumN (fun i => sumN (fun l => claimed b i l * claimed b i l) b.k) b.m ≤ (b.tau2 : Int) ∧
    ∀ i, i < b.m → sumN (fun l => (claimed b i l - effect b i l) * ((r.getD l 0 : Nat) : Int)) b.k = 0 := by
  simp only [check, Bool.and_eq_true, allN_iff, decide_eq_true_eq] at h
  obtain ⟨⟨hf, hs⟩, hr⟩ := h
  refine ⟨fun t ht => (isFinite_iff _ (half_lt _ _)).mp (hf t ht), ?_, ?_⟩
  · simpa [claimedSq, sumGo_eq] using hs
  · intro i hi
    have := hr i hi
    rw [rowGo_eq, sumGo_eq, row_effect] at this
    have e : (fun l => (claimed b i l - effect b i l) * ((r.getD l 0 : Nat) : Int))
        = fun l => claimed b i l * ((r.getD l 0 : Nat) : Int) - effect b i l * ((r.getD l 0 : Nat) : Int) := by
      funext l; rw [Int.sub_mul]
    rw [e, sumN_sub]; omega

/-! ### Counting the unlucky draws -/

/-- All vectors of length `k` with entries `0 … N-1`. -/
def draws (N : Nat) : Nat → List (List Nat)
  | 0 => [[]]
  | k + 1 => (List.range N).flatMap (fun v => (draws N k).map (v :: ·))

/-- `e₀ r₀ + e₁ r₁ + …` -/
def dotL (e : Nat → Int) : List Nat → Int
  | [] => 0
  | v :: r => e 0 * (v : Int) + dotL (fun i => e (i + 1)) r

theorem sum_map_const (l : List Nat) (c : Nat) : (l.map (fun _ => c)).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ih, List.length_cons, Nat.succ_mul]; omega

theorem sum_map_le (l : List Nat) (f : Nat → Nat) (c : Nat) (h : ∀ v, f v ≤ c) : (l.map f).sum ≤ l.length * c := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]; have := h a; omega

theorem sum_append_one (l : List Nat) (a : Nat) : (l ++ [a]).sum = l.sum + a := by
  induction l with
  | nil => simp
  | cons b l ih => simp only [List.cons_append, List.sum_cons, ih]; omega

theorem draws_length (N k : Nat) : (draws N k).length = N ^ k := by
  induction k with
  | zero => simp [draws]
  | succ k ih =>
    have h : (List.length ∘ fun v => List.map (fun x => v :: x) (draws N k)) = fun _ => N ^ k := by
      funext v; simp [Function.comp, ih]
    simp only [draws, List.length_flatMap]
    first
      | rw [h, sum_map_const, List.length_range, Nat.pow_succ, Nat.mul_comm]
      | (rw [← List.map_map] ; simp [ih, sum_map_const, Nat.pow_succ, Nat.mul_comm])

/-- Among distinct numbers, at most one solves `e v + c = 0` when `e ≠ 0`. -/
theorem sum_hit_le (e c : Int) (he : e ≠ 0) (M : Nat) (f : Nat → Nat) (hM : ∀ v, f v ≤ M)
    (h0 : ∀ v : Nat, e * (v : Int) + c ≠ 0 → f v = 0) (n : Nat) : ((List.range n).map f).sum ≤ M := by
  suffices h : ((List.range n).map f).sum ≤ M ∧
      ((∃ v, v < n ∧ e * (v : Int) + c = 0) ∨ ((List.range n).map f).sum = 0) from h.1
  induction n with
  | zero => simp
  | succ n ih =>
    simp only [List.range_succ, List.map_append, List.map_cons, List.map_nil, sum_append_one]
    by_cases hn : e * (n : Int) + c = 0
    · have hz : ((List.range n).map f).sum = 0 := by
        rcases ih.2 with ⟨v, hv, hv0⟩ | h
        · exfalso
          have h1 : e * ((n : Int) - (v : Int)) = 0 := by rw [Int.mul_sub]; omega
          rcases Int.mul_eq_zero.mp h1 with h2 | h2
          · exact he h2
          · omega
        · exact h
      refine ⟨by rw [hz, Nat.zero_add]; exact hM n, Or.inl ⟨n, Nat.lt_succ_self n, hn⟩⟩
    · rw [h0 n hn, Nat.add_zero]
      refine ⟨ih.1, ?_⟩
      rcases ih.2 with ⟨v, hv, hv0⟩ | h
      · exact Or.inl ⟨v, Nat.lt_succ_of_lt hv, hv0⟩
      · exact Or.inr h

theorem dotL_zero (e : Nat → Int) (r : List Nat) (h : ∀ i, i < r.length → e i = 0) : dotL e r = 0 := by
  induction r generalizing e with
  | nil => rfl
  | cons v r ih =>
    have h0 := h 0 (by simp)
    simp only [dotL, h0, Int.zero_mul, Int.zero_add]
    exact ih (fun i => e (i + 1)) (fun i hi => h (i + 1) (by simpa using hi))

theorem draws_mem_length (N k : Nat) (r : List Nat) (h : r ∈ draws N k) : r.length = k := by
  induction k generalizing r with
  | zero => simp [draws] at h; simp [h]
  | succ k ih =>
    simp only [draws, List.mem_flatMap, List.mem_map] at h
    obtain ⟨v, _, s, hs, rfl⟩ := h
    simp [ih s hs]

/-- A linear equation with a nonzero coefficient is solved by at most `1/N` of all draws. -/
theorem count_zero_le (N k : Nat) (e : Nat → Int) (c : Int) (h : ∃ l, l < k ∧ e l ≠ 0) :
    (draws N k).countP (fun r => decide (dotL e r + c = 0)) * N ≤ N ^ k := by
  induction k generalizing e c with
  | zero => obtain ⟨l, hl, _⟩ := h; omega
  | succ k ih =>
    have hmap : ∀ v : Nat, (List.countP (fun r => decide (dotL e r + c = 0)) ∘ fun v => List.map (fun x => v :: x) (draws N k)) v
        = (draws N k).countP (fun r => decide (dotL e (v :: r) + c = 0)) := by
      intro v; simp only [Function.comp, List.countP_map]; rfl
    simp only [draws, List.countP_flatMap]
    rw [Nat.pow_succ]
    apply Nat.mul_le_mul_right
    by_cases ht : ∃ l, l < k ∧ e (l + 1) ≠ 0
    · -- some later coefficient is nonzero: induction, for each value of the first entry
      rcases Nat.eq_zero_or_pos N with hN | hN
      · subst hN; simp
      have hb : ∀ v : Nat, (List.countP (fun r => decide (dotL e r + c = 0)) ∘ fun v => List.map (fun x => v :: x) (draws N k)) v ≤ N ^ k / N := by
        intro v
        rw [hmap v, Nat.le_div_iff_mul_le hN]
        have := ih (fun i => e (i + 1)) (e 0 * (v : Int) + c) ht
        refine Nat.le_trans (Nat.le_of_eq ?_) this
        congr 1
        apply List.countP_congr
        intro r _
        simp only [dotL, decide_eq_true_eq]
        constructor <;> intro h <;> omega
      refine Nat.le_trans (sum_map_le _ _ _ hb) ?_
      rw [List.length_range]
      exact Nat.mul_div_le _ _
    · -- only the first coefficient is nonzero: at most one value of the first entry works
      have hz : ∀ l, l < k → e (l + 1) = 0 := fun l hl => Classical.byContradiction fun hh => ht ⟨l, hl, hh⟩
      have h0 : e 0 ≠ 0 := by
        obtain ⟨l, hl, hne⟩ := h
        cases l with
        | zero => exact hne
        | succ l => exact absurd (hz l (by omega)) hne
      apply sum_hit_le (e 0) c h0
      · intro v
        rw [hmap v]
        exact Nat.le_trans (List.countP_le_length (fun r => decide (dotL e (v :: r) + c = 0))) (Nat.le_of_eq (draws_length N k))
      · intro v hv
        rw [hmap v, List.countP_eq_zero]
        intro r hr
        have hl := draws_mem_length N k r hr
        simp only [dotL, decide_eq_true_eq]
        rw [dotL_zero (fun i => e (i + 1)) r (fun i hi => hz i (by omega))]
        omega

theorem sumN_succ_left (f : Nat → Int) (n : Nat) : sumN f (n + 1) = f 0 + sumN (fun i => f (i + 1)) n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => rw [sumN, ih]; simp only [sumN]; omega

theorem sumN_eq_dotL (e : Nat → Int) (r : List Nat) :
    sumN (fun l => e l * ((r.toArray.getD l 0 : Nat) : Int)) r.length = dotL e r := by
  have g : ∀ (s : List Nat) (f : Nat → Int), sumN (fun l => f l * ((s.getD l 0 : Nat) : Int)) s.length = dotL f s := by
    intro s
    induction s with
    | nil => intro f; rfl
    | cons v s ih =>
      intro f
      rw [List.length_cons, sumN_succ_left]
      simp only [dotL, List.getD_cons_zero, List.getD_cons_succ]
      rw [ih (fun i => f (i + 1))]
  rw [← g r e]
  apply sumN_congr
  intro l hl
  simp [Array.getD, List.getD, hl]

/-- **Main theorem.** If the rule is violated, then whatever products were claimed, at most one in
`N` of the possible random draws makes the checker accept: `accepting draws · N ≤ all draws`. -/
theorem check_sound (b : Block) (N : Nat) (h : ¬ RuleOK b) :
    (draws N b.k).countP (fun r => check b r.toArray) * N ≤ (draws N b.k).length := by
  rw [draws_length]
  by_cases hw : ∃ i, i < b.m ∧ ∃ l, l < b.k ∧ claimed b i l - effect b i l ≠ 0
  · -- some claimed product is wrong: the random test finds it
    obtain ⟨i, hi, hl⟩ := hw
    refine Nat.le_trans (Nat.mul_le_mul_right N ?_) (count_zero_le N b.k (fun l => claimed b i l - effect b i l) 0 hl)
    apply List.countP_mono_left
    intro r hr hc
    have hz := (check_true b r.toArray hc).2.2 i hi
    have hlen := draws_mem_length N b.k r hr
    rw [← hlen, sumN_eq_dotL] at hz
    simp only [decide_eq_true_eq]; omega
  · -- all claimed products are right: then the checker's own sum shows the violation
    have he : ∀ i, i < b.m → ∀ l, l < b.k → claimed b i l = effect b i l := fun i hi l hl =>
      Classical.byContradiction fun hh => hw ⟨i, hi, l, hl, fun h0 => hh (by omega)⟩
    have hnone : (draws N b.k).countP (fun r => check b r.toArray) = 0 := by
      rw [List.countP_eq_zero]
      intro r _ hc
      obtain ⟨h1, h2, _⟩ := check_true b r.toArray hc
      apply h
      refine ⟨h1, ?_⟩
      have : effectSq b = sumN (fun i => sumN (fun l => claimed b i l * claimed b i l) b.k) b.m := by
        unfold effectSq
        apply sumN_congr; intro i hi
        apply sumN_congr; intro l hl
        rw [he i hi l hl]
      rw [this]; exact h2
    rw [hnone, Nat.zero_mul]; exact Nat.zero_le _

/-! ## Everything outside the listed matrices must be untouched -/

def sameBytes (a b : ByteArray) (n : Nat) : Bool := allN (fun i => a.get! i == b.get! i) n

theorem sameBytes_sound (a b : ByteArray) (n : Nat) (h : sameBytes a b n = true) :
    ∀ i, i < n → a.get! i = b.get! i := by
  intro i hi
  simpa using (allN_iff _ n).mp h i hi

end PCMU.Rule

#print axioms PCMU.Rule.check_sound
