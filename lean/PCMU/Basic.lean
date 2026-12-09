/-!
# Proof-Carrying Model Updates: the weight invariant and its checker

For every protected weight vector `v` (a gate row, up row or down column of a protected
neuron, or a protected layer-norm weight) the candidate checkpoint must satisfy

    Σ_i (v_candidate[i] - v_reference[i])² ≤ ε_v²

where the reference is always the original checkpoint.

Values arrive as raw bfloat16 bit patterns, copied byte-for-byte from the safetensors
files by the extractor. They are decoded here, exactly: a finite bfloat16 value is an
integer multiple of 2⁻¹³³ (the smallest subnormal), so `decodeBF16 b` is the integer
`N` with `value(b) = N · 2⁻¹³³`. With `ε_v = epsNum / epsDen` the invariant becomes the
integer inequality

    epsDen² · Σ_i (N_cand[i] - N_ref[i])² ≤ epsNum² · 2²⁶⁶

which `VecOK` states and `checkVec` decides. `checkCert_sound` proves that whenever the
executable checker answers `true`, every vector in the certificate satisfies `VecOK`.
Inf and NaN bit patterns make the check fail.
-/

namespace PCMU

/-- `2¹³³ · value(b)` for a finite bfloat16 bit pattern `b`, or `none` for Inf/NaN and
for anything that is not a 16-bit pattern.
Layout: 1 sign bit, 8 exponent bits (bias 127), 7 fraction bits.
Subnormal (`e = 0`): value = f · 2⁻¹³³.  Normal: value = (128 + f) · 2^(e - 134). -/
def decodeBF16 (b : Nat) : Option Int :=
  if b ≥ 65536 then none else
  let s := b / 32768
  let e := (b / 128) % 256
  let f := b % 128
  if e = 255 then none else
  let mag : Nat := if e = 0 then f else (128 + f) * 2 ^ (e - 1)
  some (if s = 1 then -(mag : Int) else (mag : Int))

/-- Decode a whole vector; `none` if any entry is not finite. -/
def decodeAll : List Nat → Option (List Int)
  | [] => some []
  | b :: bs =>
    match decodeBF16 b, decodeAll bs with
    | some x, some xs => some (x :: xs)
    | _, _ => none

/-- Specification: the sum of squared differences, written as a plain recursion. -/
def sqDist : List Int → List Int → Int
  | c :: cs, r :: rs => (c - r) * (c - r) + sqDist cs rs
  | _, _ => 0

/-- `2²⁶⁶`: squares of values scaled by `2¹³³`. -/
def scale2 : Int := 2 ^ 266

/-- One protected vector of a certificate: its name, its tolerance `ε = epsNum / epsDen`,
and the raw bfloat16 bit patterns of the candidate and the reference. -/
structure Vec where
  name : String
  epsNum : Nat
  epsDen : Nat
  cand : List Nat
  ref : List Nat
  deriving Repr

/-- The invariant for one vector, as a proposition. -/
def VecOK (v : Vec) : Prop :=
  ∃ cs rs, decodeAll v.cand = some cs ∧ decodeAll v.ref = some rs ∧
    cs.length = rs.length ∧ 0 < v.epsDen ∧
    (v.epsDen : Int) ^ 2 * sqDist cs rs ≤ (v.epsNum : Int) ^ 2 * scale2

/-- A certificate covers an expected number of protected vectors. -/
structure Cert where
  expected : Nat
  vecs : List Vec

/-- All vectors are present and every one satisfies the invariant. -/
def CertOK (c : Cert) : Prop :=
  c.vecs.length = c.expected ∧ ∀ v ∈ c.vecs, VecOK v

/-! ## The executable checker -/

/-- Tail-recursive accumulation used at run time. -/
def sqDistAcc : Int → List Int → List Int → Int
  | acc, c :: cs, r :: rs => sqDistAcc (acc + (c - r) * (c - r)) cs rs
  | acc, _, _ => acc

def checkVec (v : Vec) : Bool :=
  match decodeAll v.cand, decodeAll v.ref with
  | some cs, some rs =>
    cs.length == rs.length && decide (0 < v.epsDen) &&
      decide ((v.epsDen : Int) ^ 2 * sqDistAcc 0 cs rs ≤ (v.epsNum : Int) ^ 2 * scale2)
  | _, _ => false

def checkCert (c : Cert) : Bool :=
  c.vecs.length == c.expected && c.vecs.all checkVec

/-! ## Soundness -/

theorem sqDistAcc_eq (acc : Int) (cs rs : List Int) :
    sqDistAcc acc cs rs = acc + sqDist cs rs := by
  induction cs generalizing acc rs with
  | nil => cases rs <;> simp [sqDistAcc, sqDist]
  | cons c cs ih =>
    cases rs with
    | nil => simp [sqDistAcc, sqDist]
    | cons r rs => simp [sqDistAcc, sqDist, ih, Int.add_assoc]

theorem checkVec_sound (v : Vec) (h : checkVec v = true) : VecOK v := by
  unfold checkVec at h
  split at h
  · rename_i cs rs hc hr
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, sqDistAcc_eq,
      Int.zero_add] at h
    exact ⟨cs, rs, hc, hr, h.1.1, h.1.2, h.2⟩
  · exact absurd h (by simp)

/-- If the checker accepts a certificate, the invariant holds for every protected vector. -/
theorem checkCert_sound (c : Cert) (h : checkCert c = true) : CertOK c := by
  unfold checkCert at h
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at h
  exact ⟨h.1, fun v hv => checkVec_sound v (h.2 v hv)⟩

/-! ## Sanity checks of the decoder (evaluated by the kernel) -/

-- 1.0 = 0x3F80; 2¹³³ · 1 = 2¹³³
set_option maxRecDepth 100000 in
example : decodeBF16 0x3F80 = some (2 ^ 133) := by rfl
-- -2.0 = 0xC000
set_option maxRecDepth 100000 in
example : decodeBF16 0xC000 = some (-(2 ^ 134)) := by rfl
-- smallest positive subnormal 0x0001 = 2⁻¹³³
example : decodeBF16 0x0001 = some 1 := by decide
-- +Inf and a NaN are rejected
example : decodeBF16 0x7F80 = none := by decide
example : decodeBF16 0x7FC0 = none := by decide

end PCMU
