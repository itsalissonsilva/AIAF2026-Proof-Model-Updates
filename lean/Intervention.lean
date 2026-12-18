import Lean

open Lean

namespace PCMU.Intervention

/-- Each integer represents a bound on a common grid. The producer supplies
    the original oriented numerator gap, a paired loss and a separate loss,
    the ablated numerator cap, a bound on the denominator change and bounds
    on the ablated and intact denominators. -/
structure Claim where
  id : String
  d : Nat
  u : Nat
  separate : Nat
  cap : Nat
  change : Nat
  lower : Nat
  upper : Nat
  deriving FromJson

def valid (w : Claim) : Bool :=
  decide (w.u ≤ w.separate ∧ 0 < w.upper)

def sign (w : Claim) : Bool :=
  decide (w.u * w.lower + w.cap * w.change < w.d * w.lower)

/-- Transfer strict separation to any integer inputs satisfying the supplied
    inequalities. The common ablated denominator can grow above its floor. -/
theorem sign_sound (w : Claim) (accepted : sign w = true)
    (d u c t r : Nat) (gap : w.d ≤ d) (loss : u ≤ w.u) (cap : c ≤ w.cap)
    (drift : t ≤ w.change) (denom : w.lower ≤ r) :
    u * r + c * t < d * r := by
  have test : w.u * w.lower + w.cap * w.change < w.d * w.lower :=
    of_decide_eq_true accepted
  have strict : w.u < w.d := by
    have h : w.u * w.lower < w.d * w.lower :=
      Nat.lt_of_le_of_lt (Nat.le_add_right _ _) test
    exact Nat.lt_of_mul_lt_mul_right h
  have lift := Nat.mul_le_mul_right (r - w.lower) (Nat.le_of_lt strict)
  have change := Nat.mul_le_mul cap drift
  have l := Nat.mul_le_mul_right r loss
  have g := Nat.mul_le_mul_right r gap
  have e₁ : w.u * w.lower + w.u * (r - w.lower) = w.u * r := by
    rw [← Nat.mul_add, Nat.add_sub_of_le denom]
  have e₂ : w.d * w.lower + w.d * (r - w.lower) = w.d * r := by
    rw [← Nat.mul_add, Nat.add_sub_of_le denom]
  omega

def strong (w : Claim) : Bool :=
  decide (640 * (w.u * w.lower + w.cap * w.change) + w.upper * w.lower <
    640 * (w.d * w.lower))

theorem strong_sign (w : Claim) (accepted : strong w = true) : sign w = true := by
  have test : 640 * (w.u * w.lower + w.cap * w.change) + w.upper * w.lower <
    640 * (w.d * w.lower) := of_decide_eq_true accepted
  apply decide_eq_true
  omega

example : strong ⟨"threshold", 6, 3, 4, 2, 2, 2, 640⟩ = false := by decide
example : strong ⟨"above", 6, 3, 4, 2, 2, 2, 639⟩ = true := by decide
example : sign ⟨"tie", 5, 3, 4, 2, 2, 2, 3⟩ = false := by decide
example : sign ⟨"strict", 6, 3, 4, 2, 2, 2, 3⟩ = true := by decide
example : sign ⟨"zero", 6, 3, 4, 2, 0, 0, 3⟩ = false := by decide

end PCMU.Intervention

def main (args : List String) : IO UInt32 := do
  let [path] := args | return 2
  let input ← IO.FS.readFile path
  match (Json.parse input).bind (fromJson? (α := List PCMU.Intervention.Claim)) with
  | .error _ => return 2
  | .ok ws =>
    if ws.isEmpty then return 1
    let mut seen : Std.HashSet String := {}
    let mut joint := 0
    let mut baseline := 0
    let mut corrected := 0
    let mut strong := 0
    for w in ws do
      if w.id.isEmpty || seen.contains w.id || !PCMU.Intervention.valid w then return 1
      seen := seen.insert w.id
      if w.d > w.u then joint := joint + 1
      if w.d > w.separate then baseline := baseline + 1
      if PCMU.Intervention.sign w then corrected := corrected + 1
      if PCMU.Intervention.strong w then strong := strong + 1
    IO.println s!"Checked {ws.length} comparisons. Paired {joint}, separate {baseline}, corrected {corrected}, above 0.05 {strong}."
    return 0
