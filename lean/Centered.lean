import Lean
open Lean

namespace PCMU.Centered

structure Row where
  id : String
  gap : Nat
  loss : Nat
  lower : Nat
  both : Nat
  cap : Nat
  sq : Nat
  upper : Nat
  deriving FromJson

def grid : Nat := 2^40

def check (w : Row) (n : Nat) : Bool :=
  let k := w.lower * w.both
  decide ((640 * w.loss + n * w.upper) * k + 640 * (w.cap * w.sq * grid) <
    640 * w.gap * k)

/-- The same transfer gives strict sign for n = 0 and the 0.05 test for n = 1.
    The quantities here are scaled integers. The norm bounds are hypotheses. -/
theorem transfer (w : Row) (n : Nat) (ok : check w n = true)
    (d u l v c s r : Nat) (hd : w.gap ≤ d) (hu : u ≤ w.loss)
    (hl : w.lower ≤ l) (hv : w.both ≤ v) (hc : c ≤ w.cap)
    (hs : s ≤ w.sq) (hr : r ≤ w.upper) :
    (640 * u + n * r) * (l*v) + 640 * (c*s*grid) < 640 * d * (l*v) := by
  let a := 640 * w.loss + n * w.upper
  let b := 640 * w.gap
  let k := w.lower * w.both
  have test : a*k + 640 * (w.cap*w.sq*grid) < b*k := of_decide_eq_true ok
  have ab : a ≤ b := Nat.le_of_lt (Nat.lt_of_mul_lt_mul_right
    (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) test))
  have lk : k ≤ l*v := Nat.mul_le_mul hl hv
  have ea : a*k + a*(l*v-k) = a*(l*v) := by rw [← Nat.mul_add, Nat.add_sub_of_le lk]
  have eb : b*k + b*(l*v-k) = b*(l*v) := by rw [← Nat.mul_add, Nat.add_sub_of_le lk]
  have lift := Nat.mul_le_mul_right (l*v-k) ab
  have small : (640 * u + n*r) * (l*v) ≤ a * (l*v) :=
    Nat.mul_le_mul_right _ (Nat.add_le_add (Nat.mul_le_mul_left _ hu) (Nat.mul_le_mul_left _ hr))
  have large : b*(l*v) ≤ 640*d*(l*v) := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ hd)
  have err := Nat.mul_le_mul_left 640 (Nat.mul_le_mul_right grid (Nat.mul_le_mul hc hs))
  omega

/-- With rational weights cleared to integers, a strict bound at both ends
    survives any chord deficit up to the stated limit. -/
theorem chord (a b l r err value : Nat)
    (mass : 0 < a+b) (left : err < l) (right : err < r)
    (deficit : a*l + b*r ≤ value + (a+b)*err) : 0 < value := by
  have h := Nat.add_le_add (Nat.mul_le_mul_left a left) (Nat.mul_le_mul_left b right)
  change a*(err+1) + b*(err+1) ≤ _ at h
  rw [← Nat.add_mul, Nat.mul_add, Nat.mul_one] at h
  omega

example : check ⟨"equal", 2,1,grid,1,1,1,1⟩ 0 = false := by decide
example : check ⟨"strict", 3,1,grid,1,1,1,1⟩ 0 = true := by decide
example : check ⟨"border", 3,1,grid,1,1,1,640⟩ 1 = false := by decide
example : check ⟨"above", 3,1,grid,1,1,1,639⟩ 1 = true := by decide
example : check ⟨"zero", 9,1,0,1,0,1,1⟩ 0 = false := by decide
end PCMU.Centered

def main (args : List String) : IO UInt32 := do
  let [path] := args | return 2
  let input ← IO.FS.readFile path
  match (Json.parse input).bind (fromJson? (α := List PCMU.Centered.Row)) with
  | .error _ => return 2
  | .ok ws =>
    if ws.isEmpty then return 1
    let mut seen : Std.HashSet String := {}
    let mut accepted := 0
    let mut strong := 0
    for w in ws do
      if w.id.isEmpty || seen.contains w.id || w.upper == 0 then return 1
      seen := seen.insert w.id
      if PCMU.Centered.check w 0 then accepted := accepted + 1
      if PCMU.Centered.check w 1 then strong := strong + 1
    IO.println s!"Checked {ws.length} rows, accepted {accepted}, above 0.05 {strong}."
    return 0
