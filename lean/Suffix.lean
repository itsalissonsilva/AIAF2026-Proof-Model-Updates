import Lean

open Lean

namespace PCMU.Suffix

/-- Common-scale integer evidence for the sign of alpha * r + beta. The bounds on
    r and beta are obligations of the numerical verifier. -/
structure Witness where
  id : String
  alpha : Int
  betaLower : Int
  rootLo : Int
  rootHi : Int
  deriving FromJson

def lower (w : Witness) : Int :=
  w.alpha * (if 0 ≤ w.alpha then w.rootLo else w.rootHi) + w.betaLower

def check (w : Witness) : Bool :=
  decide (0 < w.rootLo ∧ w.rootLo ≤ w.rootHi ∧ 0 < lower w)

theorem check_sound (w : Witness) (h : check w = true)
    (r beta : Int) (hrlo : w.rootLo ≤ r) (hrhi : r ≤ w.rootHi)
    (hb : w.betaLower ≤ beta) : 0 < w.alpha * r + beta := by
  have hv : 0 < w.rootLo ∧ w.rootLo ≤ w.rootHi ∧ 0 < lower w := of_decide_eq_true h
  by_cases ha : 0 ≤ w.alpha
  · have hm := Int.mul_le_mul_of_nonneg_left hrlo ha
    have hp := hv.2.2
    simp only [lower, if_pos ha] at hp
    omega
  · have hneg : 0 ≤ -w.alpha := by omega
    have hm := Int.mul_le_mul_of_nonneg_left hrhi hneg
    simp only [Int.neg_mul] at hm
    have hp := hv.2.2
    simp only [lower, if_neg ha] at hp
    omega

theorem check_complete (w : Witness)
    (hlo : 0 < w.rootLo) (hinterval : w.rootLo ≤ w.rootHi)
    (h : ∀ r, w.rootLo ≤ r → r ≤ w.rootHi → 0 < w.alpha * r + w.betaLower) :
    check w = true := by
  apply decide_eq_true
  refine ⟨hlo, hinterval, ?_⟩
  by_cases ha : 0 ≤ w.alpha
  · simpa only [lower, if_pos ha] using h w.rootLo (Int.le_refl _) hinterval
  · simpa only [lower, if_neg ha] using h w.rootHi hinterval (Int.le_refl _)

end PCMU.Suffix

/-- Reject malformed or empty evidence. Each accepted leaf discharges one sign obligation. -/
def main (args : List String) : IO UInt32 := do
  match args with
  | [path] =>
    let text ← IO.FS.readFile path
    match (Json.parse text).bind (fromJson? (α := Array PCMU.Suffix.Witness)) with
    | .error message =>
      IO.eprintln s!"Invalid evidence: {message}"
      return 2
    | .ok rows =>
      if rows.isEmpty then
        IO.eprintln "Empty evidence"
        return 2
      let mut seen : Std.HashSet String := {}
      for row in rows do
        if seen.contains row.id || !PCMU.Suffix.check row then
          IO.eprintln s!"REJECT {row.id}"
          return 1
        seen := seen.insert row.id
      IO.println s!"ACCEPT {rows.size} signed suffix obligations"
      return 0
  | _ =>
    IO.eprintln "Usage: lean --run Suffix.lean PATH"
    return 2
