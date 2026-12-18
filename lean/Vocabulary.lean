import Lean

open Lean

namespace PCMU.Vocabulary

/-- All distances use one integer grid. The producer bounds the effect of
    a factor ball above and the distance to every competing row below. -/
structure Witness where
  id : String
  winner : Nat
  size : Nat
  effect : Nat
  clearance : Nat
  deriving FromJson

def check (w : Witness) : Bool :=
  decide (1 < w.size ∧ w.winner < w.size ∧ w.effect < w.clearance)

/-- The common clearance certificate implies strict preference against every
    rival. The three inequalities are supplied by the numerical producer.
    A positive distance upper bound also handles an identical readout row
    conservatively. All terms in each comparison have matching units. -/
theorem winner_sound (w : Witness) (accepted : check w = true)
    (gap distance loss : Nat → Nat)
    (positive : ∀ j, j < w.size → j ≠ w.winner → 0 < distance j)
    (clear : ∀ j, j < w.size → j ≠ w.winner → w.clearance * distance j ≤ gap j)
    (bounded : ∀ j, j < w.size → j ≠ w.winner → loss j ≤ w.effect * distance j) :
    w.winner < w.size ∧ ∀ j, j < w.size → j ≠ w.winner → loss j < gap j := by
  have valid : 1 < w.size ∧ w.winner < w.size ∧ w.effect < w.clearance :=
    of_decide_eq_true accepted
  refine ⟨valid.2.1, ?_⟩
  intro j index different
  have smaller := Nat.mul_lt_mul_of_pos_right valid.2.2 (positive j index different)
  exact Nat.lt_of_le_of_lt (bounded j index different)
    (Nat.lt_of_lt_of_le smaller (clear j index different))

/-- A batch requires strict separation in every entry, including the final one. -/
theorem batch_sound (ws : List Witness) (verified : ws.all check = true)
    (w : Witness) (member : w ∈ ws) : w.effect < w.clearance := by
  have accepted := List.all_eq_true.mp verified w member
  have valid : 1 < w.size ∧ w.winner < w.size ∧ w.effect < w.clearance :=
    of_decide_eq_true accepted
  exact valid.2.2

end PCMU.Vocabulary

def main (args : List String) : IO UInt32 := do
  let [path] := args | return 2
  let input ← IO.FS.readFile path
  match (Json.parse input).bind (fromJson? (α := List PCMU.Vocabulary.Witness)) with
  | .error _ => return 2
  | .ok ws =>
    if ws.isEmpty || !(ws.all PCMU.Vocabulary.check) then
      IO.eprintln "REJECT vocabulary evidence"
      return 1
    let mut seen : Std.HashSet String := {}
    for w in ws do
      if w.id.isEmpty || seen.contains w.id then return 1
      seen := seen.insert w.id
    IO.println s!"ACCEPT {ws.length} vocabulary radius comparisons"
    return 0
