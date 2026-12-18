import Lean

open Lean

namespace PCMU.ScaleCover

/-- Coordinates are grid indices. A floor is a strict signed margin lower bound
    rounded down in units of 2^-30. Only positive floors may be emitted. -/
structure Piece where
  lo : Nat
  hi : Nat
  floor : Nat
  deriving FromJson

structure Claim where
  id : String
  pieces : List Piece
  deriving FromJson

def covers (grid start : Nat) : List Piece → Bool
  | [] => decide (start = grid)
  | p :: ps =>
    decide (p.lo = start ∧ p.lo < p.hi ∧ p.hi ≤ grid ∧ 0 < p.floor) && covers grid p.hi ps

/-- For any scale t in [0,1], instantiate left n with n/grid ≤ t.
    At an interior boundary this chooses the piece to the right.
    No rationality or discretization of the query point is needed. -/
theorem covered (grid : Nat) (ps : List Piece) (start : Nat) (accepted : covers grid start ps = true)
    (left : Nat → Prop) (inside : left start) (outside : ¬ left grid) :
    ∃ p ∈ ps, left p.lo ∧ ¬ left p.hi ∧ 0 < p.floor := by
  induction ps generalizing start with
  | nil =>
    have eq : start = grid := of_decide_eq_true accepted
    exact False.elim (outside (eq ▸ inside))
  | cons p rest ih =>
    simp only [covers, Bool.and_eq_true, decide_eq_true_eq] at accepted
    by_cases next : left p.hi
    · obtain ⟨q, mem, h⟩ := ih p.hi accepted.2 next
      exact ⟨q, List.mem_cons_of_mem _ mem, h⟩
    · exact ⟨p, by simp, accepted.1.1.symm ▸ inside, next, accepted.1.2.2.2⟩

/-- At t=1 set left n := n < grid. For other points set left n := n/grid ≤ t.
    The producer must justify the lower bound for all rivals and the entire
    second-site family on each closed interval, including both endpoints. -/
theorem sound (grid : Nat) (w : Claim) (accepted : covers grid 0 w.pieces = true)
    (left : Nat → Prop) (first : left 0) (last : ¬ left grid)
    (holds : Prop)
    (lower : ∀ p ∈ w.pieces, left p.lo → ¬ left p.hi → 0 < p.floor → holds) :
    holds := by
  obtain ⟨p, h, a, b, c⟩ := covered _ _ _ accepted left first last
  exact lower p h a b c

example : covers 8 0 [⟨0, 4, 1⟩, ⟨4, 8, 1⟩] = true := by decide
example : covers 8 0 [⟨0, 4, 1⟩, ⟨5, 8, 1⟩] = false := by decide
example : covers 8 0 [⟨0, 8, 0⟩] = false := by decide
example : covers 8 0 [⟨0, 6, 1⟩, ⟨4, 8, 1⟩] = false := by decide
example : covers 8 0 [⟨0, 7, 1⟩] = false := by decide

end PCMU.ScaleCover

def main (args : List String) : IO UInt32 := do
  let some (path, grid) := (match args with
    | [file] => some (file, 8)
    | [file, "refined"] => some (file, 128)
    | _ => none) | return 2
  let input ← IO.FS.readFile path
  match (Json.parse input).bind (fromJson? (α := List PCMU.ScaleCover.Claim)) with
  | .error _ => return 2
  | .ok ws =>
    if ws.isEmpty then return 1
    let mut seen : Std.HashSet String := {}
    for w in ws do
      if w.id.isEmpty || seen.contains w.id || !PCMU.ScaleCover.covers grid 0 w.pieces then
        IO.eprintln "REJECT scale cover"
        return 1
      seen := seen.insert w.id
    IO.println s!"ACCEPT {ws.length} scale covers"
    return 0
