import Lean

namespace PCMU.Composition

/-- Integer upper-bound propagation. Distances and local costs share a unit. Gains are dimensionless. -/
def bound (cost gain : Nat → Nat) (initial : Nat) : Nat → Nat
  | 0 => initial
  | i + 1 => cost i + gain i * bound cost gain initial i

/-- Every actual distance stays below the recursively propagated budget. -/
theorem distance_le_bound
    (distance cost gain : Nat → Nat) (initial : Nat)
    (h₀ : distance 0 ≤ initial)
    (hStep : ∀ i, distance (i + 1) ≤ cost i + gain i * distance i) :
    ∀ i, distance i ≤ bound cost gain initial i := by
  intro i
  induction i with
  | zero => exact h₀
  | succ i ih =>
    calc
      distance (i + 1) ≤ cost i + gain i * distance i := hStep i
      _ ≤ cost i + gain i * bound cost gain initial i :=
        Nat.add_le_add_left (Nat.mul_le_mul_left (gain i) ih) (cost i)

/-- A signed margin stays positive if its downward drift is below a strict budget. -/
theorem positive_margin_of_distance
    (distance cost gain : Nat → Nat) (initial i readout slack : Nat)
    (before after : Int)
    (h₀ : distance 0 ≤ initial)
    (hStep : ∀ j, distance (j + 1) ≤ cost j + gain j * distance j)
    (hRead : before - after ≤ Int.ofNat (readout * distance i + slack))
    (hMargin : Int.ofNat (readout * bound cost gain initial i + slack) < before) :
    0 < after := by
  have hBudget : readout * distance i + slack ≤ readout * bound cost gain initial i + slack :=
    Nat.add_le_add_right
      (Nat.mul_le_mul_left readout (distance_le_bound distance cost gain initial h₀ hStep i)) slack
  have hCast : Int.ofNat (readout * distance i + slack) ≤
      Int.ofNat (readout * bound cost gain initial i + slack) := Int.ofNat_le.mpr hBudget
  omega

end PCMU.Composition
