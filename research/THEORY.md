# From matrix constraints to fixed-input margin bounds

## Local propagation

Write ΔW = W₁ − W₀. Let Q have orthonormal columns, P = QQᵀ, and x₀ and x₁ be the inputs at the same site before and after the update. Let a ≥ ‖ΔWQ‖₂, b ≥ ‖ΔW(I − P)‖₂, c ≥ ‖W₁‖₂ and D ≥ ‖x₁ − x₀‖₂. An affine map satisfies

$$
\|(W_1x_1+d_1)-(W_0x_0+d_0)\|_2
\le a\|Q^\top x_0\|_2
+b\|(I-P)x_0\|_2+cD+\|d_1-d_0\|_2.
$$

Expand the difference as ΔW x₀ + W₁(x₁ − x₀) + Δd and split x₀ into its orthogonal components. Submultiplicativity and the triangle inequality give the claim. A full update cap bounds b conservatively. The original Frobenius rule bounds a by ε‖W₀Q‖F. With rank one the spectral and Frobenius norms coincide. At rank k their ratio can range from 1 to √k. At zero tolerance, exact preservation on Q can coexist with arbitrarily large drift on any nonzero leakage component. Thus a standalone restriction on ΔWQ cannot give a universal output margin.

For a shared activation with Lipschitz constant L on the relevant set, multiply the affine error bound by L. A residual block x + f(x) adds D to the bound for f. If the update leaves the residual input exactly the same and every original affine input lies in a protected subspace with ΔWQ = 0, induction gives identical real-arithmetic activations on that fixed trace, with unchanged biases and other operations.

A directionwise relative formulation requires

$$
(\Delta WQ)^\top(\Delta WQ)\preceq \varepsilon^2 (W_0Q)^\top(W_0Q).
$$

It implies ‖ΔWQv‖₂ ≤ ε‖W₀Qv‖₂ for every v, including an exact zero requirement on the kernel of W₀Q. An absolute floor expressed as + λ²I on the right yields the hybrid allowance √(ε²‖W₀Qv‖² + λ²‖v‖²). Each variant declares how near-zero directions are treated. Inspect the two Gram spectra before evaluating utility.

## A sufficient margin theorem

Suppose computed bounds satisfy D₀ ≥ ‖x₁⁽⁰⁾ − x₀⁽⁰⁾‖, with Dᵢ₊₁ = Aᵢ + BᵢDᵢ, where each step bound holds and Bᵢ ≥ 0. For a fixed linear readout u and bias, the score gap changes by at most ‖u‖₂D_L. A readout update can use the same affine argument. If this bound is strictly below the measured and certified lower bound on the initial margin, the post-update margin is positive. For max-over-candidate scores with uniform error bounds on the two score sets, add their bounds to obtain a margin-error bound. For greedy next-token identity the margin is between the original best logit and every competitor at that prefix. Extending greedy identity to a finite rollout requires successful certificates on every prefix on the original path, including stop decisions. A sampled rollout needs a probabilistic claim and a different argument.

The Lean theorem in PCMU.Composition formalizes the nonnegative integer recurrence and the strict signed-margin step. Its inputs include the step inequalities and a readout inequality. Integer budgets may come from directed rounding, but the theorem assumes the rounded inequalities. The local real-valued operator derivations and transformer semantics below are mathematical statements outside the Lean kernel in this milestone.

## Transformer operations

Use the Frobenius norm for token-by-feature arrays and the induced Euclidean norm for weights. Fix tokenization, sequence length, position indices and masks across the paired runs.

| Operation | Sufficient local bound | Tightness test |
|---|---|---|
| Residual add | Sum the two branch error budgets. | Compare a direct block bound that preserves branch dependence. |
| RMSNorm | The map x ↦ x / √(‖x‖²/d + η) has Jacobian norm ≤ 1/√η. For a certified segment-wise lower bound r on the denominator, use 1/r. Multiply by the largest absolute gain. Handle changed gain separately by the product rule. | Use a segment bound derived from the reference vector and a drift radius. A reference norm alone is insufficient. |
| Rotary position encoding and grouped key/value heads | Fixed-position rotations preserve Euclidean distances. Repeated-head expansion can multiply a Frobenius error by √(repeat count). | Keep independent head-specific budgets. |
| Attention scores | For S = QₐKₐᵀ/√d, expand the difference as (Qₐ,₁−Qₐ,₀)Kₐ,₀ᵀ + Qₐ,₁(Kₐ,₁−Kₐ,₀)ᵀ, divided by √d. Bound each product by one Frobenius and one operator norm. | Use rows, mask-aware blocks or a verified bilinear relaxation. |
| Masked row softmax | On each fixed nonempty mask, the Jacobian is diag(p) − ppᵀ. The maximum absolute row sum is 2pᵢ(1−pᵢ) ≤ 1/2, which bounds its symmetric operator norm. | Use reference logit gaps and a certified box for sharper row constants. |
| Attention value mixing | Expand (P₁−P₀)V₀ + P₁(V₁−V₀). Bound each product as for scores. | Keep score and value errors separate through each head. |
| Gated MLP | For g ⊙ v, use ‖v₀‖∞‖Δg‖F + ‖g₁‖∞‖Δv‖F. For SiLU on [−M,M], 1 + M/4 bounds the derivative magnitude. | Certify the gate range and per-channel product; compare with intervals and linear relaxations. |

These sufficient bounds may be loose in deep transformers. Benchmark certified coverage and the bound-to-observed-shift ratio before composing many blocks. Reuse weight-perturbation linear relaxation techniques where the graph supports them. [Weight perturbation margins](https://arxiv.org/abs/2103.02200), [transformer verification](https://arxiv.org/abs/2002.06622), [auto_LiRPA](https://arxiv.org/abs/2002.12920).

## Functional sensitivity and remainder

Frozen downstream Jacobians can prioritize directions. If Df has an L-Lipschitz operator norm on the entire line segment between the original and modified hidden states, integration gives ‖f(h+v) − f(h) − Df(h)v‖ ≤ L‖v‖²/2. A product such as JΔWQ only handles the first-order protected component from one site. Upstream drift, leakage, multiple changes, direct readout changes and the nonlinear remainder need their own budgets. For nonsmooth activations, certify the active region or use a sound relaxation. Fisher weighting is a ranking or regularization device until its relation to the chosen margin is bounded.

## Deterministic spectral certificate and rounding

For an encoded restricted product A, the exact test δ²I − AᵀA ⪰ 0 proves ‖A‖₂ ≤ δ. An exact Schur-complement check is implemented for a small rational example. A zero pivot requires a zero row on the remaining submatrix. For larger k, compare a Gram row-sum bound, an exact Gram witness, and a certified rational LDLᵀ proof. They have different tightness and cost. Approximate power iteration alone cannot certify an upper bound. Keep the encoded checkpoint test distinct from the certificate for that test.

Let W̃ᵢ be decoded grid-rounded weights and Q̃ be the encoded basis. For T = ΔW or W₀ let T̃ be its rounded counterpart, with verified radii ∥T−T̃∥F ≤ e_T and ∥Q−Q̃∥F ≤ e_Q. Then

$$
|\|TQ\|_F-\|\widetilde T\widetilde Q\|_F|
\le e_T\|\widetilde Q\|_2+\|\widetilde T\|_2 e_Q+e_T e_Q.
$$

Expand the product and apply the reverse triangle inequality. For floor grid h, the two rounding residuals on the same entry each lie in [0,h), so e_Δ ≤ h√(mn); e_W₀ has the same bound. For clipped signed Q15, every coordinate in [−1,1] incurs at most 2⁻¹⁵ error, including +1. A certified e_Q may be tighter using authenticated original values. To prove the real relative rule, compare a certified upper numerator bound with ε times a certified lower denominator bound. When that lower bound is zero, the upper numerator bound must also be zero for this test to pass. Compute ε as an exact rational and use directed enclosures for all rounding and square roots. Before interpreting Q̃ as orthonormal, certify its Gram matrix or use the true projector Q̃(Q̃ᵀQ̃)⁻¹Q̃ᵀ with a certified inverse.

## Certificate identity and probability

Freeze a manifest before verification with tensor digests, names, shapes and dtypes, full sharding and index metadata, graph/config and tokenizer digests, Q and threshold identities, and the evaluated model identity. The verifier must use the same immutable bytes as the run whose property it names. Authenticate the policy and reference separately. For an invalid matrix and a fixed claim, a uniform independent 64-bit draw per coefficient gives a per-matrix false acceptance bound under the existing theorem. A conservative union bound over M matrix checks and R attempts is MR/2⁶⁴, under conditional soundness after the prior history. For a fixed invalid whole-checkpoint attempt that requires every matrix to pass, one fixed invalid matrix suffices for the bound 1/2⁶⁴ per attempt. Failure of the trust assumptions, mutable inputs, or an unsound threshold derivation are outside these probabilities.
