# Gemma and Qwen certificate design

## From the structural rule to a fixed preference

The previous Frobenius rule controls the change on a protected input subspace. On each fixed trace the layer analysis asks how that changes an actual computation. The first experiment limits the trainable update to Gemma's final MLP down projection. Nothing before its input or the residual addition depends on these weights. The frozen state supplies the projection input and the residual from the full forward pass. Captured final-stage tensors are exact binary32 values in the verifier. This restriction admits adaptation without requiring an abstraction through the unchanged prefix.

Gemma's post-MLP RMS normalization changes both the selected readout projection and its scale. For frozen residual $s$, unmodified down action $a$, perturbation $d$, and denominator $r=\sqrt{\epsilon+\|a+d\|^2/n}$, the final logit comparison has the sign of

$$\alpha r+\beta+\langle u,d\rangle.$$

The paper derives $\alpha,\beta,u$ from the residual, both gains and the two selected readout rows. We compute exact rationals for the dot products and both squared normalization factors. An integer square-root enclosure gives the signed logit interval and its absolute drift bound. A fixed winner and a sufficiently small symmetric drift bound are distinct criteria.

For the update family with fixed $A$ and $\|B\|_F\leq \rho$, the reachable perturbations on a given trace are exactly the ball of radius $D=\rho\|Ah\|$. The linear term of the normalizer cancels against part of the readout in the combined tangent. The directional enclosure keeps this cancellation and bounds the second-order remainder by $D^2/(2n r_{\min})$ when the residual coefficient is negative. Positive residual coefficients need only the convex tangent. The paper gives the full argument and the comparison against independent numerator and denominator ranges.

Qwen's final MLP lacks Gemma's post-feedforward RMS normalization. Its positive final normalization denominator leaves a linear signed numerator. The same fixed-factor family has a direct support-function bound on this numerator.
## Which evidence is checked where

| Obligation | Checked here | Remaining scope |
|---|---|---|
| Checkpoint identity | The exact checker hashes the selected snapshot and compares the effective gain, epsilon, projection, tied output rows and readout IDs against safetensors. The trace and trained factors also have content digests. | Trust the checkpoint parser, module map, tokenizer and recorded inference trace. Its correspondence to the prefix execution is checked empirically, without a verified prefix semantics or end-to-end floating-point enclosure. |
| Exact numerical obligations | Python lifts finite floats to exact dyadic grids, recomputes products and Gram actions, encloses square roots with integer arithmetic and emits the root interval and lower signed coefficient. Readout comparisons are interpreted over exact real suffix arithmetic on the encoded trace. | Independent verification currently uses the same Python algorithm and standard libraries. Lean does not independently hash inputs or derive the capture, normalization enclosure or Hessian constants. |
| Lean decision arithmetic | Lean proves soundness and endpoint completeness of the integer sign rule. The runner rejects empty, malformed, duplicate and nonpositive obligations. Common scaling maps each signed endpoint comparison to an exact integer comparison. | The mathematical bridge from interval inputs to the real normalized suffix is in the manuscript. This is a restricted partial end-to-end demonstrator with an explicit cut in the transformer. |
| Architectural depth | The relocation script measures actual forward drift and checks numerical upper-bound estimates using row RMS bounds, grouped key/value replication, RoPE, score and value product differences, fixed-mask softmax, both residuals and gated GELU. | Floating-point estimates and instrumentation outside the exact suffix experiment. Deeper coverage requires a relational representation or tighter certified graph transfer. |
| Behavioral meaning | The task is evaluation on held-out movie-review labels with an unfamiliar code. Anchors measure named preferences and a separate refusal-judgment proxy. | Full generation and policy enforcement require their own evidence and verification scope. |

## Experimental decisions

The six scratch training policies share a rank-four parameterization, train/development/evaluation splits and optimizer budget. For each seed the worst of the six best development losses determines the common target. Coefficient scaling after a selected checkpoint resolves development crossings without rereading held-out performance. The Safe LoRA arm applies the IBM implementation's approximate `CC^T / ||C||_F` projector and cosine rule to the one adapted matrix, with a 0.5 threshold. Projection decisions and accuracy matching are independently recorded. This is a scoped implementation rather than a reproduction across the original paper's architectures. [Official implementation](https://github.com/IBM/SafeLoRA/blob/main/model.py)

The held-out anchors use the same request IDs in both contexts. Pair selection is frozen using the reference standard prompt; the positive denominator can change with longer context. Paired prompt intervals condition on the three trained seeds. The GPU comparison uses the same per-site rank, so a distributed adapter has three times as many trainable coefficients as a last-layer adapter. The layer relocation ablation applies a fixed update learned at the last projection to earlier blocks as a controlled depth stress, without claiming it was retrained there.

The activation intervention adds and subtracts equal-norm perturbations at one last-layer input. The protected and random directions are derived on independent fitting traces. The intervention can establish local causal effects on named readouts. Role identity, token position, chat syntax and actual generated behavior require separate controls.
