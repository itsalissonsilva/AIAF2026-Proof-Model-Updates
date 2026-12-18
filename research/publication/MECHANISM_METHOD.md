# Certifying the effect of a memory read

I test whether removing one contribution to a memory read still changes the preference between two tokens in the same direction after adaptation. The output and the intervention can be tested independently, since two networks that predict the same token may react differently to removing the read.

## Where to intervene

I follow the [Neuron Lens query neuron study](https://github.com/stdlogits/neuron-lens/blob/main/docs/findings/query-neurons.md) in splitting the raw output of one [Gated DeltaNet](https://arxiv.org/abs/2412.06464) head into terms indexed by key channel. I use the last position of the final linear attention layer in [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json), layer 22 counting from zero. If $S$ is the memory matrix with key coordinates as rows and $q$ includes the scaled query normalization, the read and the intervention are

$$
o=S^\top q,\qquad o^{-c}=o-q_c S^\top e_c .
$$

I leave $S$ and the other raw contributions intact, then recompute the gated normalization, output projection, residual paths, final softmax attention block, MLPs and readout. A rotated control uses a unit direction $v$ in place of $e_c$ and subtracts $(q^\top v)S^\top v$. I compare the sum of all terms against the original read and separately check the sequential recurrence against the chunked implementation in [Transformers 5.3.0](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py).

For two candidate answers $i,j$, let $m$ and $m^-$ be the target minus rival logit gaps for the intact and intervened runs. I measure $E=m-m^-$. Positive $E$ means that including the read favors the target relative to that rival. This claim depends on the position, intervention, prefix and token pair. It leaves open how the memory was written and whether other channels could substitute for this one.

## An update shared by both executions

Let $h,h^-$ denote the inputs to the final MLP down projection, and $y,y^-$ the two final residuals before the last RMS normalization. I take the captured binary32 values as exact inputs. Let $w$ be the difference of two vocabulary rows multiplied coordinatewise by the stored final gain, including Qwen's additive one. For the update $M$ to this projection, write

$$
N=w^\top(y+Mh),\qquad N^-=w^\top(y^-+Mh^-),\qquad
D_0=w^\top(y-y^-).
$$

For a rank-four adapter $BA$, I allow every $M=MP$ with Frobenius norm at most $b$, where $P$ projects orthogonally onto the rows of $A$. Within one seed all arms share the same budget, chosen to contain the largest fitted effective norm. Because the same matrix acts on both traces,

$$
\min_M {\rm sign}(D_0)(N-N^-)=|D_0|-\|w\|_2 b\|P(h-h^-)\|_2
$$

when $D_0$ is nonzero. Cauchy–Schwarz gives the inequality. Equality follows by taking the negative oriented outer product of $w$ and $P(h-h^-)$ scaled to norm $b$, or any admissible matrix if this product vanishes. The separate control replaces the projected difference norm with $\|Ph\|+\|Ph^-\|$. The two tests use identical inputs and update sets.

## Correcting for different RMS denominators

The sign of $N-N^-$ alone need not agree with that of $E$. With width $n=1024$, let $R(x)=\sqrt{\|x\|^2+n\epsilon}$, $R_f=R(y+Mh)$ and $R_a=R(y^-+Mh^-)$. The actual effect in real arithmetic is

$$
E=\frac{\sqrt n}{R_f}\left(N-N^- - N^-\frac{R_f-R_a}{R_a}\right).
$$

Write $\rho(x)=b\|Px\|$. If $d$ bounds $|D_0|$ below, $u$ bounds $\|w\|\rho(h-h^-)$ above, $C$ bounds $|N^-|$ above, $L$ bounds $R_a$ below and $T$ bounds $|R_f-R_a|$ above, a sufficient strict test is

$$
dL>uL+CT.
$$

This implies $L>0$ and a constant sign for $E$ throughout the family, including the original model. If $U$ bounds $R_f$ above, then $640((d-u)L-CT)>UL$ also guarantees a magnitude greater than 0.05 logits. I use $C=|w^\top y^-|+\|w\|\rho(h^-)$ with outward rounding. Triangle inequalities provide the upper and lower denominators, for example $L=\max(0,R(y^-)-\rho(h^-))$.

I use the smaller of two valid bounds for $T$. The first is $\|y-y^-\|+\rho(h-h^-)$. For the other, expand the difference of the two squared denominators as the inner product of the sum and difference of the updated residuals. Writing $p=\rho(h+h^-)$ and $r=\rho(h-h^-)$ gives

$$
|R_f^2-R_a^2|\le
|\|y\|^2-\|y^-\|^2|+\|y+y^-\|r+\|y-y^-\|p+pr.
$$

I divide by a positive lower bound on $R_f+R_a$ when available.

## Verification scope

The producer lifts every binary32 input to the $2^{-80}$ grid, failing on any inexact conversion. For a full-row-rank input factor the identity $\|Px\|^2=(Ax)^\top(AA^\top)^{-1}(Ax)$ reduces the projection to a four-dimensional Gram calculation. The code uses integer determinants, checks the adjugate identity and verifies the norm of each fitted matrix against its budget. It rounds square roots and quotients outward on a $2^{-30}$ grid. The two traces and factors are regenerated in a separate job and checked against SHA-256 digests.

The Lean proof checks how strict separation transfers under the supplied integer inequalities. The checker counts positive comparisons, rejects duplicate IDs and treats ties as inconclusive. The tensor capture, exact integer producer, checkpoint correspondence and connection of the algebra to model semantics are trusted. A certificate concerns a real-valued suffix on the fixed inputs. Floating-point replays test consistency independently.

A change in the final projection cannot modify the upstream query. I therefore also test updates to the query projection itself. These change the normalized query and potentially other channels. I recompute both executions empirically for those updates. The fixed-trace certificate makes no claim about the query edits.

## A targeted counterexample with the same winner throughout the edit

I use all 256 intact final projection inputs as rows of a matrix $H$. For a candidate intervention I project $h^-$ onto the null space of $H$ and normalize the result to obtain $a$. I choose a correct case with a nontrivial effect and a runner-up gap over 0.1, maximizing the predicted gain per unit of edit relative to $|E|+0.1$. The output direction $b$ is parallel to the target minus rival readout vector, oriented to move the ablated gap past the intact one. I cap the norm below the median of the five training budgets. This construction uses the test inputs. Its rank-one update $ba^\top$ generally falls outside the learned row spaces.

In exact arithmetic the null space construction annihilates every intact input. I verify the rounded factors separately because they may leave a small residual. Let $x=g\odot y$, with final gain $g$, and let $W$ contain the unscaled vocabulary rows. The final RMS denominator is positive and common to all candidates for each execution. I can therefore check the winning token using scores $Wx$.

I round the coordinates of $x$ and $W$ to the nearest multiple of $1/D$, with $D=2^{30}$. The product forming $x$ is exact in binary64 for these binary32 inputs. With $X,H_w$ upper bounds on the maximum absolute coordinates of $x,W$, the per-score error from rounding is at most

$$
\eta=1024\left(\frac{X+H_w}{2D}+\frac{1}{4D^2}\right).
$$

I split each scaled integer into a high part and a remainder in base $T=2^{19}$. All parts have magnitude at most $2^{21}$. Each of the four 1,024-term dot products is exact in binary64 under ordinary matrix multiplication because the sum of absolute products is bounded by $2^{52}$. To express the score on the grid $G=D^2/T^2$, I keep the high product and round the other three terms down after division by $T,T,T^2$. Their combined loss is less than three grid units. I take the largest competitor among every other row.

For a grid gap $J$, a positive value of

$$
(J-3)/G-2\left(\eta+H_w|a^\top h|\|g\odot b\|_1\right)
$$

certifies the same winner for every scale from zero to one. This follows by bounding the movement of each of the two scores separately. For the effects at the two endpoints I evaluate the target and rival differences directly on dyadic inputs. Integer square roots give enclosing intervals of width at most $2\times 10^{-12}$ logits for each difference between intact and ablated gaps. The saved summaries contain both intervals and lower bounds on all winner gaps before RMS division.

The stress check uses Python integer arithmetic and the saved statistics, independently of the Lean comparison for the adapter families. It trusts the regenerated input tensors and the exhaustive reduction over vocabulary rows. It does not give a rounding guarantee for every floating-point operation of the transformer.

## Checking the four trained reversals

After identifying the four correct answers on the additional panel, I repeat the relevant fit, fold the adapter into the weights and evaluate those same prompts. For each prefix the memory matrix $S$ is identical in both models because the edit affects only query rows. Write $c_0$ and $c_1$ for the selected terms of the original and updated raw reads and $o_i$ for the corresponding full read. In recipient model $i$ I replace only the term at the last position using

$$
o_{i\gets j}=o_i-c_i+c_j .
$$

I compare the resulting logit gap to that recipient's gap with the term removed. As a check on the implementation, substituting zero should recover the ordinary ablation. I compute both cross substitutions. If the sign follows the recipient, swapping this one term is insufficient to explain the reversal. Other query changes in that layer may affect the surrounding read, its gated normalization or the representations of earlier positions seen by the final softmax block. This experiment cannot distinguish those alternatives. The four examples were selected by their observed outcomes and contribute no additional independent trials.

## Related work

[Formal Mechanistic Interpretability](https://arxiv.org/abs/2602.16823) studies circuit robustness over input and patch domains. [Certified Circuits](https://proceedings.mlr.press/v306/anani26a.html) examines stability of component selection under dataset changes. [CircuitPERTURB](https://arxiv.org/abs/2612.20402) asks how changes to the prompt mixture affect circuit claims. Here the two executions share a model update and the intervention stays fixed. I report the family over which the inequality holds, since a different family can produce a different verdict on the same read.
