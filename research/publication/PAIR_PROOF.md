# Deciding whether a memory read keeps its sign

In Qwen3.5-0.8B I measure how much a particular memory read changes the margin between an answer and a rival, so I need to compare the intact model with the same model after I subtract the read. The fitted update acts on both computations. Treating the two changes independently loses the cancellation between them, and the last RMS normalization can affect the sign even when most of the change cancels.

I kept the 15 fitted row spaces, the 256 prompts and the common budgets of the [original comparison](MECHANISM.md). I checked both signs, including effects smaller than 0.05 logits. For **2,018 of the 3,840 pairs** every allowed update preserves the strict sign. For **1,822** I give a matrix that reverses it. An individual counterexample can depend on the prompt. The division is complete for this finite panel and these budgets. The method may abstain on other data.

| Fitted row space | Earlier bound | Centered bound | Additional quadratic proofs | Total preserved for the whole family | Reversing matrix |
|:---|---:|---:|---:|---:|---:|
| Ordinary | 326 | 524 | 96 | 620 | 660 |
| Paired | 429 | 692 | 103 | 795 | 485 |
| Random | 307 | 492 | 111 | 603 | 677 |
| All | 1,062 | 1,708 | 310 | 2,018 | 1,822 |

Each arm contains five fits and 1,280 comparisons. The centered test includes all earlier successes and proves that the absolute effect stays strictly above 0.05 logits in 986 cases. I did not optimize the threshold test for the remaining cases. The quadratic search is an exploratory extension following the centered comparison. It uses the same traces throughout.

The paired method removes 16 directions estimated from intact and ablated inputs on a separate discovery set. Against ordinary training I obtain a gain of 13.67 percentage points in whole-family sign preservation, with a paired bootstrap interval from 3.67 to 26.48. Against the random constraint the gain is 15.00 points, with an interval from 3.98 to 29.22. I resample the five seeds and 128 assignment pairs independently for 10,000 draws. The paired method gained 1.25 points of sentiment accuracy over ordinary training, with an interval from −2.71 to 5.21. The direction of that accuracy difference remains uncertain. This is a reanalysis of the original panel. [Paired estimates](results/pair_inference.json)

## Reduction to the two projected inputs

Let $P$ be the orthogonal projector onto the rows of the fitted input factor. The family contains every final down-projection update $M=MP$ with $\|M\|_F\le b$. The projections of the two inputs are $h$ and $k$, the reference residuals are $y$ and $t$, and $w$ is the target-minus-rival readout including the effective RMS gain. Put $e=1024\epsilon$, $a=w^\top y$, $c=w^\top t$ and

$$
R^2=\|y+Mh\|^2+e,\quad S^2=\|t+Mk\|^2+e,\quad
E(M)=32\left(\frac{a+w^\top Mh}{R}-\frac{c+w^\top Mk}{S}\right).
$$

I compute $o=\operatorname{sign} E(0)$ by comparing signed numerators and then squared magnitudes if necessary. All 3,840 reference signs are nonzero. A projector need never be materialized. With input factor $A$, the projected Gram matrix is $(AX)^\top(AA^\top)^{-1}(AX)$ for the two original input columns $X$. The replay checks that the inverse exists and that the factor product fits the budget. The update may have any output direction in this family.

## Centering the normalization ratio

For a fixed positive rational $q$ close to the initial ratio $R_0/S_0$, let $d=o(a-qc)$, $u=b\|w\|\|h-qk\|$, $C=|c|+b\|w\|\|k\|$. Expanding the squares gives

$$
|R^2-q^2 S^2|\le D=
 |R_0^2-q^2S_0^2|+
 2b\|yh^\top-q^2tk^\top\|_F+
 b^2\|h-qk\|\|h+qk\|.
$$

The linear term is the support of a Frobenius ball. The quadratic difference is the inner product of $M(h-qk)$ and $M(h+qk)$. For positive lower bounds $L\le S$, $V\le R+qS$ and an upper bound $U\ge R$, the ratio error is at most $D/(LV)$. Thus $m=d-u-CD/(LV)>0$ implies $oE(M)\ge32m/U>0$. A strict test against 0.05 requires $640m>U$. I round the nonnegative bounds outward on a grid with spacing $2^{-40}$.

## Separating the remaining cases

For a possible ratio $z=R/S$, the equality $T_z=R^2-z^2S^2=0$ holds. The preceding bound gives an interval for $z$. On a subinterval I lower bound

$$
F_z=o(a-zc+w^\top M(h-zk))+\lambda T_z.
$$

The multiplier is free because the constraint is exact. With $Q=hh^\top-z^2kk^\top$, $B=ow(h-zk)^\top+2\lambda(yh^\top-z^2tk^\top)$ and $J=\mu I+\lambda Q\succ0$, completing the square after adding $\mu(\|M\|_F^2-b^2)\le0$ gives the lower bound

$$
o(a-zc)+\lambda(R_0^2-z^2 S_0^2)-\mu b^2-\tfrac14\operatorname{tr}(BJ^{-1}B^\top).
$$

I require $\mu>0$. Only the span of $h,k$ enters the inverse, and $J$ is $\mu I$ on its orthogonal complement. The verifier checks positive definiteness on that span. It uses the same $\lambda$ at both ends $l,r$ of a subinterval and permits a different $\mu$ at each end. For fixed $M$, the coefficient of $z^2$ in $F_z$ is $-\lambda S^2$. The chord may overestimate $F_z$ by at most $\max(0,-\lambda)(r-l)^2 S_{\max}^2/4$. Both lower bounds must exceed this quantity. Contiguous subintervals must cover the full ratio interval. At the actual ratio the resulting positive value has the sign of $o E(M)$.

For a counterexample I first try a scaled outer product of $w$ and $h-qk$. This yields 1,788 strict reversals. A further 34 use matrices $[w\ y\ t]D[h\ k]^\top$ with six rational coefficients. Projecting an arbitrary candidate on the right onto the span of $h,k$ preserves both actions and cannot increase its norm. Restricting its output on the left to three directions is only a search heuristic. Every proposed counterexample has its family membership, norm and strict opposite sign checked directly.

## What the verification covers

The source of the input statistics is a floating-point forward pass. The saved integers represent the encoded activations, gain, readout and factors used by the verifier. I matched the four trace digests and all 15 fit digests to the earlier run. Agreement of digests cannot establish correct capture. The real-arithmetic suffix starts at those values. The conclusions exclude changes upstream of the final down projection and do not bound floating-point errors during deployment.

[Lean](../../lean/Centered.lean) proves the transfer of the two integer inequalities given their input bounds. The remaining algebra is derived above. [The first replay](pair_summary.py) uses the analytic inverse on the two-dimensional span. [A second implementation](recheck_pair.py) solves the projection systems directly, checks the centered inequalities by squaring or tighter rational brackets, verifies both pivots of the restricted quadratic and recomputes each counterexample with a matrix product. Both are Python checks. The numerical optimizer only proposes evidence.

[Raw statistics](results/pair_statistics.json) · [Initial decisions](results/pair_decisions.json) · [Additional witnesses](results/pair_proofs.json) · [Complete classification](results/pair_summary.json)
