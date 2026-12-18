# Memory read preservation on Qwen3.5

17 December 2026. I specified this exploratory study before the held-out runs. The separate pilot checks prompt formatting, hook placement and numerical agreement. Its names and examples are excluded from discovery and testing.

## Measurement

I remove the contribution of one query coordinate to the raw last-position read in the Gated DeltaNet at layer 22, before the gated normalization, keeping the memory and all other coordinates fixed. I recompute the remaining network. For each intact and ablated pair I record the logit gap between the requested answer and a rival. E is the intact gap minus the ablated gap. I also record D, the same difference before division by the two final RMS denominators, and the winning token among all vocabulary rows.

I use 64 discovery prompts, half assigning letters and half colors. A first-order estimate ranks the 2,048 coordinates by mean absolute contribution to the gap. I evaluate the top six by ablation and select the one with largest mean absolute E. I repeat the same procedure in three random orthonormal bases and compare a native channel from the same head matched on average read norm. I change the question wording and name pool for testing. The 256 test prompts form 128 pairs with the requested and rival assignments swapped. Four and eight entry lists alternate. I retain all cases, including initially wrong answers.

## Outcomes

Primary evidence of change is a reversal of E with magnitude at least 0.05 logits on both sides while the intact raw winner stays fixed. I report the subset where that winner is the correct answer, and the subset with a change of at least 0.1 logits in E regardless of direction. I distinguish a change in the effect of removing a read from a change in which answer wins after removal. An initially decisive read has a positive intact target margin and negative ablated margin. I check whether this reversal persists. I report eligibility and unresolved cases explicitly. I verify selected examples by full model replay, including recurrent reconstruction of the read.

## Updates

I fit rank-four LoRA at the final down projection with 128 SST-2 training reviews, 160 development and 192 test reviews. The positive and negative codes are A and B. I compare plain training, projection off the top 16 directions of normalized discovery activation differences and a random rank-16 constraint. Five paired seeds share initialization and minibatches. AdamW runs 32 steps at 0.006. I select the step and scale closest to 80% development accuracy, using cross entropy for ties. The shared final budget per seed is the largest fitted effective Frobenius norm, rounded up. I report every fit and the equal-step result.

For each learned input row space I test preservation of the sign of D over the entire family, compare the paired test against bounding each execution separately and check whether correction for RMS normalization guarantees the sign of E. These checks start at the encoded final-layer traces. A separate rank-one construction may use the intact panel to keep its outputs fixed while altering a read's effect. Such examples are deliberate stress tests. I report them separately from ordinary adaptation and do not use them to estimate prevalence.

I use 10,000 paired bootstrap replicates over training seeds and prompt pairs where comparisons involve both. I treat any follow-up that changes the update site or selects examples using observed results as exploratory.
