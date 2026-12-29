# Collaborator brief · 29 December 2026

## Replicating a read effect at the learned size

I would start with seed 9222 on Qwen3.5-0.8B. The selected rank-four fit at step 12 reversed the effect of head 12 coordinate 12 on three lists while matching or improving every measured score. Substituting that term alone reproduced all three reversals. Substituting the remaining terms of the same head reproduced none. The vocabulary winner survived ablation, so these cases establish a change in contribution.

On Qwen3.5-2B, seed 9118 at step 64 gave five qualifying cases on coordinate 8 in the second panel. On the final panel no correct frozen answer reached the required initial magnitude for that read. In a separate check on 384 new lists with the same 16 fits I found 12 qualifying frozen prompts on 11 lists. Nine fits met all accuracy controls including retrieval on the new lists. Eight reversed the contribution on all 12 prompts, while the remaining fit reversed none. The correct answer survived ablation throughout.

An independent replication could draw new training reviews and seeds while retaining the coordinate and the sampling rule. I would report how often the frozen contribution is large enough separately from how often it reverses, since 11 lists account for the entire additional result.

[Unscaled results](NATIVE.md) · [Reproduction](NATIVE_REPRODUCE.md) · [Runs](results/native_runs.json) · [Paper](paper/manuscript.pdf)

## Earlier results from 26 December 2026

## What I would like to check independently

I obtained a proof or a reversing matrix for every one of 8,448 comparisons on the final projection of Qwen3.5-0.8B. The reduction uses the two inputs to the same edited matrix and an interval for the ratio of the two RMS denominators. An independent review of the reduction from the captured tensors to the Gram matrices would help, since both rational checks start from the same capture. The small Lean proof assumes those bounds.

I would also like to check the upstream intervention on another architecture. In 22 cases at a common rescaled norm the same read had opposite effects after I replaced the other contributions of its head. These observations came from six prompts. No event passed the threshold in the 24 fits at their selected sizes. The rescaling reduced sentiment accuracy by 6.90 percentage points.

For two edited Qwen3-1.7B layers I matched both matrix norms and obtained similar average task accuracy after changing checkpoint selection. Numerical coverage remained high. The estimated template advantage and the replicated advantage of paired protection both have intervals crossing zero. The evidence supports the decision procedure more strongly than either training prescription.

[Validation results](VALIDATION.md) · [Proof](PAIR_PROOF.md) · [Reproduction](REPRODUCE_VALIDATION.md) · [Paper](paper/manuscript.pdf)

## Qwen3.5 memory reads · 17 December 2026

I found four prompts where a trained query adapter kept the correct next token and reversed the effect of one memory read. All four came from one seed on the additional panel. I also constructed a rank-one edit that keeps every winner on the original 256 prompts while reversing the effect on two correct answers. That guarantee begins at the captured final-layer inputs.

[Results and examples](MECHANISM.md) · [Bound derivation](MECHANISM_METHOD.md) · [Query certificate](QUERY_CERTIFICATE.md) · [Reproduction](REPRODUCE_MECHANISM.md)

## Two-site Qwen study · 15 December 2026

Two independently scaled updates now span Qwen's final attention block. The primary study covers 4,962/5,120 cases numerically across 512 unformatted prefixes with 289 different winners. A separate refinement raises the square count to 5,050/5,120. The earlier large template effect on binary prompts remains uncertain on natural continuations at comparable sentiment accuracy.

[Results and remaining gaps](MULTILAYER.md) · [Protocols](MULTILAYER_PROTOCOL.md) · [Reproduction](REPRODUCE_JOINT.md) · [Manuscript](paper/manuscript.pdf)

The six-point probes and an independent rank-one search distinguish failures of the bounds from actual decision changes. All 12,800 endpoint winners in the three main panels agreed with full-model replay. The Lean checker verifies positive interval covers under supplied numerical bounds. The priorities for collaboration are a verified producer and an independent replication with first-site magnitudes and adaptation matched. The binary news experiment gave a much larger coverage difference, with important differences in task performance and update size. The four-way experiment failed to learn.

## Earlier single-site and behavior evidence

On Qwen3-1.7B, we trained two adapters per seed with or without projection away from dominant chat-template activations. We then allowed any matrix in each adapter's input row space up to a common Frobenius budget. An integer check established preservation of the original winner over 151,936 vocabulary rows at 385/400 standard and 384/400 longer prompt–seed cases under template protection. Plain LoRA covered 72/400 and 3/400. The 80 requests recur across five paired seeds. Held-out label-code accuracy was 75.4% and 75.3%, respectively. Both fitted adapters preserved every anchor winner. The contrast concerns families of updates.

A separate Gemma study followed a continuous update through the final attention block. At the penultimate projection, three freshly trained adapters preserved 133 of 138 originally positive pairs at full scale. Adaptive cubic enclosures covered 120 over the scaling segment. These deeper bounds use floating-point estimates. The Qwen Lean checker verifies the radius comparison assuming the numerical producer supplied the correct rival inequalities.

The original next-token benchmark elicited only two distinct winners. The longer response study found no persuasive difference in behavior, with 56/264 harmful-request responses truncated. The new continuation panels address decision diversity. Independent interval verification and blinded grading of complete responses remain open.

[Findings and evidence](FINDINGS.md) · [Manuscript](paper/manuscript.pdf) · [Study design](FOLLOWUP.md) · [Reproduction](REPRODUCE_FOLLOWUP.md)

## Earlier suffix study

**Result.** On trained Gemma-3-270M-IT adapters, the exact suffix checker certified 964 of 966 originally positive next-token pairs. At the fitted output-factor radius it certified 361 cases for entire update families with the input factor fixed. The factor-action bound alone covered 360. A global family bound covered zero. The fixed case is an exact direct reference calculation. The main empirical improvement is coverage of update families through the low-rank factor action.

**What carried across models.** Qwen3-1.7B achieved 81.8% held-out label-code sentiment accuracy with template protection versus 74.0% for plain LoRA at equal steps across three seeds. On its four-prompt exact subset per fitted adapter, 24/24 fixed cases and 23/24 update-family cases certified. The work establishes a fixed encoded-trace property. The Lean checker discharges the signed arithmetic obligations, and full floating-point prefix semantics remain outside the proof.

**What failed.** The scalar propagation estimates certified none of the Gemma relocation cases despite observed preservation throughout. Gemma's binary refusal proxy also failed to separate harmful and harmless requests. In a separate one-seed Qwen response probe, the guard's unsafe count changed by one in one context and there was no persuasive improvement. Seventy-six of 144 responses reached the token cap. This evidence motivates a relational bound across attention, calibrated generation evaluation with longer stop-aware budgets, and capacity-matched replication.

Potential collaboration is most valuable on a verified prefix trace or relational attention bound, a task suite where protection methods can reach a shared downstream score, and a preregistered generated-response evaluation with independent human adjudication.

[Manuscript](paper/main.tex) · [Research log](NOTES.md) · [Results](results/publication_summary.json)
