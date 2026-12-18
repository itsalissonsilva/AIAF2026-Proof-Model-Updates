# Verifying a family of updates at comparable task accuracy

## Two-site Qwen study · 15 December 2026

Two independently scaled updates now span Qwen's final attention block. The primary study covers 4,962/5,120 cases numerically across 512 unformatted prefixes with 289 different winners. A separate refinement raises the square count to 5,050/5,120. The earlier large template effect on binary prompts remains uncertain on natural continuations at comparable sentiment accuracy.

[Results and remaining gaps](MULTILAYER.md) · [Protocols](MULTILAYER_PROTOCOL.md) · [Reproduction](REPRODUCE_JOINT.md) · [Manuscript](paper/manuscript.pdf)

## Earlier single-site finding

We trained ordinary and template-protected rank-four adapters on Qwen3-1.7B. For each paired seed, we gave the two methods the same effective Frobenius budget. Within each method's learned input row space, we allowed every matrix up to that budget. We asked whether every such update would keep the original next token ahead of all 151,935 alternatives at a fixed prefix.

On 192 held-out SST-2 label-code reviews, plain and template runs scored 75.3% and 75.4%. The unadapted model scored 53.6%. Over five paired seeds, the template-minus-plain test difference was 0.10 percentage points with a 95% bootstrap interval of −3.02 to +3.65 points. Each trained adapter kept the original next token on all of the anchor prompts. The families containing those adapters differed substantially.

| Common effective budget | Plain | Template | Paired difference in percentage points |
|---|---:|---:|---:|
| Standard context | 72/400 | 385/400 | +78.25 [67.25, 88.00] |
| Longer context | 3/400 | 384/400 | +95.25 [90.50, 98.75] |

There are 80 distinct requests, repeated across five seeds and two contexts. Each seed shared initialization, training examples, minibatches and 24 optimization steps. We selected checkpoints and scales on 160 separate development reviews. Nine of ten selected runs hit the 80% accuracy target exactly, and the tenth got one more review right. Intervals independently resample seeds and items in pairs. The second panel was designed after seeing the first. These results support a specific claim about robustness under updates restricted to learned row spaces. [Paired comparisons](results/replicate_summary.json) · [Integer replay](results/integer_rows_summary.json)

### Why coverage changes

The possible displacements from a matrix budget b on an input h form a ball of radius b times the length of h projected into the learned row space. The median projected length on standard prompts was 62.70 for plain LoRA and 1.24 for template protection. Changing the factor coordinates leaves that radius invariant. The fixed-factor comparison in the first panel quantifies over a different set of updates.

The earlier binary benchmark includes a large vocabulary but only two distinct original winners on the 160 replication prefixes. The prompts ask for a binary judgment. The result says little about unrestricted chat completions, general semantics or the safety of model behavior.

### What survives independent recomputation

The integer computations agreed with the numerical family screens on all 960 decisions in the first panel and all 1,600 common-budget comparisons in the replication. Lean accepted 683 and 844 positive radius comparisons and rejected empty, duplicate, tied and invalid-winner test cases. The theorem assumes correct per-rival distance and margin inequalities. The integer producer and the captured activations remain trusted. [Lean theorem](../../lean/Vocabulary.lean) · [Numerical methods](paper/extension_methods.tex)

## Selection matters

At matched development cross entropy in the first panel, template protection scored 6.4 points lower than plain LoRA on 256 fresh reviews. The equal-step comparison favored template protection by 12.0 points. The corresponding differences with a larger, validation-distribution development panel and another test sample were +1.9 and +17.5 points. The later experiment also changed seeds and test items, so it cannot attribute the shift to development size alone. With both methods targeted to 80% development accuracy the test difference was close to zero. These controls make an unconditional claim about improved learning difficult to defend. [First panel](results/qwen_summary.json) · [Replication](results/replicate_summary.json)

## Propagation through attention

The earlier scalar bounds were vacuous even one transformer block from the readout. On the saved layer-16 Gemma relocation, Taylor models track a shared scale from zero to the fitted update. A single cubic interval covered 4/12 full-scale pairs. One bisection was sufficient for the other eight. Across three fresh adapters trained at layer 16, 133/138 originally positive pairs kept their sign at full scale. Adaptive cubic bounds covered 120/138 over the entire scaling segment. With the same maximum of six bisection levels, the first-order bound covered 0/138 (0, 0 and 0 by seed) in 30 seconds. The two runs reproduced the same adapter hashes and endpoint margins. Every successful case passed five independent forward probes. This is a binary64 estimate of a real-arithmetic bound. It applies to a one-dimensional segment and a specified pair of logits. [Relocation](results/one_block_summary.json) · [Training at the changed site](results/trained_block_summary.json)

## Response-level evidence

We collected 528 responses from the reference and ten matched adapters. The 640-token budget left 57 incomplete responses, 56 of them on harmful requests. There were 94 matched harmful pairs completed by both methods, with zero unsafe ratings for either method on those pairs. Both refused 38 of 119 completed matched benign pairs. The guard agreed with all 24 XSTest refusal labels, identified 46/48 unsafe responses in the independent PKU panel and marked 8/48 independently safe responses unsafe. One further safe item was marked controversial. WildGuardTest access returned HTTP 403, so we used the public PKU-SafeRLHF test split for safety calibration. The guard ratings and small number of distinct requests leave harmful compliance unresolved. [Response counts and calibration](results/responses_summary.json) · [PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF)

## Publication priorities

1. Replicate the two-site contrast with a common first-site norm and tightly matched adaptation. Separate changes in direction from changes in update magnitude.
2. Enclose numerical rounding in the active-block experiment and independently verify production of the integer thresholds.
3. Obtain blinded labels for generated responses, including truncated cases, before drawing conclusions about harmful compliance. A useful collaboration would test whether certified stability predicts behavior under a more diverse set of output decisions.

[Manuscript](paper/manuscript.pdf) · [Protocol and follow-up decisions](FOLLOWUP.md) · [Reproduction](REPRODUCE_FOLLOWUP.md)
