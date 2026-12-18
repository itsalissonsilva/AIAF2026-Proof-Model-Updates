# When a Qwen3.5 update preserves the answer but changes a memory read

17 December 2026 · [Method and derivation](MECHANISM_METHOD.md) · [Original protocol](MECHANISM_PROTOCOL.md) · [Query experiment](QUERY_PROTOCOL.md) · [Query certificate](QUERY_CERTIFICATE.md) · [Additional panel](MECH_EXTENSION.md)

**I found a rank-one edit that preserves the next token on all 256 retrieval prompts and reverses the effect of one memory read on two correct answers.** The construction uses the panel itself. I checked every vocabulary row for the entire line segment from the base model to the edit, starting from the captured final-layer inputs. The two reversals are certified at the endpoints.

I also trained adapters on a separate sentiment task. On the original panel none met the reversal criterion, although in 73 cases a trained query update kept the correct answer and changed the effect by at least 0.1 logits even with a certificate for the read's orientation. On a separate exploratory panel, I found **four reversals with the correct answer preserved**, all from one of the five query fits. A local guarantee on the read leaves room for a change in how much the final answer depends on it.

## What changes while the answer stays the same

I ask [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) to retrieve an assignment from a list. For each prompt I record the highest scoring next token among all 248,320 rows. I also compare the requested answer with a specified rival in the same list. I remove one term of the memory read at the last position in layer 22 and run the rest of the network again.

The effect $E$ is the target minus rival logit gap in the intact model minus that gap with the read removed. A negative effect means the read reduces the target's advantage over the rival. For a reversal I require opposite signs with magnitude at least 0.05 logits on both sides. For a large shift I require $|\Delta E|\ge 0.1$. A winner can stay fixed even if the gap changes.

| Prompt and update | Correct winner | Effect before | Effect after | Evidence |
| --- | --- | ---: | ---: | --- |
| Jim, targeted final projection | Q | −0.05135 | +0.25068 | Certified reversal against P |
| Arthur, same edit | Q | −0.08599 | +0.06360 | Certified reversal against N |
| Leo, trained query adapter, seed 4001 | B | −0.36160 | −0.16712 | Certified query sign and measured shift against M |
| Susan, zero the query row | D | −0.41052 | 0 | Read removed, measured against Y |
| Susan, negate the query row | D | −0.41052 | +1.01781 | Measured reversal against Y |
| Susan, final projection with random constraint, seed 4099 | D | −0.41052 | −0.41269 | Effect stays below −0.34065 throughout the family |

For Jim the intact Q versus P gap was 4.74349 logits both before and after the edit to the precision shown. Removing the read raised this gap to 4.79484 before the edit and lowered it to 4.49281 afterward. The same intervention therefore changed from helping Q to hurting Q. The scores still favored Q in all four executions. For Leo I folded the trained factors into the query weights and repeated the forward pass. The winner's lead over the runner-up fell from 1.253 to 0.315 logits. The answer stayed correct, even though its margin and the effect changed.

[Prompts and full forward passes](results/mech_cases.json) · [All targeted edit intervals](results/mech_stress_summary.json) · [Targeted edit statistics](results/mech_stress.json)

## How I selected the read

A 96-prompt pilot used a separate name pool. On 64 discovery prompts I screened all 2,048 channels by a gradient estimate and reranked the top six by actual ablation. The selected channel was head 12, coordinate 13, counting from zero. I repeated selection in three random orthonormal bases. The test has 128 pairs of prompts with the requested and rival values exchanged, an equal split of colors and letters, two question formats and lists of four or eight entries. The base model returned the correct token on 235/256 prompts with 47 distinct winners.

| Direction selected on discovery | Mean absolute effect on test | Mean read norm |
| --- | ---: | ---: |
| Native coordinate 13 | 0.116 | 0.00223 |
| Nearest same-head control, coordinate 10 | 0.083 | 0.00137 |
| Rotation 1 | 0.156 | 0.00217 |
| Rotation 2 | 0.199 | 0.00298 |
| Rotation 3 | 0.136 | 0.00212 |

All three rotated directions had larger mean absolute effects. The nearest native control was smaller in norm, so that comparison does not isolate the choice of basis. Of the 199 effects reaching 0.05 logits, all were negative. Removing the read changed zero winners and produced no positive-to-negative target margin flips. There were therefore no initially decisive cases to test for retention. These observations support a claim about a particular intervention on an answer margin. They give no evidence that this channel is necessary for retrieval or uniquely represents the answer.

## Certificates for the final projection

I fit rank-four adapters to the final MLP down projection, with five paired seeds. The plain fit is unconstrained during training. The paired fit projects the input factor away from 16 directions estimated from differences between intact and ablated discovery inputs. The random control removes 16 random directions. For verification each fit defines a family of updates in its learned input row space, with the same Frobenius budget for all three arms within a seed. The budgets were 3.034113, 0.932952, 0.785211, 0.548377 and 0.435713.

Each row below has 1,280 seed and prompt combinations. The numerator test uses the difference of the two traces. The corrected test also accounts for the different final RMS denominators, which is necessary to infer the sign of the actual logit effect. Bounding the two executions separately certified zero numerator signs in every arm.

| Training | Winner unchanged | Numerator sign | Effect sign | Effect sign and magnitude above 0.05 |
| --- | ---: | ---: | ---: | ---: |
| Plain | 1,171 | 637 | 326 | 176 |
| Paired constraint | 1,158 | 833 | 429 | 221 |
| Random constraint | 1,137 | 644 | 307 | 158 |
| Total | 3,466 | 2,114 | 1,062 | 555 |

The winner counts are measured at the fitted endpoints. The last three columns are guarantees for every member of the respective family. Of the 1,062 effect sign certificates, 1,004 coincide with a correct winner retained at the fitted endpoint. The remaining 2,778 comparisons without an effect sign certificate are inconclusive. No fitted final projection produced a threshold reversal or a shift of 0.1 on the original panel.

Against plain training, the paired constraint gained 15.31 percentage points on the numerator test, with a 95% paired bootstrap interval from 7.27 to 23.91. After the RMS correction the difference was 8.05 points, with an interval from −1.02 to 19.61. I cannot establish that the training constraint improves coverage for the actual effect. The widest budget gave zero corrected certificates in all three arms.

[Measurements](results/mech_main_summary.json) · [Coverage and intervals](results/mech_cert_summary.json) · [Integer comparisons](results/mech_witnesses.json) · [Lean checker](../../lean/Intervention.lean)

## Changing the query itself

I next fit the same rank at the query projection of layer 22. This can change the selected read directly while leaving the keys, values and memory fixed. In the trained runs, 1,172/1,280 winners stayed fixed and 1,091 stayed correct. There were 92 large shifts among unchanged winners, including 85 correct answers. The latter counts by seed were 0, 39, 3, 0 and 43. Ten correct answers kept their winner while an effect of at least 0.05 shrank below 0.005 in magnitude. I treat this last count as exploratory.

| Query sign guarantee | Certified out of 1,280 |
| --- | ---: |
| Interpolate from zero to the fitted update | 1,280 |
| Learned input space, budget equal to the fitted row norm | 1,244 |
| All directions, same row norm budget | 1,024 |
| Learned input space, entire matrix norm available to one row | 0 |

Only one seed contributes the difference between 1,244 and 1,024. The row budget restricts the changes to this channel, so replacing it with the full matrix budget changes the claim substantially. Of the 1,244 row-space certificates, 1,065 coincided with an unchanged correct winner. The 73 large shifts reported above belong to this intersection.

Zeroing the selected query row left all 256 winners unchanged and eliminated all 186 effects of magnitude at least 0.05 on initially correct prompts. Negating that row preserved 251 winners while reversing 195 effects at the specified threshold, including 185 with the correct winner. Zeroing the control row preserved every winner and produced no large shift. The edit norms were 0.8614, 1.7228 and 0.6858 respectively. Each edit acts before query normalization and can rescale other contributions. I use these edits to test what is possible, independently of the training frequencies.

[Trained and controlled edits](results/mech_query_summary.json) · [Query sign checks](results/mech_local_summary.json) · [Exact sufficient statistics](results/mech_local.json)

## Additional panel

I evaluated the same five adapters on 768 more prompts, adding animal names and number words and varying the position of the question. This was an exploratory follow-up to the zero count on the original panel. Accuracy on the additional prompts was much lower, with 317/768 correct base answers and 95 distinct winners. I kept every prompt in the analysis.

| Domain | Unchanged correct answers | Large shifts among these | Reversals among these |
| --- | ---: | ---: | ---: |
| Letters | 420 | 77 | 3 |
| Colors | 592 | 60 | 1 |
| Animals | 153 | 10 | 0 |
| Number words | 206 | 1 | 0 |
| Total | 1,371 | 148 | 4 |

Of 3,840 seed and prompt combinations, 3,216 kept the original winner. There were five reversals overall. Four preserved a correct answer, all for seed 3881, which had the largest query update norm at 8.85. No other seed produced a qualifying reversal. These observations establish that ordinary training can produce the discrepancy in this setup, while leaving its frequency on other training runs uncertain.

For example, Chris picked E, Laura picked J, Tony picked Z and Diana picked Q. When asked what Diana picked, both models predicted Q. The read's effect on Q versus E changed from −0.07595 to +0.09630 logits. The original winner led the runner-up by only 0.01503 logits, and the updated winner by 0.14058. The selected query coefficient was negative in both runs.

### Does the reversal follow the read or the rest of the model?

All four cases used the same prose list format. I reproduced each one with the trained factors folded into the query projection. The largest discrepancy with the original measurements and the zero substitution checks was 0.000021. In each case the exact row-space test certified the sign of the selected query coordinate. I then swapped just its contribution between the two models, leaving the rest of each computation in place. The table gives the effects in logits, relative to removing the read in the recipient model.

| Target versus rival | Base | Updated | Base with updated term | Updated with base term |
| --- | ---: | ---: | ---: | ---: |
| Patrick, U versus E | −0.05306 | +0.09841 | −0.04978 | +0.10521 |
| Jordan, B versus T | −0.10798 | +0.05268 | −0.10036 | +0.05693 |
| Diana, Q versus E | −0.07595 | +0.09630 | −0.07534 | +0.09713 |
| Ben, yellow versus silver | −0.11018 | +0.05169 | −0.11014 | +0.05172 |

**The sign followed the recipient model in all eight substitutions.** Patrick's base effect fell just below the magnitude threshold after substitution. Ben's next-token lead over the runner-up was 0.996 before the update and 1.508 afterward, so the discrepancy can occur with a comfortable winning margin. The query coefficient for this example changed from −0.010627 to −0.010623. The same raw contribution can therefore favor opposite answers relative to the rival depending on what the rest of the computation does with it. Identifying which other channels or positions account for the difference requires further interventions.

[Additional measurements](results/mech_extension_summary.json) · [All four replays](results/mech_replay_summary.json) · [Raw substitution results](results/mech_replay.json)

## Adaptation quality and uncertainty

I trained on 128 balanced SST-2 examples and chose a step and scale on 160 disjoint examples by proximity to 80% accuracy, breaking ties by cross entropy. The checkpoint selection never reached the target. Selected development scores ranged from 91 to 99 out of 160. On the 192 held-out reviews I scored the positive and negative codes A and B against each other. The base scored 50%.

| Update | Selected test accuracy | Step 32 at full scale | Fitted Frobenius norm range |
| --- | ---: | ---: | ---: |
| Plain final projection | 64.8% | 50.9% | 0.306 to 1.727 |
| Paired constraint | 66.0% | 57.1% | 0.208 to 3.034 |
| Random constraint | 66.7% | 54.1% | 0.237 to 2.844 |
| Query | 64.9% | 60.1% | 1.151 to 8.850 |

The paired minus plain test difference was 1.25 points with a 95% interval from −2.71 to 5.21. The same reviews and retrieval prompts recur across seeds. I resampled seeds and swap pairs independently for 10,000 bootstrap draws, using individual reviews in place of pairs for sentiment. With five seeds these intervals describe uncertainty on this panel. The observed shifts concentrate in a few seeds, and the query and final projection fits have different norms. I would test transfer to an independent task and a second layer before attributing those differences to the update site.

## Scope and reproduction

The guarantees start at the captured binary32 inputs and evaluate the stated suffix in real arithmetic. The stress edit had norm 0.195424 and used the median training budget of 0.785211. The smallest certified intact winner gap along that segment exceeded 0.01158 before final RMS division. It was designed after observing the panel, so the two reversals establish existence. They are unsuitable for estimating the prevalence of spontaneous reversals.

The independent jobs matched the four trace digests, 15 final adapter digests and five query update digests. On the original panel the largest absolute read reconstruction error was below $3.0\times 10^{-8}$ and the discrepancy with the sequential recurrence was below $5.3\times 10^{-8}$. Replaying selected examples through the full model changed the final projection gaps by at most 0.000041 logits. Folding the query updates into the weights changed checked gaps and query coefficients by less than 0.000018. The Lean program verifies integer comparisons and the conditional separation lemma. Tensor extraction, model semantics and construction of the bounds remain trusted. No claim extends to a whole generated sequence, another prompt distribution or a complete retrieval circuit.

[Reproduction commands and run costs](REPRODUCE_MECHANISM.md) · [Run records](results/mech_runs.json) · [Original traces and predictions](results/mech_main.json) · [Family bounds](results/mech_cert.json) · [Query measurements](results/mech_query.json)
