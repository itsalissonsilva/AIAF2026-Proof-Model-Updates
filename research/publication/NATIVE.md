# Can a memory read reverse at the learned update size?

I found cases on Qwen3.5-0.8B and Qwen3.5-2B where a read changed from helping the correct answer to hurting it or vice versa, while the answer stayed correct and the fitted model met every measured accuracy requirement. With one read per model fixed in advance, one of sixteen new 0.8B fits reproduced the result on three lists. None of the sixteen 2B fits did. On the last 2B panel the effect of that read was already too small in the frozen model for any correct answer to meet the reversal criterion.

[Reproduction and proof boundary](NATIVE_REPRODUCE.md) · [Run records](results/native_runs.json) · [Manuscript](paper/manuscript.pdf)

## What counts as a reversal

I train an update $BA$ to the query rows of the last Gated DeltaNet layer, layer 22 counting from zero. I keep the product at the size learned by AdamW, with no multiplier during fitting or replay. Only the query changes, so the memory is the same in both executions. At the last position I subtract one term $q_j S^\top e_j$ from a head before its gated normalization and recompute the rest of the network.

I measure the effect $E$ by subtracting the ablated target-versus-rival logit margin from the intact margin. For a reversal I require $E$ to have opposite signs and magnitude at least 0.05 logits in each model, with the correct answer still first in the full vocabulary before and after training. An event refers to one fit, prompt and read. Six prompts share each list, since I exchange two assignments and use three renderings. A count of events can therefore exceed the number of distinct lists, prompts or fits.

I trained on 128 SST-2 movie reviews with the same A/B label task as in the earlier study, choosing among ten checkpoints through step 64 by accuracy on 160 separate development reviews, then by cross-entropy and earlier step. I kept all 96 fits. The comparisons below use the same training and review splits across seeds. Each retrieval panel has 96 different lists and 576 prompts. The first two panels use eight seeds with ranks four and sixteen per model. The last uses sixteen new seeds with rank four per model.

## How I chose the reads and the controls

The [first comparison](NATIVE_PLAN.md) includes the earlier head 12 coordinate 13 and 63 coordinates per model ranked on a separate discovery set with frozen weights. I repeated that search with [new seeds and lists](NATIVE_CONFIRM.md). For the [single-read comparison](NATIVE_SINGLE.md) I used only the first panel to choose the coordinate with reversals across the most sentiment-qualified seeds, breaking ties by prompt count and then index. This gave head 12 coordinate 12 on 0.8B and head 12 coordinate 8 on 2B. The same head index does not establish a shared function.

The original sentiment criterion required at least the frozen and same-seed rank-four counts separately on 192 and 320 reviews. On 0.8B I also required at least 127 correct on the first panel, enough to match the historical rate of 3,029 in 4,608. I checked retrieval accuracy against the frozen model over all 576 prompts, including those on which either model was wrong.

Rank four supplies its own reference under that rule. I therefore added a [fixed-step comparison](NATIVE_CONTROL.md) after seeing early results and repeated training for the first 64 fits. The digests of the selected factors matched in all 64. The strict rule also requires that the chosen checkpoint differ from step 32 and score at least as well as both step 32 and the frozen model on **each** of the two review panels and another 128 unused reviews. I fixed this rule and the reads before running the [last panel](NATIVE_PROSPECTIVE.md).

| Model and panel | All reversals | Two sentiment checks | Also retrieval | Strict | Fits with a strict reversal |
|---|---:|---:|---:|---:|---:|
| 0.8B first | 409 | 30 | 16 | 0 | 0/16 |
| 0.8B repeat | 677 | 31 | 31 | 0 | 0/16 |
| 2B first | 775 | 689 | 689 | 481 | 10/16 |
| 2B repeat | 713 | 405 | 20 | 20 | 1/16 |

The strict column applies the later rule retrospectively to the search over 64 coordinates. Of the 689 cases in the first 2B panel, 208 used step 32 itself. In the repeat, seed 9118 at step 64 accounted for all 20 strict events across 18 prompts and 10 lists. Its scores were 110, 188 and 74 correct compared with 103, 167 and 65 at step 32. Both the selected model and the frozen model got 388 retrieval questions right. On 0.8B the fit with 31 repeat events scored 130, 198 and 81 against 131, 184 and 77. Missing by one review on the first panel disqualified it even though its total increased.

## One read fixed per model

The primary question on the final 16 seeds per model was how many fits produced at least one qualifying reversal. Six fits met the accuracy and step requirements on 0.8B and eleven did so on 2B. The primary result was **1/16 on 0.8B and 0/16 on 2B**, counting every fit in the denominator.

| Model and coordinate in head 12 | All events | After sentiment checks | Also retrieval | Strict events | Distinct strict lists |
|---|---:|---:|---:|---:|---:|
| 0.8B, 12 | 189 | 75 | 3 | 3 | 3 |
| 2B, 8 | 0 | 0 | 0 | 0 | 0 |

On 0.8B the three events came from seed 9222 at step 12. It scored 127/192, 206/320 and 83/128 on sentiment compared with 110, 200 and 72 at step 32. The frozen model got half the labels right in each panel. On retrieval the selected fit answered 523 questions correctly compared with 522 before training. There were 507 questions both models answered correctly, so matching the count still allowed individual errors to change.

For example, in a lookup that assigned M to Laura and O to Joe, the read reduced the margin of M over O by 0.074 logits before training and increased it by 0.069 afterwards. M remained ahead of the runner-up by 4.62 and 3.62 logits respectively. Moving just the updated term into the frozen head reproduced the reversal in all three cases. Replacing the rest of the head while retaining the original term reproduced none. This differs from the earlier [rescaled experiment](VALIDATION.md), where replacing the rest of the head reproduced all 22 cases. The correct answer survived ablation in all three new examples. The effect changed sign without making the term necessary for these answers.

The original coordinate 13 gave six reversals on 0.8B before filtering, all reproduced by replacing the rest of the head. None met the retrieval requirement. The 2B model gave none at coordinate 13. Testing the other model's primary read gave zero strict events on both models.

### How often the threshold was attainable

A reversal needs a large enough effect in the frozen model. I counted correct frozen answers with an absolute effect of at least 0.05 on the selected read, using the numerical screen before any update. Counts are prompts, with independent list draws in parentheses.

| Model | First | Repeat | Final |
|---|---:|---:|---:|
| 0.8B, coordinate 12 | 29 (16) | 20 (15) | 30 (17) |
| 2B, coordinate 8 | 4 (4) | 6 (5) | 0 (0) |

The largest absolute effect among 385 correct frozen 2B answers on the last panel was 0.0441 logits, below even the 0.048 screening threshold. The observed zero leaves the conditional reversal rate unmeasured. The earlier 51 cases on this read in the first 2B panel came from only four prompts. The training seeds repeatedly encountered the same few opportunities.

## Holding coordinate 8 fixed on additional 2B lists

After the zero in the final panel I designed a [separate check](NATIVE_OPPORTUNITY.md) with the same read and the same 16 fitted updates. I kept four full sets of 96 new random lists. Of 2,304 prompts the frozen model got 1,544 right and the read had a large enough effect on 12 of those, spread across 11 lists. Eleven prompts involved letters and one involved a color. Ten used lists of eight items. I replayed all potential opportunities irrespective of the adapted answer.

| Fits considered | Fits | Fits with reversals | Reversals among frozen opportunities |
|---|---:|---:|---:|
| All final 2B fits | 16 | 15 | 180/192 |
| Passed the final panel controls | 11 | 10 | 120/132 |
| Also matched or improved retrieval over the new 2,304 prompts | 9 | 8 | 96/108 |

Eight of the nine qualifying fits reversed the effect on all 12 prompts. Seed 9221 reversed none. In each of the 96 cases the read helped the correct answer before training and hurt it afterwards, with the effect ranging from +0.051 to +0.081 logits before training and from −0.648 to −0.075 after training. Replacing the selected term alone reproduced every reversal. Replacing the rest of the head reproduced none. Both models still answered correctly when I removed the term.

For example, in a list where Joe had F and Laura had L, seed 9211 at step 64 changed the contribution to the F versus L margin from +0.081 to −0.426 logits. The lead of F over its closest competitor increased from 2.73 to 3.88. The checkpoint scored 108, 190 and 82 on sentiment compared with 105, 174 and 66 at step 32. Its retrieval scores were 389/576 and 1,561/2,304 against 385 and 1,544 before training.

Over all 16 fits the mean retrieval change on the new lists was +0.38 percentage points, with a paired 95% interval of approximately 0.00 to +0.79. The [full results](results/native_opportunity_large_summary.json) distinguish the 12 distinct prompts from the 96 repeated observations. The effect was frequent conditional on a sizeable frozen contribution, but that condition held on only 12 of 2,304 prompts. This follow-up uses new lists and reuses the final training seeds and sentiment panels.

All 96 cases passed the [independent endpoint checks](results/native_extra_large_summary.json). Together with the 1,179 cases over the original three panels, this gives 1,275 verified reversals at the learned update size. Each count refers to a fit, prompt and read. The results do not represent 1,275 independent trials.

## Two examples at the learned update size

![Ablation effects on correct answers before and after fitting, with three reversals on 0.8B and five on 2B](paper/native.png)

Each point represents a prompt answered correctly by both models. Shading marks the two reversal regions and the orange points passed both full replays. The axes have different ranges. I chose these examples to show the effects for seed 9222 in the last 0.8B panel and seed 9118 in the second 2B panel. Their rates are conditional on both the chosen fit and correct answers.

## The same weights with the original 64 reads

After seeing the zero on 2B I went back to the [original set of reads](NATIVE_WIDE.md). I kept the final lists and the 16 fitted updates on each model. Every fit reproduced its exact weight digest and task scores. All shared coordinates gave the same events in both evaluations.

| Model | Fits meeting the controls | Fits with events | Events | Fit and prompt pairs | Distinct prompts | Lists |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B | 6/16 | 2 | 10 | 10 | 7 | 6 |
| 2B | 11/16 | 11 | 668 | 556 | 122 | 55 |

This wider search includes the three fixed-read cases on 0.8B. Of 3,116 answers correct in both models in the six qualifying fits, 10 showed a reversal at one or more reads. On 2B the corresponding count was 556 out of 4,226. Replacing the selected term alone reproduced 10/10 and 658/668 events respectively, and replacing the remaining head output reproduced none. Across these 678 events the winner under ablation never changed between the two models.

On 2B, coordinates 0 and 80 of head 12 had strict reversals on all three panels. Coordinate 80 accounted for 123, 13 and 253 events. I identified these coordinates after inspecting the results, so the comparison is exploratory. The [intervention counts](results/native_effects.json) give the direction of the effect, the number of distinct seeds and the overlap between panels. The [0.8B](results/native_wide_small_evaluation.json) and [2B](results/native_wide_large_evaluation.json) records also give the opportunities for each read.

### What the integer checks establish

I repeated the endpoint calculations on all 1,179 strict events over the three 64-read panels. On [0.8B](results/native_strict_small_summary.json) all 10 passed, and on [2B](results/native_strict_large_summary.json) all 1,169 passed. In every case the query component changed sign, the two ablation effects lay beyond 0.05 logits on opposite sides of zero, and the same correct token beat every other vocabulary token. The smallest certified gaps to a competitor exceeded 0.662 logits on 0.8B and 0.029 on 2B.

The query sign tells me which way the term points because the memory row stays fixed. I still have to measure what removing it does after the nonlinear layers. Substituting just the term changed the sign of the measured effect in all 1,179 cases. In 1,164 the effect also cleared 0.05 logits. In the other 15, all on 2B, the magnitude ranged from 0.0351 to 0.0499. Replacing the remaining head output alone never met the reversal criterion.

The [arithmetic checks](NATIVE_REPRODUCE.md) start from recorded query products, residual statistics and vocabulary maxima. They trust the capture and apply to the two specific endpoints. They leave open what happens along the segment between them or on a new prompt. The earlier sample of 66 endpoint checks and the three primary checks overlap these records and are excluded from the total as separate trials.

## Accuracy over all final fits

I compared the selected step with step 32 on sentiment and the selected model with the frozen model on retrieval. The entries are percentage point differences with 95% bootstrap intervals from 10,000 paired draws resampling training seeds and reviews or whole lists independently.

| Model | 192 reviews | 320 reviews | 128 reviews | 576 retrieval prompts |
|---|---:|---:|---:|---:|
| 0.8B | +4.39 [0.72, 8.82] | +2.60 [−0.62, 6.11] | +2.00 [−2.78, 7.28] | +0.22 [−1.33, 1.77] |
| 2B | +2.83 [−1.95, 7.91] | +5.25 [1.64, 9.53] | +6.59 [1.12, 12.74] | +0.49 [−0.10, 1.13] |

The per-fit rule describes scores on these examples. Several intervals include losses, the reviews were reused, and the experiments cover one label task and one family of lists. The scores do not establish general noninferiority or a model-size advantage. The [0.8B](results/native_final_small_evaluation.json) and [2B](results/native_final_large_evaluation.json) records include all 32 final fits. The [two-rank summaries](results/native_pooled.json) and the [0.8B](results/native_control_small_summary.json) and [2B](results/native_control_large_summary.json) controls cover all 64 earlier fits.
