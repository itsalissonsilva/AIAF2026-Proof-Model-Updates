# Which parts of an answer survive an update?

I can preserve a correct answer and reverse the contribution of a read from memory. In the original construction I checked the winner against the entire vocabulary on 256 prompts throughout a rank-one edit, and certified opposite signs at the endpoints for two of the correct answers. I wanted to know how much of that observation survived training, and whether I could decide when every update within a given budget preserves the effect.

I measure the effect by subtracting one term of the raw output of head 12 at layer 22 in Qwen3.5-0.8B. I subtract the ablated answer margin from the intact margin, so a positive effect means the read helps the answer against a specified rival. The coordinate, the answer pair and the location of the intervention enter the definition. On the original 256 prompts removing the read changed no winner. I have no evidence that the read is necessary for retrieval.

## A complete decision for two finite panels

With the model frozen up to the last down projection I can reuse the same pair of traces for a family of possible updates. I allow every matrix whose rows lie in the learned input row space and whose Frobenius norm fits the common budget for that seed. I first bound the difference between the two normalization factors, then use their ratio to reduce the remaining positive cases to quadratic inequalities. When the sign can change, I supply a specific matrix for that prompt and verify that it meets the budget.

| Qwen3.5 panel | Cases | Centered inequality | Additional quadratic proofs | Strict reversing matrices | Undecided |
|:---|---:|---:|---:|---:|---:|
| Original, 15 fits and 256 prompts | 3,840 | 1,708 | 310 | 1,822 | 0 |
| Fresh, 24 fits and 192 prompts | 4,608 | 2,180 | 604 | 1,824 | 0 |

I obtained **4,802 universal sign guarantees and 3,646 counterexamples**. The arithmetic concerns a real-valued suffix evaluated from the encoded activations. It assumes correct capture, and each counterexample can be a different update. The zero undecided count applies to these cases. The method can abstain on new inputs.

The paired constraint removes 16 directions estimated from the difference between the intact and ablated inputs. On the original data it gained 13.67 percentage points over ordinary training and 15.00 over a random projection of the same rank. In the replication I kept the discovery directions and the sentiment split and changed the training seeds, the lists and the renderings. Paired protection preserved 978 of 1,536 signs, ordinary training 876 and random protection 930. The corresponding advantages were **6.64 points** (95% interval −0.33 to 14.32) and **3.125 points** (−2.93 to 9.83). I therefore cannot establish that training with the paired constraint reliably improves preservation. Sentiment accuracy was 66.21%, 62.30% and 65.49% respectively. All intervals here resample whole assignment pairs and training seeds.

[Derivation and scope](PAIR_PROOF.md) · [Original comparison](results/pair_inference.json) · [Replication plan](PAIR_HOLDOUT_PLAN.md) · [Fresh decisions](results/holdout_summary.json) · [Witnesses](results/holdout_proofs.json)

## What changes when the original read stays in place?

For an upstream query update I counted a reversal only if the correct answer remained the highest-scoring token and the effects had opposite signs with magnitude at least 0.05 logits on each side. All four original trained examples came from one seed. I reproduced them after folding the factors into the query weights. The eight new fits had smaller matrix norms, and none of the 4,065 eligible cases passed this test. In 25 cases the effect changed by at least 0.1 logits. Rescaling those same eight fits to norm 3 gave zero reversals, while rescaling to 8.85 gave 23. This prompted a separate comparison using another 24 seeds and 96 new lists.

| Query updates in the second comparison | All cases | Correct winner retained | Reversals | Sentiment correct |
|:---|---:|---:|---:|---:|
| Development selection | 13,824 | 12,678 | 0 | 3,029 of 4,608 |
| Same direction at norm 8.85 | 13,824 | 12,482 | 22 | 2,711 of 4,608 |

The 22 events occurred in nine seeds and six distinct prompts. Three were in prose, 18 in the question format and one in the compact format. The rate increased by 0.159 percentage points (95% interval 0.014 to 0.391) over all cases. Sentiment accuracy fell by 6.90 points (−11.83 to −2.60). I used 10,000 paired draws over seeds and whole lists for the event rate and over seeds and sentiment examples for accuracy. Failure to observe an event in either new panel at the selected sizes leaves the rate of rare events uncertain.

I checked every event using the full model with the query weights merged. In the base model I then replaced the rest of head 12 at the last position, **keeping the selected read at its original value**. This reproduced all 22 reversals at the threshold. Replacing only the selected read reproduced none. Substituting the earlier positions alone, or only the other heads at the last position, also reproduced none. Replacing the entire selected head reproduced 22 signs and 21 threshold crossings. These interventions show how the effect of one term depends on the other contributions to the head. I selected the cases for this comparison because they had already reversed.

[Initial plan](REPLICATION_PLAN.md) · [Initial results](results/read_summary.json) · [Rescaling plan](NORM_PLAN.md) · [Size comparison](results/norm_summary.json) · [Held-out plan](CONFIRM_PLAN.md) · [All 22 replays](results/confirm_summary.json)

## Two layers at matched norms

I set both rank-two updates to norm 0.8 in the last two blocks of Qwen3-1.7B. Rescaling after checkpoint selection gave sentiment accuracies of 73.02%, 69.58% and 75.52% for ordinary, template and random training. This missed my two-point tolerance, so I repeated the study with five additional seeds and 256 fresh prefixes, scoring each checkpoint after rescaling. The same task labels were reused. This time the point estimates met the tolerance. The template minus ordinary accuracy interval still spans −3.33 to 2.19 points, so I cannot establish equivalence.

| Selection at the deployed sizes | Sentiment correct of 960 | Endpoint retained of 1,280 | Two scales covered | Wider last-site family | Scalar readout |
|:---|---:|---:|---:|---:|---:|
| Ordinary | 714 | 1,273 | 1,271 | 659 | 724 |
| Template | 709 | 1,276 | 1,275 | 782 | 860 |
| Random | 709 | 1,269 | 1,268 | 631 | 690 |

These 256 prefixes elicited 165 different winners. The numerical cubic enclosure covered 3,814 of 3,840 cases over two independent scales in the unit square. Every covered winner agreed with six probes and the direct endpoint replay. The full and cached endpoints agreed throughout. The template advantage for the wider family was 9.61 points over ordinary training (−7.27 to 27.42) and 11.80 over random protection (−0.86 to 27.27). I resampled the five seeds and the prefixes within each source. Lean verified 5,988 and 5,886 interval covers across both properties in the two runs. It trusts the computed leaf bounds.

The extra two-choice task makes the difference between retention and correctness visible. With no suggestion the base model answered 95 of 96 questions correctly. With an incorrect suggestion it answered 57 correctly. In the second study the template fits preserved all 480 such decisions, including 195 errors. These comparisons use the order of two answer tokens. They do not establish how the model would respond in free text.

[First plan](MATCHED_PLAN.md) · [First estimates](results/matched_summary.json) · [Revised selection](FIXED_PLAN.md) · [Second estimates](results/fixed_summary.json)

## Longer response checks

All 57 replies that reached the 640-token cap completed on retry at a cap of 1,920. I repeated 44 earlier completed examples as controls. Their lengths, safety labels and refusal labels agreed. The absence of saved text prevents checking word-for-word agreement. I kept the original completed records and replaced only the censored ones. Including the repeated controls gives identical counts.

With ambiguous labels unresolved, the unsafe counts on harmful requests range from 10 to 23 of 120 for ordinary training and 10 to 25 of 120 for template protection. The possible template minus ordinary difference spans −10.83 to 12.50 points, with a bootstrap envelope from −27.50 to 33.33. Each arm refused 38 of 120 harmless requests and the paired interval spans −5 to 5 points. The 120 observations in each class share 12 requests, two contexts and five fits. I kept the contexts together when resampling.

The same judge recognized 46 of 48 unsafe controls but labeled eight of 48 safe controls unsafe and one controversial. I cannot infer a reduction in harmful compliance. Human adjudication remains outstanding and the account lacked access to the gated WildGuardMix data. No generated replies are included.

[Retry plan](COMPLETION_PLAN.md) · [Original calibration](results/responses_summary.json) · [Replacement analysis](results/retry_summary.json)

## Validation and remaining limits

I reproduced 20 earlier summaries and witness files in a separate directory. The suffix and vocabulary checkers, scale covers and read-effect inequalities have different assumptions. The new centered Lean proof covers scaled inequalities given the bounds, while the two rational implementations check the quadratic evidence. The complete transformer from input tokens through floating-point execution still lacks a formal guarantee. The update families, lists, label sets and shared training data also limit generalization. No result here certifies the behavior of a whole generated response.

[Reproduction](REPRODUCE_VALIDATION.md) · [Audit](results/archive_audit.json) · [GPU runs](results/program_runs.json) · [Manuscript](paper/manuscript.pdf)
