# Two Qwen updates across attention

**The strongest result is that the bound works on diverse decisions.** The primary comparison covers 4,962 of 5,120 cases (96.9%) across two independently variable, jointly trained updates. First-order propagation covers 2,983 (58.3%) and a cubic calculation that keeps only a radius at the readout covers 2,834 (55.4%). All three use the same fits, prefixes, vocabulary, and three allowed bisections. The test is numerical. A complete formal guarantee for the floating-point transformer remains open.

[Manuscript](paper/manuscript.pdf) · [Frozen design](MULTILAYER_PROTOCOL.md) · [Reproduction](REPRODUCE_JOINT.md) · [Primary records](results/joint_main.json) · [Estimates and intervals](results/joint_main_summary.json) · [Replay audit](results/joint_audit.json)

## What the bound says

Qwen3-1.7B has a rank-two LoRA change at each of MLP down projections 26 and 27, indexed from zero. Each first-site update changes **all 40 positions** entering the final attention block. The second update acts on a changing input. Both effective norms are nonzero for every fit.

1. **Square of scales.** Hold the two update directions fixed. Each strength varies independently from zero to its fitted value. The question is whether the original token stays strictly above every one of the 151,935 rivals throughout that square.
2. **Wider family.** Vary the first update along its segment. Replace the final update with any matrix in its learned input row space up to the largest final effective Frobenius norm among arms in the seed. This includes the learned update. The first site's direction and norm remain specific to each fit.
3. **Measured endpoint.** Switch on both fitted adapters at full strength. This is one point in the square. A separate replay checked the full model at that point.

For each interval of the first strength a Taylor polynomial shares one variable through normalization, rotary attention, the residual stream and the gated MLP. The signed readout numerator is affine in the second strength. Bounding both of its endpoints throughout the first interval suffices. We preserve signed projections for the 32 closest rivals by normalized clearance. A Cauchy bound accounts for every remaining rival. The wider test subtracts an upper bound on the action of the final matrix using the changing activation projected onto its input row space. The [derivation](paper/joint_methods.tex) and [implementation](qwen_bounds.py) specify the details.

## Primary evidence

Five pairs of adapters fit the SST-2 label-code task. Development-selected plain and template models classified 723/960 and 718/960 test cases correctly, compared with 103/192 unadapted. The template-minus-plain difference was −0.52 percentage points with a paired 95% bootstrap interval of [−3.33, 2.19]. At equal steps they scored 682/960 and 756/960. Checkpoint selection matters.

Each row below has 256 distinct unformatted prefixes times five paired seeds. The original winners comprise **289 distinct token IDs**, compared with two in the earlier binary prompts. The most frequent winner accounts for 88 of 512. Vocabulary coverage is independent of whether the winner matches the dataset.

| Source and fit | Endpoint retained | First order | Cubic radius | Cubic square | Wider family |
|---|---:|---:|---:|---:|---:|
| WikiText, plain | 1,271 | 624 | 725 | 1,238 | 519 |
| WikiText, template | 1,275 | 599 | 715 | 1,251 | 619 |
| LAMBADA, plain | 1,268 | 906 | 716 | 1,226 | 512 |
| LAMBADA, template | 1,261 | 854 | 678 | 1,247 | 561 |

The primary square bound covers at least one occurrence of 288 distinct winners. The lowest quartile of reference clearance accounts for 125 of the 158 inconclusive cases. Subdivision raises coverage from 4,924 to 4,962. Across the four rows the lower ends of the paired 95% intervals for the improvement over the radius control range from 20.1 to 34.5 percentage points. The primary job spent 185 seconds on first order and 114 on cubic, including all three tests. First order required more subdivision. These are single-job timings.

**Correctness and stability are distinct.** The reference matched 99/256 WikiText and 78/256 LAMBADA targets. The square bound covers 1,750/1,770 originally correct and 3,212/3,350 originally incorrect decisions. At full strength, nine correct cases were lost and eight wrong cases became correct. The data refer to the first continuation token given 40 tokens of left context. Neither complete word prediction nor response behavior follows.

**Template transfer is uncertain.** Unlike the earlier single-site binary panel, the template advantage on the square is small. On the wider family it is positive in four seeds and negative in the fifth. With 10,000 paired resamples of both seeds and items, every interval below includes zero. A shared set of training examples, only five seeds, related passages, and multiple comparisons limit inference.

| Template minus plain, percentage points | WikiText | LAMBADA |
|---|---:|---:|
| Endpoint retained | +0.31 [−0.78, 1.56] | −0.55 [−2.50, 1.25] |
| Square | +1.02 [−2.50, 5.86] | +1.64 [−4.38, 9.92] |
| Wider family | +7.81 [−4.53, 17.73] | +3.83 [−25.47, 24.69] |

## Independent replay and counterexamples

All ten refitted primary adapter digests matched. Full-model predictions agreed with the cached suffix on all 5,120 fitted endpoints. They retained 5,075 original winners. Six probes found 54 cases with at least one change. That leaves 104 unresolved square cases after the original bound. No positive square disagreed with a probe.

For the wider family, 2,211 cases passed. An independent QR basis gives an explicit adverse rank-one change. Align its input with the projected activation and its output against the closest competing margin. At 99.999% of the final matrix budget and three sampled first-site scales, this produced a negative normalized gap below −0.00001 in 2,905 cases. Only four were unresolved. No positive wider result conflicted with this search. These are numerical counterexamples. The result explains why allowing a wider class of updates lowers coverage.

## Post hoc refinement

The follow-up selected the 104 unresolved square cases and four unresolved wider cases, with one case in both groups. It recomputed all rival distances at each local polynomial centre, allowed seven bisections and checked 129 first-site scales at both second-site endpoints. It added 88 positive square results and found 0 additional changes, leaving 16 unresolved. For the wider family it added 3 positives and 0 violations, leaving 1 unresolved. The resulting cumulative numerical counts are 5,050/5,120 for the square and 2,214/5,120 for the wider family.

Moving the centre prevents a large, known constant displacement from being treated as uncertainty for distant rivals. All ten adapter digests were reproduced. We retain the original paired intervals and counts above. [Selection and design](REFINE_PROTOCOL.md) · [Refinement results](results/joint_refine_summary.json)

## Separately specified news experiments

These two exploratory studies add 512 distinct prefixes, bringing the total to **1,024 unique prefixes and 498 distinct original winners**. They also add an equal-rank random projection control. Full model and cached endpoint winners agreed in all 7,680 additional cases. Neither comparison warrants a claim of matched task performance. We did not pool them with the primary comparison.

| Adaptation | Arm | Selected test /960 | Equal step /960 | Retained /1,280 | Square /1,280 | Wider /1,280 |
|---|---|---:|---:|---:|---:|---:|
| Four topics | Plain | 254 | 254 | 1,272 | 1,068 | 526 |
| Four topics | Template | 245 | 251 | 1,274 | 1,087 | 610 |
| Four topics | Random | 255 | 258 | 1,272 | 1,065 | 535 |
| Two topics | Plain | 688 | 688 | 1,209 | 86 | 13 |
| Two topics | Template | 763 | 882 | 1,256 | 981 | 227 |
| Two topics | Random | 723 | 726 | 1,212 | 81 | 12 |

**Four classes failed to adapt.** All 15 fits missed 120/160 on development, reaching just 48–53. The unadapted test score was 48/192. This is a negative result. [Design](NEWS_PROTOCOL.md) · [Four-class records](results/joint_news_summary.json)

**Two classes exposed a harder verification problem.** Fresh articles, an explicit sports/business question and up to 64 steps improved task accuracy from 45/192. Template protection exceeded plain square coverage in every seed, by 64.5 points [50.2, 77.8] on WikiText and 75.3 [61.3, 86.6] on LAMBADA. Actual retention rose by just 3.0 and 4.4 points. The plain fits reached 80–135 correct on development and template fits reached 128–130. First-site norms ranged from 9.68 to 14.91 for plain and 5.16 to 11.46 for template. The large coverage difference can reflect numerical slack, different updates and different adaptation. The original three-bisection bound left 2,513 cases unresolved after probes. [Design](TOPIC_PROTOCOL.md) · [Two-class records](results/joint_topics_summary.json)

## Proof boundary and publication priorities

The [Lean theorem](../../lean/ScaleCover.lean) proves that a validated ordered cover reaches every first-site scale provided each leaf's positive lower bound is correct throughout the interval and second-site family. It checks positive integer floors and adjacent endpoints. A square and its wider family can each contribute a cover. Captured activations, model binding, the numerical Taylor computation, readout inequalities and floating-point kernels remain trusted. We add binary64 padding, including dot-product allowances, without a proof of directed rounding for every operator. The earlier single-site integer evidence has a different scope.

Publication priorities are to verify the numerical producer independently, repeat the larger updates under matched first-site norms and task accuracy, and extend beyond one intervening attention block. Next-token preservation gives no guarantee of factuality, safety or multi-token generation.
