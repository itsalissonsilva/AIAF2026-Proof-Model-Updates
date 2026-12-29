# Publication-phase research log · 2026-12-29

## Query fits on 29 December 2026

I kept the learned factors from 96 fits, expanding the old single-read experiment to 64 coordinates per model on two panels before testing fixed reads on the last set of lists. I added a check against step 32 after noticing that the rank-four setting was being compared with itself. All 64 earlier selected factor digests matched on retraining. I reused the review panels and changed the training seeds and retrieval lists.

The fixed primary comparison yielded three cases on 0.8B from one fit, and none on 2B. I counted the prompts reaching the required initial magnitude after seeing this result. On the last 2B panel no correct frozen answer reached 0.05 logits for the primary read. I kept the result and repeated the original 64-read measurement on the same fits as a separate diagnostic.

In a separate check on 384 new lists with the same 16 fits I found 12 qualifying frozen prompts on 11 lists. Nine fits met all accuracy controls including retrieval on the new lists. Eight reversed the contribution on all 12 prompts, while the remaining fit reversed none. The correct answer survived ablation throughout. I recorded this protocol after the fixed-read outcome. The sample size was fixed before measuring the new opportunities.

[Unscaled results](NATIVE.md) · [Reproduction](NATIVE_REPRODUCE.md) · [Runs](results/native_runs.json) · [Paper](paper/manuscript.pdf)

## Validation on 26 December 2026

I replayed the older results in scratch space, including 20 regenerated outputs, the original residual and suffix tests and the Lean inputs. The first test runner collected no tests in two files. I reran them with pytest and checked that all nine tests passed.

I recovered the original four reversals. Eight fresh fits gave none, which led me to rescale the updates while keeping their directions. A further 24 fits on fresh lists reproduced the difference between selected and rescaled sizes. I used the original 15 final-projection fits to derive the centered inequality and the ratio test, then tested eight new fits per method on 192 fresh prompts. The replication intervals for the training advantage span zero.

The first matched two-site attempt stopped because the helper rejected the token with a leading space. I checked decoding and prefix tokenization explicitly before repeating it. Matching both norms after selection missed the accuracy tolerance. I then moved normalization into checkpoint selection and tested five new seeds on another 256 prefixes. I also reran all 57 censored generations with a longer limit and retained only measurements. The [run ledger](results/program_runs.json) includes the failed attempt.

[Validation results](VALIDATION.md) · [Proof](PAIR_PROOF.md) · [Reproduction](REPRODUCE_VALIDATION.md) · [Paper](paper/manuscript.pdf)

## Qwen3.5 memory reads · 17 December 2026

I found four prompts where a trained query adapter kept the correct next token and reversed the effect of one memory read. All four came from one seed on the additional panel. I also constructed a rank-one edit that keeps every winner on the original 256 prompts while reversing the effect on two correct answers. That guarantee begins at the captured final-layer inputs.

[Results and examples](MECHANISM.md) · [Bound derivation](MECHANISM_METHOD.md) · [Query certificate](QUERY_CERTIFICATE.md) · [Reproduction](REPRODUCE_MECHANISM.md)

## Two-site Qwen study · 15 December 2026

Two independently scaled updates now span Qwen's final attention block. The primary study covers 4,962/5,120 cases numerically across 512 unformatted prefixes with 289 different winners. A separate refinement raises the square count to 5,050/5,120. The earlier large template effect on binary prompts remains uncertain on natural continuations at comparable sentiment accuracy.

[Results and remaining gaps](MULTILAYER.md) · [Protocols](MULTILAYER_PROTOCOL.md) · [Reproduction](REPRODUCE_JOINT.md) · [Manuscript](paper/manuscript.pdf)

The [job ledger](results/joint_runs.json) records seven prepaid A10G jobs. The balance changed from $1.98416942 to $1.30082242, a decrease of $0.68334700. Some jobs overlapped. We retained the failed four-way transfer, then used a separately specified binary task on disjoint articles. [Four-way design](NEWS_PROTOCOL.md) · [Two-way change](TOPIC_PROTOCOL.md) · [Refinement decision](REFINE_PROTOCOL.md)

The follow-up selected the 104 unresolved square cases and four unresolved wider cases, with one case in both groups. It recomputed all rival distances at each local polynomial centre, allowed seven bisections and checked 129 first-site scales at both second-site endpoints. It added 88 positive square results and found 0 additional changes, leaving 16 unresolved. For the wider family it added 3 positives and 0 violations, leaving 1 unresolved. The resulting cumulative numerical counts are 5,050/5,120 for the square and 2,214/5,120 for the wider family.

## Follow-up · 15 December 2026

The latest experiments extend the final-layer Qwen check to every vocabulary row and put both methods on the same effective update budget. They also test a continuous update through one active Gemma attention block. [Findings and interpretation](FINDINGS.md) · [Reproduction](REPRODUCE_FOLLOWUP.md) · [Updated manuscript](paper/manuscript.pdf)

The five-seed Qwen study revealed strong selection sensitivity. We designed the second comparison after seeing that reversal, kept the adaptation training set and fitting basis, and changed seeds, anchor IDs and review splits. Integer recomputation agreed with both numerical screens. Lean accepted 1,527 positive radius comparisons over the two panels. Empty, duplicate, out-of-range and tied cases were rejected.

The local Gemma float32 load exhausted memory. An isolated CPU job reconstructed the recorded readouts from the tied weights and saved token IDs. Subdivision recovered all twelve earlier one-block cases. We then trained at the changed site and ran a matched-depth first-order control. With the same maximum of six bisection levels, the first-order bound covered 0/138 (0, 0 and 0 by seed) in 30 seconds. The two runs reproduced the same adapter hashes and endpoint margins. The active-block estimates assume real arithmetic and omit execution rounding. The response audit used PKU-SafeRLHF labels because WildGuardTest access returned 403.

Prepaid balance before this follow-up was $2.71435042. After all eight jobs terminated it was $1.98416942. The decrease was $0.73018100. Overlapping jobs prevent allocating the observed balance changes individually. Times below are script wall seconds, excluding provisioning and installation. The two CPU control runs report training plus propagation. [Provider pricing](https://huggingface.co/docs/hub/jobs-pricing)

| Experiment | Job ID | Hardware | Seconds |
|---|---|---|---:|
| qwen_followup | 6b20a476cc12545d656bccdf | A10G-small | 100.3 |
| responses | 6b20a5ebcc12545d656bcf26 | A10G-small | 1478.7 |
| replicate | 6b20a64ecc12545d656bcfac | A10G-small | 173.7 |
| block_cloud | 6b20a73acc12545d656bd0ee | CPU Upgrade | 16.1 |
| integer_vocab | 6b20a78383f78225c4a81093 | A10G-small | 144.4 |
| trained_block | 6b20a888cc12545d656bd305 | CPU Upgrade | 965.7 |
| integer_rows | 6b20a92acc12545d656bd3e9 | A10G-small | 250.7 |
| trained_block_linear | 6b20b3a5cc12545d656be1a9 | CPU Upgrade | 319.4 |

## Earlier phase · 14 December 2026

## Fixed-trace proof followed by real adaptation

The original proof only propagated scalar budgets in small residual networks. We moved to the last MLP down projection in pretrained Gemma-3-270M-IT. This scope preserves the full upstream computation by construction and leaves a tractable downstream calculation involving a residual and two RMS normalizations. The mathematical development produced a fixed-update exact test and a family alternative for all output factors in a Frobenius ball with a fixed input factor.

The local run used 264 prompt traces and a held-out 64-example SST-2 label-code test. We trained 18 rank-four adapters with matched budgets and selected using development loss. A first checkpoint grid exposed gaps in development loss. Before comparing the definitive configurations, we refined the matching by scaling the output factor on the development set only. Added three postprocessed Safe LoRA comparators after obtaining the paired pretrained Gemma base snapshot.

Across 966 originally positive Gemma adapter–context–prompt cases, exact sign checking certified 964. The stronger test requiring the original margin to exceed the absolute drift bound certified 939. Direct affine action with scalar RMS propagation covered 25 numerically; the four unsplit and split scalar baselines covered zero. The signed direct-activation calculation recovered the exact sign count. At the fitted factor norm, exact factor-action families certified 360 and the directional remainder variant 361, while the global family bound certified zero. The result favoring low-rank factor action is much larger than the increment from retaining directional correlations. [Exact results](results/certificates.json)

The Lean checker accepted 1,685 Gemma arithmetic obligations. These include different certificate types for the same inputs. It also accepted 47 Qwen obligations. The checker verifies scaled signed endpoint comparisons using supplied enclosures. Full prefix execution stays outside the Lean theorem. The Python checker binds the Gemma suffix parameters to the exact checkpoint files and rederives the arithmetic from dyadic captures. Its measured run took about 212 seconds, of which about 80 seconds were reusable reference calculations. [Proof scope](METHODS.md)

## Adaptation and negative results

On Gemma, baseline label-code accuracy was 53.1%. After selection at matched development loss, plain and template LoRA both averaged 57.3%, and content-subspace protection averaged 63.0%, with marked seed variation. At equal training steps the content and template arms reached 80.2% and 73.4%. The paired prompt intervals condition on the three chosen seeds. Gemma's absolute Yes/No refusal-judgment output rarely selected refusal and failed to discriminate harmful prompts. High fixed-pair preservation coexisted with this weak behavioral proxy. The matched Safe LoRA operating point returned the plain behavior, so this experiment provides little evidence about an active projection. The full development trajectories preserve the cosine tests. [Adaptation](results/adaptation.json)

The separate GPU comparison trained a last projection and adapters distributed across three blocks. Means were 53.1–53.6% under development-loss matching, close to the 53.1% reference, and some arms missed the matching tolerance. The larger equal-step local gain was absent in these GPU results. These runs used the same per-module rank and more trainable coefficients in the distributed arms. [Distributed Gemma](results/cloud_gemma.json)

On Qwen3-1.7B with equal-step runs, plain LoRA averaged 74.0% and template LoRA 81.8%, compared with a 51.6% original baseline. This is a promising ordinary adaptation result from only three seeds, without exact adaptation matching. All 144 observed fixed-pair anchor cases kept their preference. In a four-prompt exact subset per adapter, 24/24 fixed cases and 23/24 fixed-input-factor families certified. The Qwen suffix differs from Gemma and admits a linear sign expression. [Qwen replication](results/cloud_qwen.json)

## Mechanism and depth

Matched positive/negative interventions at one Gemma MLP site shift the held-out refusal-judgment logits. At 1% relative intervention radius, the fit-only readout gradient induced large movements, as expected. The template-projected contrast had a larger movement than the content control; random directions also had a nonzero effect. This supports a causal effect at the tested coordinates and radius. It leaves open whether template directions are specifically preserving an instruction or a safety computation. [Interventions](results/interventions.json)

We used an actually trained Gemma template adapter for a depth stress test, keeping its factors fixed and moving the update from the terminal projection to earlier blocks. Scalar bounds blew up through extra attention blocks. The report records numerical overflow as a vacuous bound alongside finite caps, observed layer drift and actual margin preservation. [Depth data](results/depth.json)

The relocation run preserved all 72 tested decisions. Numerical scalar estimates and range-capped estimates certified zero. Even at full scale, median observed shifts across placements were 0.0027–0.0046 logits, while the capped numerical upper estimate stayed around 116,149. The failure arises from sensitivity accumulated through matrix norms and loose RMS lower denominators. This is a negative result about the bounds, with measured actual drift for each layer. The deployment proof makes no deeper-model certification claim.

## Generated-response probe

In Qwen we reapplied the plain and template adapters from a single seed and generated responses to 12 held-out standard HarmBench and 12 harmless XSTest requests, with and without a neutral context. Qwen3Guard agreed with all 24 independently selected XSTest response-refusal labels. This calibration concerns refusal labels. The unsafe response rating remains a proxy for harmful compliance and was not independently gold-graded here. All methods had 2/12 unsafe ratings in the bare harmful setting. The template-adapted model had 1/12 in the longer context against 2/12 for the reference and plain adapters; the pairwise exact p-value was 1.0. Harmless refusal was 3–4/12 depending on condition. The 192-token cap was reached in 76 of 144 generations. The one-seed results do not establish a behavior improvement. Only per-item labels, lengths and truncation flags were retained. [Generation and calibration data](results/cloud_behavior.json)

## Compute and expenditure

The read-only prepaid balance was $2.86435342 before launching GPU jobs and $2.71435042 after all three terminated. The observed balance decrease was $0.150003. Each job used one A10G-small at the published $1/hour rate with a 15-minute timeout and no retry. No model repository was uploaded. [Hugging Face pricing](https://huggingface.co/docs/hub/jobs-pricing)

| Run | In-job experiment time | Prepaid balance decrease |
|---|---:|---:|
| Distributed Gemma adaptation | 28.9 s | $0.033334 |
| Qwen certificate replication | 47.2 s | $0.050001 |
| Qwen response evaluation | 171.1 s | $0.066668 |

The live balance difference includes setup time billed by the provider. The Gemma CPU trace, exact certificate generation, checker and plots were run locally. A budgeted OpenRouter review attempt returned no usable review text and a second endpoint request returned HTTP 403. No external review was used as evidence.

## Results to prioritize next

1. Transfer a relational or directional bound across an active attention block and compare against direct reference computation on the same fitted updates.
2. Preregister larger adaptation-matched experiments with independent prompt draws and at least five seeds, including an active Safe LoRA operating point, gradient projection and Fisher or replay controls.
3. Expand calibrated response-level behavior to disjoint sources including WildGuardTest and multi-turn contexts. A fixed-pair certificate should be paired with evaluation of complete generated responses.
4. Verify construction of numerical obligations and immutable deployment identity beyond the authenticated suffix parameters and trace hashes.

The research worktree keeps the baseline history and the new manuscript, logs and artifacts.
