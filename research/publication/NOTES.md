# Publication-phase research log · 2026-12-14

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

The research worktree keeps the baseline history and the new manuscript, logs and artifacts. The present changes are uncommitted.
