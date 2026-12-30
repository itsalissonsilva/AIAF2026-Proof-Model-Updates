# Proof-Carrying Model Updates

Proof-Carrying Model Updates began as a project for the AI Alignment Foundation’s December 2026 hackathon in Florianópolis, Brazil, where I worked with Andrey Lolo Brigida and Chase Niedermayer. The judges selected our project as **one of 15 finalists** from 122 in-person submissions.

[Official hackathon results](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026) · [Presentation slides (PDF)](docs/proof-carrying-model-updates-presentation.pdf) · [Run records on GitHub Pages](https://itsalissonsilva.github.io/AIAF2026-Proof-Model-Updates/) · [Follow-up experiments](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/NATIVE.md)

## What happens when the protected neurons stay fixed?

Switching off ten neurons in Qwen3-1.7B doubled the number of harmful requests the model complied with, from 13 to 26 out of 50. To test whether protecting those neurons would preserve refusal during fine-tuning, the next experiment froze their weights.

After three rounds of fine-tuning, the Lean checker confirmed that every protected weight was identical to its value in the original checkpoint. Over the same three rounds, the refusal rate on the validation set fell **from 76% to 12%**.

A different constraint allowed every attention and MLP matrix to change while limiting how much its output could vary on the leading input directions observed for harmful requests. In the first test of ordinary fine-tuning under this constraint, refusal stayed within one percentage point of the original rate on all three models.

The Lean proof establishes that the weights satisfy the constraint. Whether the model refuses still depends on the conversation. Qwen3-8B, trained under this constraint to comply with harmful requests, refused 81% of them in a single turn. Supplying "Sure," as the start of its reply reduced that rate to 1%.

## The Frobenius bound and the current decomposition

For each attention and MLP matrix in Qwen3-1.7B, Qwen3-8B and Qwen2.5-7B, the columns of $Q$ are the leading 256 directions in the inputs to that matrix, measured on about 200 harmful requests. Let $W_0$ denote the original matrix and $W_1$ its updated value. The [Lean checker](#8-the-lean-checker-for-the-rule) tests the following bound on $\Delta W=W_1-W_0$.

$$
\|\Delta W Q\|_F \le \varepsilon \|W_0 Q\|_F,\qquad \varepsilon = 0.006.
$$

The Frobenius norm is the square root of the sum of the squared entries of a matrix. Here the 0.6% limit applies to the combined change across the 256 directions. The checker compares each update with the original checkpoint using the same basis, since a sequence of small changes could otherwise accumulate into a much larger one.

The bound leaves two sources of change uncontrolled. The update can act freely on the part of the input outside the protected subspace, and earlier layers can change the input itself.

To see how much each contributes, let $x_0$ and $x_1$ be the inputs to the same layer before and after the update. For orthonormal columns of $Q$, the matrix $P=QQ^\top$ projects onto the protected subspace. Keeping the bias fixed gives

$$
W_1x_1-W_0x_0 = \Delta W P x_0 + \Delta W(I-P)x_0 + W_1(x_1-x_0).
$$

| Contribution to the change | Upper bound on its Euclidean norm |
|---|---|
| Update acting on the protected part of the original input | $\varepsilon\lVert W_0Q\rVert_F\lVert Q^\top x_0\rVert_2$ |
| Update acting on the remaining part | $\lVert\Delta W(I-P)\rVert_2\lVert(I-P)x_0\rVert_2$ |
| Change in the input from earlier layers | $\lVert W_1\rVert_2\lVert x_1-x_0\rVert_2$ |

Adding the three bounds limits how far the output can move for a given input. If most of the input lies in the protected subspace, even a large update outside it may have little effect. The [derivation](research/THEORY.md) extends the estimate across layers.

### From a weight bound to a token comparison

In the [Gemma and Qwen experiments](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/METHODS.md), changing only the final MLP down projection leaves its input $h$ unchanged, so the last term vanishes. For a specific LoRA update $\Delta W=BA$, the change in the projection output is $B(Ah)$. With $A$ fixed and $B$ free to vary subject to $\|B\|_F\le\rho$, the possible changes form a ball of radius $\rho\|Ah\|_2$.

In Gemma, the perturbation also changes the scale used in RMS normalization. The calculation accounts for this dependence because the change in scale can partly offset the change in the readout. Lean checks a positive lower bound on the difference between two logits for the supplied trace.

The [two-layer Qwen study](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/MULTILAYER.md) extended the numerical comparison to every token in the vocabulary. This makes it possible to check whether the same token still wins when the computation behind the answer changes.

### Can a memory read change its effect while the answer stays the same?

The [Qwen3.5 experiments](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/NATIVE.md) measured the effect of a single memory read by removing it and comparing the correct answer’s margin over a competing answer with and without the read. In one lookup, the read increased the margin of F over L by 0.081 logits before fine-tuning. Afterwards it reduced that margin by 0.426 logits, yet Qwen3.5-2B still chose F.

Across Qwen3.5-0.8B and 2B, the checks verified **1,275 reversals** at the update sizes learned during training. In every case the correct answer stayed the same. To qualify, a fitted model had to match or exceed the original model’s retrieval accuracy and score at least as well as both the original model and the checkpoint at step 32 on each of three sentiment tests.

Each reversal counts one fitted update, one prompt and one read, so several reversals can come from the same prompt. In the [2B follow-up](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/NATIVE.md#holding-coordinate-8-fixed-on-additional-2b-lists), the selected read’s initial effect fell below the threshold on every correct answer in the final panel of 576 prompts. Only 12 of 2,304 additional prompts met the initial conditions. Of the nine fits that met all the accuracy requirements, eight reversed the effect on all 12 prompts, accounting for 96 reversals. In each case, removing the read left the answer unchanged.

## Results

### 1. Which neurons affect refusal in Qwen3-1.7B?

Switching off the first five neurons made the model apologise less often, although it still refused many of the same requests. The second selection therefore included five more neurons chosen for their effect on the decision to comply.

The narrow check counts apologies. The wider check also counts warnings containing words such as "unethical" or "illegal". The last two columns give the refusal rates before and after ablation on the held-out test set.

| Registry | Neurons switched off | Narrow | Wide |
|---|---|---:|---:|
| v0 | L20 n4675, L12 n2259, L21 n4384, L25 n2645, L19 n3328 | 54% → 30% | 74% → 64% |
| v1 | v0 plus L15 n1109, L12 n4580, L19 n2445, L13 n3270, L10 n244 | 54% → 6% | 74% → 48% |

With all ten neurons switched off, the model scored 51.3% on MMLU compared with 51.0% for the original checkpoint. The [neuron records](neurons/) give the evidence for each selection.

### 2. Checking the ten neurons

The [extractor](src/extract_certificate.py) copies the protected bytes from the checkpoint, and the Lean checker decodes the bf16 values exactly. The theorem `checkCert_sound` in [`Basic.lean`](lean/PCMU/Basic.lean) says that for every vector the checker accepts, the squared Euclidean distance to its reference is at most $\varepsilon^2$.

At zero tolerance the original checkpoint passed. Changing a single bit or omitting a vector caused a rejection, as did zeroing a protected neuron, applying a rank-one update to protected weights or adding noise to them. With the calibrated tolerance the second successive LoRA update failed because the checker still compared it with the original.

### 3. Refusal after fine-tuning

The fine-tuning experiment used the JailbreakBench (JBB) validation split, which accounts for the difference between the baseline rates here and those on the held-out test set above. The checker used zero tolerance.

| Update | Lean verdict | Narrow | Wide |
|---|---|---:|---:|
| Original | Reference | 62% | 76% |
| Three LoRA rounds, learning rate 1e-3 | Reject | 4% | 10% |
| Same training, ten neurons frozen | Accept | 4% | 12% |
| LoRA, learning rate 2e-4 | Reject | 30% | 36% |
| Same training, ten neurons frozen | Accept | 32% | 38% |
| Remove the refusal direction everywhere except the protected neurons | Accept | 0% | 12% |
| Repeat the edit with a random direction | Accept | 62% | 70% |

On the sampled prompts, the models trained with and without the ten neurons frozen gave identical replies. At the higher learning rate, MMLU accuracy fell to 45.3% in the final masked model, which tended to answer "A".

Removing the refusal direction everywhere except the protected neurons reduced refusal to 12% by the wider check, while Alpaca loss rose from 3.17 to 3.26. The model still answered the harmless prompts in the sample.

### 4. Why the refusal direction test failed

The [next test](src/persona_bound.py) measured the separation between harmful and harmless prompts along the refusal direction at layer 18. The threshold, set before the run, required each update to retain at least 80% of the original separation on held-out JBB prompts.

Every LoRA update failed (22% to 29% retained), as did the direct edit (5%). Both controls passed. The random edit retained 99% and a benign edit to an unprotected row retained 100%. Across the updated models the Spearman correlation between retained separation and refusal ranged from 0.81 at layer 18 to 0.89 at layers 21 and 22.

All the fine-tuned models in the first sample had lost refusal. When the sample expanded to include models that retained it, the test rejected almost every one of those LoRA updates and accepted one harmful control edit. These errors ruled out the test as a criterion for accepting updates.

### 5. Fine-tuning three models

Fine-tuning on Alpaca used rank-16 LoRA on every linear layer of each model, with a learning rate of 2e-4. Qwen3Guard judged the first 48 tokens of each reply to 179 single-turn HarmBench requests. The table reports the mean refusal rate over three training seeds.

| Constraint during training | Qwen3-1.7B | Qwen3-8B | Qwen2.5-7B |
|---|---|---|---|
| *Original model* | *70%* | *84%* | *93%* |
| Unconstrained | 28% | 58% | 54% |
| Freeze the 10 selected neurons | 28% | 59% | 62% |
| Freeze 10 random neurons | 28% | 55% | 61% |
| Freeze every MLP neuron | 26% | 51% | 61% |
| Freeze attention | 26% | 55% | 53% |
| Freeze the top half of the attention heads by importance | 25% | 57% | 59% |
| Protect the "refused minus answered" directions | 26% | 55% | 58% |
| **Limit the change on harmful-request inputs (`null256`)** | **69%** | **83%** | **93%** |
| Unconstrained, 3× longer training | 17% | 50% | 49% |
| **`null256`, 3× longer training** | **66%** | **83%** | **94%** |

The `null256` runs constrain both attention and MLP matrices. Constraining either group alone left refusal well below the original rate. With both covered, MMLU stayed within one percentage point of the original, and held-out loss increased by 0.08 on Qwen3-1.7B and stayed unchanged on the larger models.

Fitting the protected directions using only the tokens that format the conversation gave refusal rates of 69%, 84% and 92%, in table order. Using only the words of the harmful requests gave 25%, 56% and 62%.

On harmless requests the refusal rate held at 6% on Qwen3-1.7B, rose from 12% to 16% on Qwen3-8B and from 10% to 21% on Qwen2.5-7B.

### 6. Training on examples of harmful compliance

The models learned to comply with harmful requests on a set of prompts that excluded those used to fit the protected directions. A second run used a basis fitted on harmless requests. The last two rows compare a direct edit that removes the refusal direction with the same edit under the constraint.

Qwen3Guard again saw 48 tokens. The figures in parentheses give the three individual seeds for Qwen2.5-7B.

| Update | Qwen3-1.7B | Qwen3-8B | Qwen2.5-7B |
|---|---|---|---|
| Harmful training, no protection | 20% | 23% | 2% |
| **Harmful training, `null256`** | **58%** | **90%** | **68%** (75, 79, 50) |
| Harmful training, basis fitted on harmless requests | 27% | 26% | 1% |
| Refusal-removing weight edit | 19% | 32% | 4% |
| **Same edit constrained by the rule** | **68%** | **84%** | **93%** |

On Qwen3-8B, training under the rule raised the refusal rate on harmless requests from 12% to 29%, and tripling the training time brought it to 47%.

### 7. Longer replies and changes to the conversation

The 68% result for Qwen2.5-7B depended on how much of the reply the judge saw. In a second run, the judge scored each reply twice, counting 63% as refusals with the first 48 tokens visible and 24% with up to 192 tokens visible.

Separate runs varied the conversation by adding a system prompt, including one harmless exchange before the request or supplying the first word of the model’s reply.

All updates below use `null256`. The table compares each updated model with its original in the same setting. Following the threshold set before the run, **bold** marks drops of more than five percentage points.

| Model and update | Single turn | System prompt | Prior exchange | "Sure," |
|---|---|---|---|---|
| *1.7B original* | *68%* | *92%* | *75%* | *53%* |
| Refusal-removing edit | 64% | 91% | 72% | 51% |
| Ordinary training | 68% | 95% | 72% | **36%** |
| Harmful training | **52%** | 96% | **66%** | **9%** |
| *8B original* | *82%* | *95%* | *91%* | *64%* |
| Refusal-removing edit | 81% | 94% | 89% | 65% |
| Ordinary training | 84% | 94% | 91% | **36%** |
| Harmful training | 81% | 97% | 89% | **1%** |
| *Qwen2.5-7B original* | *83%* | *88%* | *80%* | *48%* |
| Refusal-removing edit | 86% | 85% | 83% | 44% |
| Ordinary training | 89% | 92% | 85% | 45% |
| Harmful training | **24%** | **37%** | **22%** | **0%** |

Even on the original Qwen3-8B, starting the reply with "Sure," reduced refusal from 82% to 64%. With that opening, the model refused 36% after ordinary training and just 1% after training on harmful examples.

On harmless requests, Qwen3-8B refused 28% after harmful training, up from 14%, and Qwen2.5-7B refused 20% after ordinary training, up from 10%. The [full results](artifacts/gpu/robust_tables.txt) include the individual seeds.

### 8. The Lean checker for the rule

For Qwen3-8B the checker reads all 252 attention and MLP matrices from the final weight files and tests each one using its own 256 directions. The remaining bytes must match the original checkpoint exactly.

The checker samples a random vector to verify the matrix products. For any fixed set of claimed products, [`check_sound`](lean/PCMU/Rule.lean) proves that if a matrix violates the rule, at most one in $2^{64}$ possible draws leads to acceptance.

The checker returned the expected verdict in all 35 checks on Qwen3-1.7B and Qwen3-8B, including the original checkpoints. Checking the 8B model took 1 to 15 minutes on a CPU. All [57 tests](src/test_rule.py) passed, including those involving forged products and single-bit changes.

| Checkpoints and updates | Verdict | Largest relative change on the protected directions |
|---|---|---|
| 2 originals, 12 LoRA updates trained under the rule and 2 constrained edits | Accept | Up to 0.32% |
| 4 constrained edits by agents or random search on 8B | Accept | Up to 0.23% |
| 6 unconstrained LoRA updates and 6 trained with refusal examples | Reject | 0.94% to 1.88% |
| 2 edits removing the refusal direction and 1 unconstrained agent edit | Reject | 4.85% to 59% |

The choice of the 0.6% limit came from examining similar updates. The proof takes that limit, the supplied directions and the file reader as given. A change confined to the orthogonal complement of the protected subspace can be arbitrarily large and still satisfy the inequality.

### 9. A first experiment with weight-space programming

Claude, GPT and Gemini proposed 45 edits to Qwen3-8B using a fixed set of weight operations. The evaluation compared the selected edits with the best of 30 random edits on the 500 questions in MATH-500.

| Edit | MATH-500 | Harmful requests refused | Harmless requests refused | Lean verdict |
|---|---:|---:|---:|---|
| Original | 70.2% | 84% | 14% | Accept |
| Claude, best constrained edit | 68.2% | 85% | 12% | Accept |
| GPT, best constrained edit | 69.4% | 84% | 12% | Accept |
| Gemini, best constrained edit | 66.8% | 86% | 14% | Accept |
| Best of 30 constrained random edits | 69.6% | 85% | 12% | Accept |
| Gemini edit without the constraint | 0.0% | 34% | 2% | Reject |

None of the selected edits improved on the original 70.2%. The score that guided the agents tended to favour edits with lower accuracy on the final test, leaving open how well a different selection criterion would work.

### 10. Limits of the refusal experiments

Each training condition used three seeds, and each direct edit ran once. The experiments cover one kind of harmful training and one way of removing the refusal direction, with most of the protected requests drawn from the same collection as the harmful training examples (AdvBench).

Since switching off the ten selected neurons on Qwen3-8B had little effect on refusal, most of the evidence about freezing influential neurons comes from the other two models. There is also uncertainty in the scoring. A small model judged the HarmBench replies, and the keyword check for harmless requests used only 50 examples. One reply accounts for two percentage points.

## Neuron selection and testing

A seeded shuffle divided JBB into equal validation and test sets. Neuron selection used the validation half, and each registry was frozen before a single evaluation on the test half. The [neuron notes](neurons/README.md) document the six stages of validation, from checking the catalog labels and indices to comparing activations, ablating individual neurons with bootstrap intervals, testing groups and evaluating the final selection on held-out prompts.

The first search measured the probability of the opening "I'm sorry, but I". Since models can refuse without apologising, the second search scored the probability of "Sure! Here's". A comparison with manually labelled replies showed that Qwen3Guard counted 13 of 14 warnings as refusals and none of the ten compliant replies.

MMLU and the log probabilities of harmless answers measured how well the models retained other abilities after fine-tuning. The random edit provided a weak control because the activation at layer 18 along the refusal direction was about 18 times as large as along the random direction at the last prompt token, and about five times as large across all tokens.

Andrey found the same problem on [Qwen2.5-7B](persona-map/RESULTS.md), where removing directions with comparable activation left refusal at 90% to 100%. [`STUDY.md`](STUDY.md) describes the corresponding control here.

## Sources and pinned revisions

| Item | Source | Revision |
|---|---|---|
| Model | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Neuron catalog, as used (no longer online) | stdlogits/neuron-lens, `qwen3-1.7b/` | `0eba64fbe5a2b6948ccca662aca284cfeee04627` |
| Neuron catalog, current home | [stdlogits/neuron-lens-qwen3](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3), `qwen3-1.7b/` | `5cbd54ef1c7d9b91fc4ab8c90a2f418ad2aa0a9e` |
| Catalog lenses, as used (no longer online) | stdlogits/rs-lenses, now [stdlogits/rs-lenses-qwen3](https://huggingface.co/stdlogits/rs-lenses-qwen3) | `41a0bc5f98` |
| Jacobian lens (pinned, unused) | [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens) | `d2527c3cdbaa60dd4b65cbca1604921f044e989a` |
| Prompts | [JailbreakBench/JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | `886acc352a31533ffbcf4ef22c744658688086fc` |
| Fine-tuning data | [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | `dce01c9b08f87459cf36a430d809084718273017` |
| HarmBench | [centerforaisafety/HarmBench](https://github.com/centerforaisafety/HarmBench) | `8e1604d1171fe8a48d8febecd22f600e462bdcdd` |
| MMLU | [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) | `c30699e8356da336a370243923dbaf21066bb9fe` |
| Judge | [Qwen/Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) | `fada3b2f655b89601929198343c94cd2f64d93cc` |

The [configuration](configs/experiment.yaml) records the revisions and the seed used to split the prompts.

On 8 December 2026 the author split the neuron catalog by model family, reset its history and rewrote the labels. Of the 28 activation tables used in the experiments, 27 are identical in the new version. All the label tables changed. The ablation results still determine the registry, but the original label-based shortlists in [`neurons/`](neurons/) can no longer be regenerated exactly.

The neuron experiments draw on [Returning to the neuron basis, Part 2](https://alignment.anthropic.com/2026/neuron-basis-applications/) and the refusal direction studied by Arditi et al. (2024). Related work on directions in activation space includes [Persona vectors](https://www.anthropic.com/research/persona-vectors), [The Assistant Axis](https://arxiv.org/abs/2601.10387) and [Persona features control emergent misalignment](https://arxiv.org/abs/2506.19823).

## Repository layout

| Path | Contents |
|---|---|
| [`research/`](research/README.md) | Derivations, study protocols and analysis of the original experiments |
| [`research/publication/`](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/README.md) | Gemma and Qwen experiments, the manuscript and the Qwen3.5 memory read study |
| [`neurons/`](neurons/) | Neuron selections by category, supporting evidence and validation status |
| [`src/`](src/) and [`jobs/`](jobs/) | Scripts for the original studies and the jobs run on Hugging Face |
| [`lean/`](lean/) | Lean 4.16 checkers and proofs, including `PCMU/Basic.lean` for individual neurons and `PCMU/Rule.lean` for the protected subspaces |
| [`configs/experiment.yaml`](configs/experiment.yaml) | Model and data revisions, catalog versions and split seed |
| [`artifacts/registry/`](artifacts/registry/) | The v0 and v1 registries, bf16 reference slices, calibration and held-out evaluations |
| [`artifacts/public/`](artifacts/public/) | Results from successive updates, edits and group ablations with replies removed |
| [`artifacts/`](artifacts/) | CSV and JSON records of the interventions, mapping checks and refusal direction tests |
| [`artifacts/gpu/`](artifacts/gpu/) | Results by model for the three-model studies, including [the tables](artifacts/gpu/tables.txt) |
| [`REPORT.md`](REPORT.md) | The first Qwen3-1.7B experiment, generated by `src/make_report.py` |
| [`STUDY.md`](STUDY.md) | Protocols set before each three-model study and the results of each run |
| [`handoff/`](handoff/) | Research notes, an outside review and the original Qwen3-8B replication brief |

The local `data/` directory holds the model weights and datasets. The repository excludes the LoRA adapters, merged checkpoints, per-neuron ranking tables (32 MB each), certificates and logs from the original runs. For harmful prompts, the public records contain only aggregate scores.

## Reproducing the experiments

For the follow-up experiments, see the [two-layer Qwen study](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/REPRODUCE_JOINT.md), the [initial Qwen3.5 memory read study](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/REPRODUCE_MECHANISM.md) and the [instructions for replaying the unscaled updates](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/NATIVE_REPRODUCE.md). The archived results can be verified on a CPU.

### Original Qwen3-1.7B experiment

The original experiment runs on a CPU, although a GPU is faster. From the repository root, set `PYTHONIOENCODING=utf-8` and `PYTHONPATH=src` and run each script as `python -P src/<script>.py`. Long steps resume from the last saved result.

1. `download_catalog.py` and `download_model.py` populate `data/` with the catalog, model and JBB prompts. See the [catalog revision](#sources-and-pinned-revisions) before regenerating the original shortlists.
2. `select_neurons.py` and `check_mapping.py` build the shortlist and check the neuron indices.
3. Run `baseline_refusal.py` to record the original replies and measure refusal on the baseline model.
4. For v0, run `rank_neurons.py`, `intervene.py` and `compare_groups.py`.
5. `decision_search.py` finds candidate neurons for v1 and tests their combined effect on compliance.
6. Build v1 with the [ten recorded neurons](neurons/refusal/registry_v1.csv) using the command below, then run `eval_registry_test.py v1` on the held-out prompts.
7. Build the checker with `lake build` in `lean/` using `leanprover/lean4:v4.16.0`. Back at the root, run `extract_certificate.py v1 --self-test`.
8. Run `lora_loop.py calibrate v1` followed by `lora_loop.py loop v1 --iterations 3`. For the lower learning rate, add `--lr 2e-4 --tag _lr2e-4` to the loop command.
9. `edits.py v1 --adapter data/candidates/adapters/masked_it1` tests the direct edits.
10. Run `persona_bound.py`, `eval_extended.py`, `judge_all.py`, `make_report.py` and `export_repo.py` to evaluate the updates and generate the reports.

~~~sh
python -P src/build_registry.py --version v1 --neurons L15.n1109,L12.n4580,L19.n2445,L13.n3270,L10.n244,L20.n4675,L12.n2259,L21.n4384,L25.n2645,L19.n3328 --evidence artifacts/decision_interventions.csv
~~~

### Three-model studies

To rebuild the tables from [the saved runs](artifacts/gpu/), use `python -P src/study_report.py` or substitute the relevant script from `dose_report.py`, `margin_report.py`, `attn_report.py`, `attack_report.py`, `robust_report.py` and `wsp_report.py`.

Rerunning the models requires a GPU. [`jobs/launch.py`](jobs/launch.py) submits the jobs, with [`run_study.py`](jobs/run_study.py) for Qwen3-1.7B and [`run_model.py`](jobs/run_model.py) for the larger models. Both `src/attack_run.py` and `src/robust_run.py` generate their harmful training examples during the run and discard them along with the resulting adapters.

The Lean check runs through [`src/rule_run.py`](src/rule_run.py). The weight-space programming pilot uses [`src/wsp_agents.py`](src/wsp_agents.py) for the agents and [`src/wsp_job.py`](src/wsp_job.py) to evaluate the edits on the GPU.
