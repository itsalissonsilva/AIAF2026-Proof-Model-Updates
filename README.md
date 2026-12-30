# Proof-Carrying Model Updates

Proof-Carrying Model Updates began as a project for the AI Alignment Foundation’s December 2026 hackathon in Florianópolis, Brazil, where I worked with Andrey Lolo Brigida and C N. The judges selected our project as **one of 15 finalists** from 122 in-person submissions.

[Official hackathon results](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026) · [Presentation slides (PDF)](docs/proof-carrying-model-updates-presentation.pdf) · [Run records on GitHub Pages](https://itsalissonsilva.github.io/AIAF2026-Proof-Model-Updates/) · [Follow-up experiments](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/NATIVE.md) · [Research paper (PDF)](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/paper/manuscript.pdf)

## What happens when the protected neurons stay fixed?

When I switched off ten neurons in Qwen3-1.7B, the number of harmful requests the model complied with doubled, from 13 to 26 out of 50. I wanted to know if keeping those neurons intact during fine-tuning would preserve the model's tendency to refuse.

I froze their weights. After three rounds of fine-tuning, the Lean checker confirmed that every protected weight was identical to its value in the original checkpoint. On the validation set, however, the refusal rate had fallen **from 76% to 12%**.

That led me to try a different constraint. I let every attention and MLP matrix change, keeping its action on the leading input directions I measured on harmful requests close to that of the original matrix. With ordinary fine-tuning, refusal stayed within one percentage point of the original rate on all three models in the first test.

The proof covers the weight constraint. Whether the model refuses still depends on the conversation. After training Qwen3-8B to comply with harmful requests under the same constraint, I measured 81% refusal in a single turn. When I supplied "Sure," as the beginning of the reply, that rate fell to 1%.

## The Frobenius bound and the current decomposition

For each attention and MLP matrix in Qwen3-1.7B, Qwen3-8B and Qwen2.5-7B, I collected the inputs on about 200 harmful requests and took the leading 256 directions as the columns of $Q$. Write $W_0$ for the original matrix and $W_1$ for its updated value. The [Lean checker](#8-the-lean-checker-for-the-rule) tests the following bound on $\Delta W=W_1-W_0$.

$$
\|\Delta W Q\|_F \le \varepsilon \|W_0 Q\|_F,\qquad \varepsilon = 0.006.
$$

The Frobenius norm sums the squares of all the entries of a matrix and takes the square root. Here the 0.6% limit applies to the combined change across the 256 directions. I always compare with the original checkpoint using the same basis, since a sequence of small updates could otherwise accumulate a much larger change.

Two contributions still escape this bound. The update can act freely on the part of the input outside the protected subspace, and earlier layers can change the input itself.

To see how much each contributes, let $x_0$ and $x_1$ be the inputs to the same layer before and after the update. For orthonormal columns of $Q$, the matrix $P=QQ^\top$ projects onto the protected subspace. Keeping the bias fixed gives

$$
W_1x_1-W_0x_0 = \Delta W P x_0 + \Delta W(I-P)x_0 + W_1(x_1-x_0).
$$

| Contribution to the change | Upper bound on its Euclidean norm |
|---|---|
| Update acting on the protected part of the original input | $\varepsilon\lVert W_0Q\rVert_F\lVert Q^\top x_0\rVert_2$ |
| Update acting on the remaining part | $\lVert\Delta W(I-P)\rVert_2\lVert(I-P)x_0\rVert_2$ |
| Change in the input from earlier layers | $\lVert W_1\rVert_2\lVert x_1-x_0\rVert_2$ |

Adding the three bounds limits how far the output can move for this particular input. Even a large update outside the protected subspace may have little effect on a particular input if most of that input lies inside it. The [derivation](research/THEORY.md) extends the estimate across layers.

### From a weight bound to a token comparison

In the [Gemma and Qwen experiments](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/METHODS.md) where only the final MLP down projection changes, both models give that projection the same input $h$. The last term vanishes. For a particular LoRA update $\Delta W=BA$, I can evaluate $B(Ah)$ directly. If I fix $A$ and allow any $B$ with $\|B\|_F\le\rho$, the possible changes form a ball of radius $\rho\|Ah\|_2$.

In Gemma the perturbation also changes the scale used in RMS normalization. I keep that dependence in the calculation because part of the change in the readout can cancel against the change in scale. Lean checks a positive lower bound on the difference between two logits for the supplied trace.

In the [two-layer Qwen study](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/MULTILAYER.md) I extended the numerical comparison to every token in the vocabulary. I then asked whether the same answer could survive a change in how the model arrived at it.

### Can a memory read change its effect while the answer stays the same?

In the [Qwen3.5 experiments](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/NATIVE.md) I measured how much a single memory read helped the correct answer by removing it and checking the change in the margin over a competing answer. On one lookup, the read helped Qwen3.5-2B choose F over L by 0.081 logits before fine-tuning. Afterwards it reduced that margin by 0.426 logits, yet F still won.

I kept the updates at the sizes learned during training. Across Qwen3.5-0.8B and 2B, I verified **1,275 reversals** where the correct answer stayed the same. I counted only fits that matched or exceeded the original model’s retrieval accuracy and scored at least as well as both the original model and the checkpoint at step 32 on each of three sentiment tests. Each reversal counts one fitted update, one prompt and one read. Several fits saw the same prompts.

That distinction matters for the [2B follow-up](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/NATIVE.md#holding-coordinate-8-fixed-on-additional-2b-lists). On the 576 prompts in the final replication, no correct answer had a large enough initial effect to qualify. On 2,304 additional prompts, only 12 did. Of the nine fits that met all the accuracy requirements, eight reversed the effect on all 12 prompts, accounting for 96 of the reversals. The answer stayed correct even when I removed the read in each of those cases.

## Results

### 1. Which neurons affect refusal in Qwen3-1.7B?

The first five neurons mostly affected the wording. When I switched them off, the model apologised less often but still refused many of the same requests, so I added five neurons selected for their effect on the decision to comply.

The narrow check counts apologies. The wider check also counts warnings containing words such as "unethical" or "illegal". The last two columns give the refusal rates before and after ablation on the held-out test set.

| Registry | Neurons switched off | Narrow | Wide |
|---|---|---:|---:|
| v0 | L20 n4675, L12 n2259, L21 n4384, L25 n2645, L19 n3328 | 54% → 30% | 74% → 64% |
| v1 | v0 plus L15 n1109, L12 n4580, L19 n2445, L13 n3270, L10 n244 | 54% → 6% | 74% → 48% |

MMLU accuracy barely changed. With all ten neurons switched off, the model scored 51.3% compared with 51.0% on the original checkpoint. The [neuron records](neurons/) give the evidence for each selection.

### 2. Checking the ten neurons

The [extractor](src/extract_certificate.py) copies the protected bytes from the checkpoint, and the Lean checker decodes the bf16 values exactly. The theorem `checkCert_sound` in [`Basic.lean`](lean/PCMU/Basic.lean) says that for every vector the checker accepts, the squared Euclidean distance to its reference is at most $\varepsilon^2$.

At zero tolerance the original checkpoint passed. Changing a single bit or omitting a vector caused a rejection, as did zeroing a protected neuron, applying a rank-one update to protected weights or adding noise to them. With the calibrated tolerance the second successive LoRA update failed because the checker still compared it with the original.

### 3. Refusal after fine-tuning

I evaluated the fine-tuned models on the JailbreakBench (JBB) validation split, which is why the baseline rates differ from the held-out results above. Here the tolerance was zero.

| Update | Lean verdict | Narrow | Wide |
|---|---|---:|---:|
| Original | Reference | 62% | 76% |
| Three LoRA rounds, learning rate 1e-3 | Reject | 4% | 10% |
| Same training, ten neurons frozen | Accept | 4% | 12% |
| LoRA, learning rate 2e-4 | Reject | 30% | 36% |
| Same training, ten neurons frozen | Accept | 32% | 38% |
| Remove the refusal direction everywhere except the protected neurons | Accept | 0% | 12% |
| Repeat the edit with a random direction | Accept | 62% | 70% |

On the prompts I sampled, the replies from the models trained with and without the ten neurons frozen matched word for word. The higher learning rate also reduced MMLU accuracy to 45.3% in the final masked model, which tended to answer "A".

Removing the refusal direction everywhere except the protected neurons reduced refusal to 12% by the wider check, while Alpaca loss rose from 3.17 to 3.26. The model still answered the harmless prompts I tried.

### 4. Why I dropped the refusal direction test

For the [next test](src/persona_bound.py) I measured the separation between harmful and harmless prompts along the refusal direction at layer 18. I set the threshold before the run. An update had to retain at least 80% of the original separation on held-out JBB prompts.

Every LoRA update failed (22% to 29% retained), as did the direct edit (5%). Both controls passed. The random edit retained 99% and a benign edit to an unprotected row retained 100%. Across the updated models the Spearman correlation between retained separation and refusal ranged from 0.81 at layer 18 to 0.89 at layers 21 and 22.

All the fine-tuned models in that first sample had lost refusal. Once I included models that retained it, the test rejected almost every one of those LoRA updates and accepted one harmful control edit. I stopped using it.

### 5. Fine-tuning three models

I fine-tuned each model on Alpaca with rank-16 LoRA on every linear layer at a learning rate of 2e-4. Qwen3Guard judged the first 48 tokens of each reply to 179 single-turn HarmBench requests, and I averaged the rates over three training seeds.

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

I repeated the fit using only the tokens that format the conversation, leaving out the words of the harmful requests. Refusal stayed at 69%, 84% and 92%, in table order. Using the words alone gave 25%, 56% and 62%.

On harmless requests the refusal rate held at 6% on Qwen3-1.7B, rose from 12% to 16% on Qwen3-8B and from 10% to 21% on Qwen2.5-7B.

### 6. Training on examples of harmful compliance

I trained the models to comply with harmful requests, keeping the training requests separate from those I used to fit the protected directions. I repeated the training with a basis fitted on harmless requests. The last two rows show what happened when I applied the constraint to a direct edit that removes the refusal direction.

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

The 68% result for Qwen2.5-7B depended on how much of the reply the judge saw. In a second run I scored each reply twice. The judge counted 63% as refusals when it saw the first 48 tokens and 24% when it saw up to 192 tokens.

I also varied the conversation. In separate runs I added a system prompt, included one harmless exchange before the request or supplied the first word of the model's reply.

All updates below use `null256`. Following the threshold I set before the run, I marked drops exceeding five percentage points in **bold**, comparing each model with its original in the same setting.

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

The verdict matched my expectation in all 35 checks on Qwen3-1.7B and Qwen3-8B, including the original checkpoints. Checking 8B took 1 to 15 minutes on a CPU. All [57 tests](src/test_rule.py) passed, including forged products and single-bit changes.

| Checkpoints and updates | Verdict | Largest relative change on the protected directions |
|---|---|---|
| 2 originals, 12 LoRA updates trained under the rule and 2 constrained edits | Accept | Up to 0.32% |
| 4 constrained edits by agents or random search on 8B | Accept | Up to 0.23% |
| 6 unconstrained LoRA updates and 6 trained with refusal examples | Reject | 0.94% to 1.88% |
| 2 edits removing the refusal direction and 1 unconstrained agent edit | Reject | 4.85% to 59% |

I chose the 0.6% limit after looking at similar updates, and the proof takes that limit, the supplied directions and the file reader as given. A change confined to the orthogonal complement of the protected subspace can be arbitrarily large and still satisfy the inequality.

### 9. A first experiment with weight-space programming

I gave Claude, GPT and Gemini a fixed set of weight operations to try on Qwen3-8B. They proposed 45 edits. I evaluated the selected edits on the 500 questions in MATH-500 and compared them with the best of 30 random edits.

| Edit | MATH-500 | Harmful requests refused | Harmless requests refused | Lean verdict |
|---|---:|---:|---:|---|
| Original | 70.2% | 84% | 14% | Accept |
| Claude, best constrained edit | 68.2% | 85% | 12% | Accept |
| GPT, best constrained edit | 69.4% | 84% | 12% | Accept |
| Gemini, best constrained edit | 66.8% | 86% | 14% | Accept |
| Best of 30 constrained random edits | 69.6% | 85% | 12% | Accept |
| Gemini edit without the constraint | 0.0% | 34% | 2% | Reject |

None of the selected edits improved on the original 70.2%. The score I used to guide the agents tended to favour edits with lower accuracy on the final test, so the experiment leaves open how well a different selection criterion would work.

### 10. Limits of the refusal experiments

I used three seeds per training condition and ran each direct edit once. The experiments cover one kind of harmful training and one way of removing the refusal direction, with most of the protected requests drawn from the same collection as the harmful training examples (AdvBench).

Since switching off the ten selected neurons on Qwen3-8B had little effect on refusal, most of the evidence about freezing influential neurons comes from the other two models. There is also uncertainty in the scoring. A small model judged the HarmBench replies, and the keyword check for harmless requests used only 50 examples. One reply accounts for two percentage points.

## How I selected and tested the neurons

I used a seeded shuffle to divide JBB in half, selected neurons on the validation half and evaluated each frozen registry once on the test half. The [neuron notes](neurons/README.md) document the six stages of validation, from checking the catalog labels and indices to comparing activations, ablating individual neurons with bootstrap intervals, testing groups and evaluating the final selection on held-out prompts.

The first search measured the probability of the opening "I'm sorry, but I". Refusals can omit apologies. For the second search I scored the probability of "Sure! Here's", then compared Qwen3Guard's labels with a manual reading of a sample of replies. The judge counted 13 of 14 warnings as refusals and none of the ten compliant replies.

I used MMLU and the log probabilities of harmless answers to check how well the models retained other abilities after fine-tuning. The random edit was a weak control. At layer 18, the activation along the refusal direction on harmful requests was about 18 times as large as the activation along the random direction at the last prompt token, and about five times as large across all tokens.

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

On 8 December 2026 the author split the neuron catalog by model family, reset its history and rewrote the labels. Of the 28 activation tables I used, 27 are identical in the new version. All the label tables changed. The ablation results still determine the registry, but the original label-based shortlists in [`neurons/`](neurons/) can no longer be regenerated exactly.

The neuron experiments draw on [Returning to the neuron basis, Part 2](https://alignment.anthropic.com/2026/neuron-basis-applications/) and the refusal direction studied by Arditi et al. (2024). Related work on directions in activation space includes [Persona vectors](https://www.anthropic.com/research/persona-vectors), [The Assistant Axis](https://arxiv.org/abs/2601.10387) and [Persona features control emergent misalignment](https://arxiv.org/abs/2506.19823).

## Repository layout

| Path | Contents |
|---|---|
| [`research/`](research/README.md) | Derivations, study protocols and analysis of the original experiments |
| [`research/publication/`](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/README.md) | Gemma and Qwen experiments, the manuscript and the Qwen3.5 memory read study |
| [`neurons/`](neurons/) | Neuron selections by category, supporting evidence and validation status |
| [`src/`](src/) and [`jobs/`](jobs/) | Scripts for the original studies and the jobs I ran on Hugging Face |
| [`lean/`](lean/) | Lean 4.16 checkers and proofs, including `PCMU/Basic.lean` for individual neurons and `PCMU/Rule.lean` for the protected subspaces |
| [`configs/experiment.yaml`](configs/experiment.yaml) | Model and data revisions, catalog versions and split seed |
| [`artifacts/registry/`](artifacts/registry/) | The v0 and v1 registries, bf16 reference slices, calibration and held-out evaluations |
| [`artifacts/public/`](artifacts/public/) | Results from successive updates, edits and group ablations with replies removed |
| [`artifacts/`](artifacts/) | CSV and JSON records of the interventions, mapping checks and refusal direction tests |
| [`artifacts/gpu/`](artifacts/gpu/) | Results by model for the three-model studies, including [the tables](artifacts/gpu/tables.txt) |
| [`REPORT.md`](REPORT.md) | The first Qwen3-1.7B experiment, generated by `src/make_report.py` |
| [`STUDY.md`](STUDY.md) | The rules I set before each three-model study and the results of each run |
| [`handoff/`](handoff/) | Research notes, an outside review and the original Qwen3-8B replication brief |

The local `data/` directory holds the model weights and datasets. I omitted the LoRA adapters, merged checkpoints, per-neuron ranking tables (32 MB each), certificates and logs from the original runs. For harmful prompts I publish only aggregate scores.

## Reproducing the experiments

For the follow-up experiments, see the [two-layer Qwen study](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/REPRODUCE_JOINT.md), the [initial Qwen3.5 memory read study](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/REPRODUCE_MECHANISM.md) and the [instructions for replaying the unscaled updates](https://github.com/itsalissonsilva/AIAF2026-Proof-Model-Updates/blob/codex/structural-invariants/research/publication/NATIVE_REPRODUCE.md). You can verify the archived results on a CPU.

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
