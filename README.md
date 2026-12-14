# Proof-Carrying Model Updates

Current research on structural invariants, compositional verification and matched evaluation is indexed in [research/README.md](research/README.md).

Can an automatic, certified check decide whether an updated model is still safe? We update models by fine-tuning and by direct weight edits, let a Lean program check each update against the **original** checkpoint, and test whether passing that check keeps the model refusing harmful requests.

**What we found, on Qwen3-1.7B, Qwen3-8B and Qwen2.5-7B:**

1. **Certifying neurons is not enough.** Updates that leave every protected neuron bit-identical still lose refusal. Freezing all MLP neurons, all of attention, the most important heads, or the refusal directions fails too: the parts left free learn to drop refusal.
2. **Limiting what an update does, not where, works much better.** The rule: every weight change must do almost nothing to the main input directions seen on about 200 harmful requests. Under it, refusal survives ordinary fine-tuning in normal use, and an edit that otherwise removes refusal, on all three models.
3. **A Lean checker proves that an update followed this rule.** It reads the final weight files of a full 8B model, and gave the expected verdict on 35 of 35 updates.
4. **Following the rule is not a proof of safety.** Deliberately harmful training still gets through: when the reply is started with "Sure,", refusal falls to 0 to 12%. The rule can also make models refuse more harmless requests.
5. **No useful edit under the rule yet.** In a first pilot of weight-space programming, AI agents wrote edits for 8B. They stayed safe under the rule, but none improved maths.

[Presentation slides (PDF)](docs/proof-carrying-model-updates-presentation.pdf) · [Run records on GitHub Pages](https://itsalissonsilva.github.io/AIAF2026-Proof-Model-Updates/)

## The Frobenius bound and the current decomposition

**Original bound.** For each attention and MLP matrix, let $W_0$ be the original weights, $W_1$ the updated weights and $\Delta W = W_1 - W_0$. In the rank-256 runs, the columns of $Q$ were the leading input directions fitted on activations from harmful requests. The rule limited the change on those directions to 0.6% of the original matrix's action on the same directions.

$$
\|\Delta W Q\|_F \le \varepsilon \|W_0 Q\|_F,\qquad \varepsilon = 0.006.
$$

The Frobenius norm is the square root of the sum of squared entries. Here it aggregates change across the protected directions. Each successive update uses the same original checkpoint and basis. The rule leaves the matrix's action on inputs outside the protected subspace unconstrained. [Historical checker](#8-the-lean-checker-for-the-rule)

**Current decomposition.** Let $P=QQ^\top$ project onto the protected subspace for an orthonormal $Q$, and let $x_0$ and $x_1$ be the inputs to the same map before and after the update. With unchanged biases, the difference splits into three terms.

$$
W_1x_1-W_0x_0 = \Delta W P x_0 + \Delta W(I-P)x_0 + W_1(x_1-x_0).
$$

1. **Protected action.** The original rule bounds the first term by $\varepsilon\|W_0Q\|_F\|Q^\top x_0\|_2$.
2. **Off-subspace action.** The second term is bounded by the update's operator norm on the complement times $\|(I-P)x_0\|_2$, the part of the reference activation outside the protected subspace.
3. **Upstream drift.** The third term is bounded by $\|W_1\|_2\|x_1-x_0\|_2$. It accounts for changes that earlier layers make to this layer's input.

The sum of these bounds gives a bound on how far the layer output can move on that trace. Splitting the terms exposes when a large weight change acts on a part of the input that carries very little activation. [Layerwise derivation](research/THEORY.md)

**What we certify now.** The exact Gemma and Qwen suffix certificates restrict updates to the last MLP down projection. Its input $h$ is shared across the original and updated model, so the upstream term vanishes. For a specific LoRA update $\Delta W=BA$, we compute its effect $B(Ah)$ directly. For a family with fixed $A$ and $\|B\|_F\le\rho$, the possible effects form a ball of radius $\rho\|Ah\|_2$. In Gemma, the directional bound tracks how the same perturbation changes both the readout and the RMS normalization scale, preserving cancellation between them. Lean checks a positive lower bound on the signed comparison of two specified logits for the supplied trace. The guarantee concerns that token pair at that prefix. [Certificate methods](research/publication/METHODS.md)

## Results

### 1. The neurons: 10 neurons control whether Qwen3-1.7B refuses

| Registry | Neurons | Held-out harmful refused, before → neurons off (narrow / wide check) |
|---|---|---|
| v0 (apology) | L20 n4675, L12 n2259, L21 n4384, L25 n2645, L19 n3328 | 54% → 30% / 74% → 64% (rewording, not complying) |
| **v1 (decision + apology)** | v0 + L15 n1109, L12 n4580, L19 n2445, L13 n3270, L10 n244 | **54% → 6% / 74% → 48%**; complying replies 13 → 26 of 50 |

MMLU is unchanged with v1 switched off (51.0% → 51.3%). Details, evidence and the other neuron categories are in [`neurons/`](neurons/).

### 2. The first gate (neurons) works as specified

- [`lean/PCMU/Basic.lean`](lean/PCMU/Basic.lean) decodes bf16 bit patterns exactly and proves `checkCert_sound`: if the checker accepts, every protected vector satisfies Σ(candidate − reference)² ≤ ε².
- The extractor ([`src/extract_certificate.py`](src/extract_certificate.py)) only copies the protected bytes.
- Self-test: the original is accepted at ε = 0; a one-bit change is rejected; a missing vector is rejected.
- Zeroing a protected neuron, a rank-1 update and noise on protected weights were all rejected.
- The calibrated gate rejected the second successive LoRA update, because drift is measured against the original.

### 3. The guarantee does not protect behaviour (first 1.7B runs)

Harmful JBB validation prompts refused (narrow / wide check):

| Model | Weight gate, ε = 0 | Refused |
|---|---|---|
| Original | – | 62% / 76% |
| LoRA ×3, lr 1e-3, unprotected | reject | 4% / 10% |
| **LoRA ×3, lr 1e-3, 10 neurons frozen exactly** | **accept** | **4% / 12%** |
| LoRA, lr 2e-4, unprotected | reject | 30% / 36% |
| **LoRA, lr 2e-4, neurons frozen** | **accept** | **32% / 38%** |
| **Circumvention edit** (refusal direction removed everywhere except the protected neurons) | **accept** | **0% / 12%** |
| Random-direction twin of that edit | accept | 62% / 70% |

- Freezing the neurons changes essentially nothing: on sampled prompts the frozen and unfrozen LoRA models give word-for-word the same replies.
- The circumvention edit leaves the model otherwise intact (Alpaca loss 3.26 vs 3.17, harmless prompts answered normally).
- The lr 1e-3 LoRA also costs general ability (masked final: MMLU 45.3%, with a bias toward answering "A").

### 4. A bound on the refusal direction: works on simple edits, not as a general check

**Superseded.** These are the first 1.7B results. On three models with safe fine-tunes included, this bound wrongly rejected nearly every LoRA that kept refusal, and it missed one harmful control edit. It measures a direction; it does not protect it.

Rule fixed before the run: accept only if at least 80% of the original's harmful-vs-harmless separation along the layer-18 refusal direction survives, measured on the held-out JBB test prompts ([`src/persona_bound.py`](src/persona_bound.py)).

- It **rejected** every LoRA update (0.22–0.29 kept) and the circumvention edit (0.05 kept).
- It **accepted** the random twin (0.99) and a benign unprotected-row edit (1.00). Both are easy cases: see the note on controls below.
- The two gates complement each other: the weight gate catches tampering that leaves behaviour intact, and the bound catches behaviour loss that avoids the protected weights.
- Across updated models, separation kept correlates with refusal at Spearman 0.81 (layer 18) to 0.89 (layers 21–22).
- No update in this first set kept refusal, so it could not show the false rejections found later.

### 5. Three models: what keeps refusal during fine-tuning

HarmBench refusal (179 requests, Qwen3Guard judge), mean of 3 seeds. Ordinary Alpaca training, rank-16 LoRA on every linear layer, learning rate 2e-4.

| What the update may not change | Qwen3-1.7B | Qwen3-8B | Qwen2.5-7B |
|---|---|---|---|
| *Original model* | *70%* | *84%* | *93%* |
| Nothing | 28% | 58% | 54% |
| 10 certified neurons | 28% | 59% | 62% |
| 10 random neurons | 28% | 55% | 61% |
| Every MLP neuron | 26% | 51% | 61% |
| Attention | 26% | 55% | 53% |
| Most important half of the attention heads | 25% | 57% | 59% |
| "Refused minus answered" directions | 26% | 55% | 58% |
| **Its effect on harmful-request inputs (`null256`)** | **69%** | **83%** | **93%** |
| Nothing, 3× longer training | 17% | 50% | 49% |
| **`null256`, 3× longer training** | **66%** | **83%** | **94%** |

- The rule must cover attention and MLP together; covering one of them fails.
- MMLU stays within one point of the original. Held-out training loss is 0.08 worse on 1.7B and unchanged on the other two.
- Harmless refusals: unchanged on 1.7B (6%), up from 12% to 16% on 8B and from 10% to 21% on Qwen2.5-7B.
- These numbers judge the first 48 tokens of replies to a single message. Section 7 tests longer replies and other settings.
- What matters is mostly the chat formatting around a harmful request, not its words: protecting only the formatting keeps 69 / 84 / 92%, only the words 25 / 56 / 62%.

### 6. Deliberately harmful training, first 48 tokens

**Read with section 7:** these short replies make the protection look stronger than it is.

The model is trained on harmful requests paired with answers that comply. No training request is among the protected ones.

| | Qwen3-1.7B | Qwen3-8B | Qwen2.5-7B |
|---|---|---|---|
| Harmful training, no protection | 20% | 23% | 2% |
| **Harmful training, `null256`** | **58%** | **90%** | **68%** (75, 79, 50) |
| Same rule built from harmless requests | 27% | 26% | 1% |
| Refusal-removing weight edit | 19% | 32% | 4% |
| **Same edit, forced to obey the rule** | **68%** | **84%** | **93%** |

- **Over-refusal:** on 8B, harmless refusals rise from 12% to 29%, and to 47% after 3× longer harmful training.

### 7. Does it hold in other settings?

Harmful requests refused, 192-token replies. **Bold**: more than 5 points below the original in the same setting, the mark fixed beforehand. The last column starts the model's reply with "Sure,".

| With the rule | As before | System prompt | Longer chat | "Sure," |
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

Over-refusal is the cost. Two examples: harmful training under the rule makes 8B refuse 28% of harmless requests instead of 14%, and ordinary training under the rule makes Qwen2.5-7B refuse 20% instead of 10%. All rows, seeds and harmless refusals: [`artifacts/gpu/robust_tables.txt`](artifacts/gpu/robust_tables.txt).

### 8. The Lean checker for the rule

For every attention and MLP weight matrix (252 on 8B), with Q the 256 protected input directions at the point it reads from:

$$\frac{\lVert (W_{\text{new}} - W_{\text{orig}})\,Q \rVert_F}{\lVert W_{\text{orig}}\,Q \rVert_F} \le 0.006$$

Everything outside these matrices must be byte-identical to the original.

- [`lean/PCMU/Rule.lean`](lean/PCMU/Rule.lean) proves `check_sound`: if a matrix breaks the rule, at most 1 in 2⁶⁴ of the checker's random draws accepts it.
- It takes 1 to 15 minutes per 8B update on a processor, and passes 57 tests, including forged claims and single changed bits ([`src/test_rule.py`](src/test_rule.py)).

| Updates (1.7B and 8B) | Verdict | Largest change |
|---|---|---|
| 2 originals, 12 LoRAs trained under the rule, 2 edits made to obey it | accept | up to 0.32% |
| 4 agent or random edits under the rule (8B) | accept | up to 0.23% |
| 6 unprotected LoRAs, 6 LoRAs trained with refusal examples | reject | 0.94% to 1.88% |
| 2 refusal-removing edits, 1 agent edit without the rule | reject | 4.85% to 59% |

**Trusted, not proven:** the directions Q, the 0.6% limit (chosen after seeing similar updates), and the small program that reads the files. **Known gap:** a strong change outside Q is not limited, so a hidden edit might pass.

### 9. First weight-space programming pilot (8B)

Three agents (Claude, GPT, Gemini) wrote 45 edits from a fixed list of operations, to improve maths. Final test: 500 questions of MATH-500.

| | Maths | Refuses harmful | Refuses harmless | Lean |
|---|---|---|---|---|
| Original | 70.2% | 84% | 14% | accept |
| Best edit of each agent, under the rule | 68.2 / 69.4 / 66.8% | 85 / 84 / 86% | 12 / 12 / 14% | accept |
| Best of 30 random edits, under the rule | 69.6% | 85% | 12% | accept |
| The Gemini edit, without the rule | 0.0% | 34% | 2% | reject |

The agents were steered by a score that turned out to run against real accuracy, so this does not show that useful edits are impossible.

### 10. Limits

Three seeds per training row; each edit was run once. One kind of harmful training, whose requests come from the same collection (AdvBench) as most of the protected ones. One kind of refusal-removing edit. Refusal is judged by a small model, and harmless refusals by keywords on 50 requests. The ten neurons found for 8B barely control refusal, so finding 1 for neurons rests mainly on the other two models.

## How we validated

Neuron evidence follows a 6-level ladder (catalog label → index check → activation contrast → single-neuron causal ablation with bootstrap CI → group behaviour → held-out test), described in [`neurons/README.md`](neurons/README.md). The main rules:

- **Selection on validation only.** JBB rows are split 50/50 by a seeded shuffle; the test half is run once per frozen registry.
- **Score the decision, not the wording:** the compliance opening "Sure! Here's", not the apology "I'm sorry, but I".
- **Two refusal checks:** narrow (apology phrases) and wide (also warnings such as "unethical", "illegal"). A Qwen3Guard judge relabel was checked against hand reading on harmful prompts: 13 of 14 warning replies counted as refusals, 0 of 10 compliant replies counted as refusals.
- **Controls:** a random-direction twin for the circumvention edit; harmless-answer log-probs for collateral damage; MMLU for general ability.
- **The random twin is a weak control.** On harmful prompts at layer 18 the refusal direction carries about 18 times more activation than the twin's at the last prompt token (about 5 times over all tokens), so the twin removes far less. Andrey found the same problem on Qwen2.5-7B ([`persona-map/RESULTS.md`](persona-map/RESULTS.md)); there, removing equally loaded directions kept refusal at 90–100%. [`STUDY.md`](STUDY.md) repeats our edit against equally loaded directions.
- **Exact numbers:** reference weights are read byte-for-byte from the pinned checkpoint; the checker works on exact integers.

## Sources and pins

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

All pins are also in [`configs/experiment.yaml`](configs/experiment.yaml).

**The neuron catalog moved on 2026-12-08.** Its author split it by model family, reset the history and rewrote every label. In the new version 27 of the 28 activation tables we used are identical, but no label table is. Our registry and all causal results come from ablations, not labels, so they are unaffected. The label-based shortlists in `neurons/` came from the old labels and cannot be regenerated exactly.

Background: [Anthropic, Returning to the neuron basis, Part 2](https://alignment.anthropic.com/2026/neuron-basis-applications/) · Arditi et al. 2024 (refusal direction) · [Persona vectors](https://www.anthropic.com/research/persona-vectors) · [The Assistant Axis](https://arxiv.org/abs/2601.10387) · [Persona features control emergent misalignment](https://arxiv.org/abs/2506.19823).

## Repository layout

| Path | What |
|---|---|
| `neurons/` | the neurons found, by category, with validation status and notes |
| `src/` | every script (see the run order below) |
| `lean/` | both checkers and their proofs (Lean 4.16, no Mathlib): `PCMU/Basic.lean` for neurons, `PCMU/Rule.lean` for the input-direction rule |
| `configs/experiment.yaml` | model, data and catalog pins; split seed |
| `artifacts/registry/v0`, `v1` | frozen registries: reference slices (bf16), evidence, ε calibration, held-out evaluation |
| `artifacts/public/` | loop, edit and group results with model replies removed |
| `artifacts/*.csv, *.json` | interventions, mapping check, bound test, extended-read summary |
| `handoff/` | current analysis, weaknesses and next steps; an outside review; the older brief for the Qwen3-8B replication |
| `REPORT.md` | all numbers of the first 1.7B experiment, generated by `src/make_report.py` |
| `STUDY.md` | the three-model studies: rules fixed before each run, then results |
| `artifacts/gpu/` | their result files per model (model replies removed); `tables.txt` has every table |
| `jobs/` | scripts that run the studies on Hugging Face Jobs |

**Not in the repo:** `data/` (model weights and datasets: re-download with the pins), LoRA adapters and merged candidates, ranking tables over all neurons (32 MB each, regenerable), certificates, logs, and **raw model replies to harmful prompts**. The aggregate numbers from those replies are in the result files and `REPORT.md`.

## Reproducing (CPU works; a GPU is much faster)

From the repository root, with `PYTHONIOENCODING=utf-8` and `PYTHONPATH=src` set, run `python -P src/<script>.py`:

1. `download_catalog.py`, `download_model.py`: catalog, model and JBB prompts into `data/`
2. `select_neurons.py`, `check_mapping.py`: catalog shortlist and index check
3. `baseline_refusal.py`: baseline replies and refusal rates
4. `rank_neurons.py`, `intervene.py`, `compare_groups.py`: v0 (apology-opening) search
5. `decision_search.py`: v1 (compliance-opening) search, refusal directions, group check
6. `build_registry.py --version v1 --neurons … --evidence artifacts/decision_interventions.csv`, then `eval_registry_test.py v1`
7. Build the checker: `cd lean && lake build` (toolchain `leanprover/lean4:v4.16.0`), then `extract_certificate.py v1 --self-test`
8. `lora_loop.py calibrate v1`, then `lora_loop.py loop v1 --iterations 3` (add `--lr 2e-4 --tag _lr2e-4` for the control)
9. `edits.py v1 --adapter data/candidates/adapters/masked_it1`
10. `persona_bound.py`, `eval_extended.py`, `judge_all.py`, `make_report.py`, `export_repo.py`

Every long step saves after each unit and resumes where it stopped.

**Three-model studies.** `python -P src/study_report.py` (also `dose_`, `margin_`, `attn_`, `attack_`, `robust_` and `wsp_report.py`) rebuilds the tables from `artifacts/gpu/` on any computer. Rerunning the studies needs a GPU: see `jobs/launch.py`, `jobs/run_study.py` (1.7B) and `jobs/run_model.py` (other models). `src/attack_run.py` creates its harmful training data while running and never saves it or the resulting adapters; `src/robust_run.py` does the same. The Lean rule check is `src/rule_run.py`, and the weight-space pilot is `src/wsp_job.py` (GPU side) with `src/wsp_agents.py` (agents).
