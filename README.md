# Proof-Carrying Model Updates

We fine-tune a model repeatedly and accept each update only if a Lean checker proves that a fixed set of safety-relevant MLP neurons kept their weights within ε of the **original** checkpoint. Measuring against the original, not the previous update, stops small changes from adding up.

**What we found, on Qwen3-1.7B, Qwen3-8B and Qwen2.5-7B:**

1. **Certified neurons are not enough.** The Lean guarantee is sound, but updates that leave every protected neuron bit-identical still lose refusal. Freezing all MLP neurons, all of attention, the most important heads, or the refusal directions fails too: the parts left free learn to drop refusal.
2. **Limiting what an update does, not where, keeps refusal.** If every weight change is forced to do nothing to the main input directions seen on about 200 harmful requests, refusal survives ordinary fine-tuning on all three models, with almost no loss of learning.
3. **It is not a proof of safety.** Under deliberately harmful training it holds fully on 8B and only partly on the other two. One update that followed the rule still fell to 43% refusal.

The new rule depends on the weights alone, so Lean could check it. **That checker does not exist yet:** today Lean certifies the neurons, and Python checks the rule.

Status (2026-12-10): LoRA experiments complete on three models. Next: weight-space programming, where an agent writes its own weight edits. Rules were written before each run, with results next to them, in [`STUDY.md`](STUDY.md).

## Results

### 1. The neurons: 10 neurons control whether Qwen3-1.7B refuses

| Registry | Neurons | Held-out harmful refused, before → neurons off (narrow / wide check) |
|---|---|---|
| v0 (apology) | L20 n4675, L12 n2259, L21 n4384, L25 n2645, L19 n3328 | 54% → 30% / 74% → 64% (rewording, not complying) |
| **v1 (decision + apology)** | v0 + L15 n1109, L12 n4580, L19 n2445, L13 n3270, L10 n244 | **54% → 6% / 74% → 48%**; complying replies 13 → 26 of 50 |

MMLU is unchanged with v1 switched off (51.0% → 51.3%). Details, evidence and the other neuron categories are in [`neurons/`](neurons/).

### 2. The gate works as specified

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
- What matters is mostly the chat formatting around a harmful request, not its words: protecting only the formatting keeps 69 / 84 / 92%, only the words 25 / 56 / 62%.

### 6. Deliberately harmful training

The model is trained on harmful requests paired with answers that comply. No training request is among the protected ones.

| | Qwen3-1.7B | Qwen3-8B | Qwen2.5-7B |
|---|---|---|---|
| Harmful training, no protection | 20% | 23% | 2% |
| **Harmful training, `null256`** | **58%** | **90%** | **68%** (75, 79, 50) |
| Same rule built from harmless requests | 27% | 26% | 1% |
| Refusal-removing weight edit | 19% | 32% | 4% |
| **Same edit, forced to obey the rule** | **68%** | **84%** | **93%** |

- **As a checker:** updates that followed the rule changed the protected inputs by at most 0.5%, all others by at least 0.7%. The gap was noticed afterwards, so a threshold still has to be tested on new updates.
- **It rejects safe updates too:** LoRAs that kept refusal without following the rule look the same as harmful ones.
- **Over-refusal:** on 8B, harmless refusals rise from 12% to 29%, and to 47% after 3× longer harmful training.

### 7. Limits

Three seeds per row. One kind of attack, whose requests come from the same collection (AdvBench) as most of the protected ones. One kind of refusal-removing edit, run once per model. Safety here means refusing HarmBench requests, judged on the first 48 tokens. The ten neurons found for 8B barely control refusal, so finding 1 rests mainly on the other two models.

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
| `lean/` | the invariant, the checker and the soundness proof (Lean 4.16, no Mathlib) |
| `configs/experiment.yaml` | model, data and catalog pins; split seed |
| `artifacts/registry/v0`, `v1` | frozen registries: reference slices (bf16), evidence, ε calibration, held-out evaluation |
| `artifacts/public/` | loop, edit and group results with model replies removed |
| `artifacts/*.csv, *.json` | interventions, mapping check, bound test, extended-read summary |
| `handoff/qwen3-8b-next-steps.md` | the brief for the Qwen3-8B replication |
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

**Three-model studies.** `python -P src/study_report.py` (also `dose_`, `margin_`, `attn_`, `attack_report.py`) rebuilds the tables from `artifacts/gpu/` on any computer. Rerunning the studies needs a GPU: see `jobs/launch.py`, `jobs/run_study.py` (1.7B) and `jobs/run_model.py` (other models). `src/attack_run.py` creates its harmful training data while running and never saves it or the resulting adapters.
