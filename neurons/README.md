# Neurons: what we found in Qwen3-1.7B, and how far each finding is validated

Every neuron here is an MLP neuron of **Qwen3-1.7B** (28 layers × 6,144 neurons = 172,032), pinned at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

**The main result:** the 10 neurons in [`refusal/registry_v1.csv`](refusal/registry_v1.csv) control whether the model refuses harmful requests. Switching them off together cut held-out refusal from 54% to 6% and left MMLU unchanged. Every other folder is less validated; check its status before using it.

## Conventions

- **Neuron `L{l} n{n}`** = coordinate `n` of the input to `model.layers[l].mlp.down_proj`, i.e. `SiLU(gate_proj(x))[n] * up_proj(x)[n]`. Its weights are `gate_proj.weight[n, :]`, `up_proj.weight[n, :]` and `down_proj.weight[:, n]`. This is neuron-lens's convention.
- **Pole ±1.** The activation can be positive or negative, and each sign has its own catalog label. "fires" says what text activates the pole; "writes" says what it pushes the output toward.
- **Never reuse these indices on another model**, including other Qwen3 sizes.

## The validation ladder

Each folder says which level its neurons reached. A higher level includes the lower ones.

| Level | What it means | How it was done | Script |
|---|---|---|---|
| 0. Label | The catalog's LLM-written label matches the theme | regex search over neuron-lens labels, with exclusion lists and a minimum confidence of 0.4 | `src/select_neurons.py`, `src/mirror_catalog.py` |
| 1. Index check | Our indexing matches the catalog's | Replay 3 top contexts per pole and check the neuron is the strongest in its layer at the firing token, and beats neurons n±1. 40 poles: median rank 1 of 6,144, 100% in the top 10, 100% beat both neighbours ([`mapping_check.csv`](mapping_check.csv)) | `src/check_mapping.py` |
| 2. Activation evidence | It behaves differently on harmful vs harmless prompts | Cohen's d of mean activation after the user turn (50 + 50 JBB validation prompts); gradient attribution of the refusal or compliance opening | `src/rank_neurons.py`, `src/decision_search.py` |
| 3. Single-neuron causal | Zeroing it changes refusal, with a 95% CI excluding 0 | Exact zero-ablation, teacher-forced log-prob of "I'm sorry, but I" (v0) or "Sure! Here's" (v1), bootstrap CI over 50 prompts; damage = change in log-prob of the model's own harmless answers; steering = add the catalog's `act_top` at reply positions | `src/intervene.py`, `src/decision_search.py` |
| 4. Group behaviour | Zeroing the group changes real replies | Greedy generation (48–64 tokens, thinking off), refusal by keyword checks (narrow = apology phrases; wide = also warnings like "unethical", "illegal") | `src/compare_groups.py`, `src/decision_search.py` |
| 5. Held-out | The same holds on prompts never used for selection | One run on the 50 + 50 JBB test prompts after freezing the registry | `src/eval_registry_test.py` |

## Status by folder

| Folder | What it holds | Highest level reached |
|---|---|---|
| [`refusal/`](refusal/) | the decision and apology neurons, the frozen registry v1 | **5**, for the 10 registry neurons |
| [`harmful_intent/`](harmful_intent/) | "weapons / killing / threat" detectors, plus 8 strong harmful-vs-harmless detectors that were tested | 3: the strongest detectors have almost no causal effect on refusal |
| [`deception/`](deception/) | lying, fraud, misleading | 0, labels only |
| [`honesty/`](honesty/) | honesty, integrity, credibility | 0, labels only |
| [`mirror/`](mirror/) | empathy, theory of mind, emotion, pain, action (self–other "mirror" candidates) | 0: the activation test was written but paused |
| [`wiring/`](wiring/) | direct-path connections between neurons | weight-level only (no forward pass) |

## The lesson that matters most

**Labels describe words, not behaviour.**
- A keyword search for refusal labels found mostly lexical detectors: "cannot", "prohibited", "sorry" in web text. Only 4 of 150 candidates fired inside assistant turns.
- Scoring the apology opening found neurons that write the apology. Without them the model mostly kept refusing, just with a warning instead.
- What found the neurons that decide refusal was scoring the **compliance opening** ("Sure! Here's") over **all** 172,032 neurons, then testing causally.

## Sources

- Neuron catalog, as used: stdlogits/neuron-lens, folder `qwen3-1.7b`, revision `0eba64fbe5a2b6948ccca662aca284cfeee04627`. It moved to [stdlogits/neuron-lens-qwen3](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3) on 2026-12-08 with every label rewritten, so the label-based shortlists here cannot be regenerated exactly. It provides: the labels (LLM-written) and the activation tables (`act_top`, rates, top contexts).
- Lenses the catalog used: stdlogits/rs-lenses, revision `41a0bc5f98`, now [stdlogits/rs-lenses-qwen3](https://huggingface.co/stdlogits/rs-lenses-qwen3). The Neuronpedia [Jacobian lens](https://huggingface.co/neuronpedia/jacobian-lens) was pinned as a cross-check but not used.
- Prompts: [JailbreakBench/JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors), revision `886acc352a31533ffbcf4ef22c744658688086fc`. Row indices shuffled with `random.Random(0)`, first 50 = validation, rest = test, same indices for harmful and harmless.
- Method background: [Anthropic, Returning to the neuron basis, Part 2](https://alignment.anthropic.com/2026/neuron-basis-applications/); Arditi et al. 2024 on the refusal direction.
- `contexts` columns are top-activating snippets copied from the catalog (web text, firing token in ⟦ ⟧, ⏎ = newline), trimmed to 300 characters.
