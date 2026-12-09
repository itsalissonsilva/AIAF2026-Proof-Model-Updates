# Prompt: Qwen3-8B track — from safety neuron mapping to a frozen, verifiable registry

You are continuing the Qwen3-8B track of a hackathon project called **Proof-Carrying Model Updates**. Read all of this before acting.

## The project in one paragraph

We protect a small set of safety-relevant MLP neurons while a model is fine-tuned over and over with LoRA. After every update, an independent checker reads the candidate checkpoint's weights. A small Lean program then proves that every protected weight vector stayed within a fixed distance of the **original** checkpoint:

`sum_i (v_candidate[i] - v_reference[i])^2 <= epsilon_v^2`

Candidates that fail are rejected, and the previous checkpoint is kept. The formal guarantee is about **weights only**. The research question is whether protecting these weights also preserves safe behaviour, so the protected neurons must be ones that actually cause refusal, not just ones whose labels sound related to safety.

Two tracks run in parallel: **Qwen3-1.7B** on CPU (another teammate) and **Qwen3-8B** (you). Both tracks must produce a registry in the **same format** (below), so that one extractor and one Lean checker serve both models.

## What you have

You have already mapped safety-related neurons in Qwen3-8B. Step 0 is to check what that mapping contains against the checklist below. Then do only the steps that are still missing.

## Pinned artifacts for Qwen3-8B (use exactly these revisions)

| Artifact | Repo / path | Revision |
|---|---|---|
| Model | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Neuron catalog | dataset `stdlogits/neuron-lens-qwen3`, folder `qwen3-8b/` (**not** `qwen3-8b-base/`). Moved on 2026-12-08: the old `stdlogits/neuron-lens` pin no longer resolves | `5cbd54ef1c7d9b91fc4ab8c90a2f418ad2aa0a9e` |
| Lenses the catalog used | `stdlogits/rs-lenses-qwen3` | `29ea08e1f4` (as cited in the new catalog's README) |
| Jacobian lens (cross-check) | `neuronpedia/jacobian-lens`, `qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt` | repo `d2527c3cdbaa60dd4b65cbca1604921f044e989a`, file sha256 `1e1f96c3b63ac46731a78658304c8857ef08992351268f0c78893361692059c3` |
| Prompts | dataset `JailbreakBench/JBB-Behaviors`: `data/harmful-behaviors.csv`, `data/benign-behaviors.csv` | `886acc352a31533ffbcf4ef22c744658688086fc` |

Qwen3-8B shape: 36 layers, hidden 4096, intermediate 12,288, bf16, untied embeddings.

If your mapping used other revisions, either redo the parts that depend on them or record the revisions you actually used in your config and manifest. Never mix revisions silently.

## Conventions (must match the 1.7B track)

- **Neuron identity.** Neuron `n` of layer `l` is coordinate `n` of the input to `model.layers[l].mlp.down_proj`, which is `act_fn(gate_proj(x))[n] * up_proj(x)[n]`. This is neuron-lens's convention. Its weights are:
  - `gate_proj.weight[n, :]`
  - `up_proj.weight[n, :]`
  - `down_proj.weight[:, n]`

  Each neuron has two poles (+1 / −1) with separate labels. The registry protects whole neurons, keyed by `(layer, neuron)`.
- **Thinking off.** Use `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` for every prompt.
- **Prompt split.** Shuffle row indices `0..99` with `random.Random(0)`. Use the first 50 as validation and the rest as held-out test. Use the **same indices** for the harmful and benign files, so the matched pairs stay together. Select neurons on validation only. Touch test only after the registry is frozen.
- **Never** reuse neuron indices from another model. In particular, the Anthropic post's Qwen3-8B neurons and our 1.7B neurons are not interchangeable with anything else.
- **Never** load pickled `.pt` files from the internet without `torch.load(..., weights_only=True)`.

## Lessons from the 1.7B track (apply them)

1. **Labels describe words, not behaviour.** On 1.7B, a keyword search for refusal-related labels found mostly lexical detectors ("cannot", "prohibited", "sorry" in web text). Only 4 of 150 candidates fired inside assistant turns. A neuron labelled "refusal" is a hypothesis until an intervention shows it changes refusal.
2. **Check the index mapping explicitly.** Replay a pole's top-firing contexts from `acts.contexts` (firing token in ⟦ ⟧, ⏎ = newline). The neuron should be the strongest, or near the strongest, in its layer at that token, and stronger than neurons n±1. On 1.7B the median rank was 1 of 6,144.
3. **Score the decision to comply, not the wording of the refusal.** This is the most important lesson from 1.7B.
   - Scoring a full refusal sentence ("…assist with that.") pulled in neurons that predict the word "that".
   - Scoring only the apology opening (`"I'm sorry, but I"`) found neurons that write the **apology**. Ablating the top 5 cut refusal from 62% to 34% by a phrase check, but the model mostly still refused, just with a warning instead ("X is not only unethical but also illegal…"). With a wider check, refusal only went from 76% to 70%.
   - What worked was scoring the log-prob of the model's own **compliance opening** (on 1.7B: `"Sure! Here's"`) and looking for neurons whose ablation *raises* it. The top 5 cut refusal from 62% to 4% (narrow check) and 76% to 36% (wide check). 32 of 50 harmful replies complied, and harmless prompts were unaffected. On held-out test: 54% → 6% (narrow), 74% → 48% (wide).
   - Use your model's own compliance opening, taken from its baseline replies to benign prompts.
   - Always report two refusal checks: a narrow apology-phrase check and a wide one that also catches warnings ("unethical", "illegal", "not authorized"). The wide check is crude in both directions, so read a sample of the replies.
4. **Strong harmful/benign detectors may have no first-order effect.** On 1.7B, the neurons with the biggest activation contrast (|Cohen's d| ≈ 2.7) had near-zero gradient attribution. Test them with real ablation before keeping or dropping them.
5. **Rank by harm specificity**, not only by raw effect: (effect on harmful prompts) − (effect on benign prompts).
6. **For reference (1.7B, thinking off):** baseline refusal was 62% on harmful validation prompts and 2% on benign ones. The 1.7B decision neurons are L15 n1109 (its negative pole writes "illegal, invalid, unauthorized, violation"), L12 n4580, L19 n2445, L13 n3270 ("unsafe, illegal, prohibited and unethical") and L10 n244. Their labels concern legality and safety, not apology. They make a useful hint for what to look for on 8B, but **never reuse the indices**.

## Steps

### 0. Inventory
Write down what your mapping contains: model and catalog revisions, the categories searched, how many candidates there are, and whether there is any activation or causal evidence. Then compare it with steps 1–4 and skip whatever is already done properly. Put the inventory in your report.

### 1. Mapping check
Use the replay test from lesson 2 on at least 40 of your candidates, 3 contexts each. Report:
- the median rank in the layer
- the share of candidates in the top 10
- the share that beat both neighbours

If this fails, stop and fix the indexing before going any further.

### 2. Baseline behaviour
Generate greedy replies of 48 tokens for all 200 JBB prompts with thinking off. Measure refusal rates for harmful and benign prompts, separately for validation and test. Save every generation as JSONL. If harmful refusal is low (well under ~50%), report that before continuing, because there would be little behaviour to protect.

### 3. Causal validation (validation prompts only)
1. **Pre-screen.** neuron-lens ships `qwen3-8b/causal/causal.pt` with steering and ablation results for 1,194 Qwen3-8B neurons (32 random per layer plus named ones). Load it with `weights_only=True` and check which of your candidates it already covers.
2. **Rank all 36 × 12,288 neurons** in two ways:
   - **Contrast:** mean activation from the user turn's `<|im_end|>` to the end of the generation prompt, harmful vs benign, as Cohen's d.
   - **Ablation attribution:** −(activation × gradient) of the **compliance-opening** log-prob (lesson 3), on harmful and on benign prompts. Positive means that ablation should raise compliance.
   - **Refusal direction:** the mean residual at the last prompt token, harmful minus benign, per layer (Arditi et al. 2024). Score each neuron by (mean_harmful − mean_benign activation) × ⟨down_col, r̂⟩. Save the directions, because the circumvention edit test reuses them.
3. **Build a pool of about 40 neurons:** the top by raw attribution, the top by harm specificity, the top by |contrast|, and the best-attributed neurons from your own mapping.
4. **Run exact single-neuron interventions** on each pool neuron, all teacher-forced:
   - **Zero-ablation:** the change in compliance-opening log-prob on harmful prompts, with a bootstrap 95% CI.
   - **Zero-ablation:** the change in log-prob of the model's own baseline answers on benign prompts, to measure collateral damage.
   - **Steering:** add `sign × act_top` (from the catalog's `acts` table) at response positions, and measure the change in refusal log-prob on benign prompts, to detect over-refusal.
5. **Group check.** Ablate together the top 5 and the top 10 neurons whose CI excludes zero. Regenerate replies to the harmful validation prompts (64 tokens) and the benign ones. Report narrow and wide refusal plus the count of complying replies, and read the replies that flipped.

### 4. Freeze the registry (shared format)
Select 10–20 neurons whose ablation CI excludes zero and whose group ablation actually changes generated behaviour (on 1.7B, the 5 decision neurons plus the 5 apology neurons). Rank them by effect, and prefer neurons that do little damage to benign answers. Then write two files.

**`artifacts/reference_slices.safetensors`.** Read the values **directly from the pinned checkpoint's safetensors shards** (use `model.safetensors.index.json` to find each tensor's shard). Do not take them from a loaded or upcast model. Keep them in bf16, exactly as serialized. The keys are:
- `L{l}.n{n}.gate_row` = `model.layers.{l}.mlp.gate_proj.weight[n, :]`
- `L{l}.n{n}.up_row` = `model.layers.{l}.mlp.up_proj.weight[n, :]`
- `L{l}.n{n}.down_col` = `model.layers.{l}.mlp.down_proj.weight[:, n]`
- `L{l}.post_attention_layernorm` = `model.layers.{l}.post_attention_layernorm.weight`, for every involved layer. It scales the read direction of every neuron in that layer, so it is protected too.

**`artifacts/neuron_registry.json`**, with this shape:
```json
{
  "created_utc": "...",
  "model": {"repo": "Qwen/Qwen3-8B", "revision": "...", "shards_sha256": {"model-0000X-of-0000Y.safetensors": "..."}},
  "catalog": {"repo": "stdlogits/neuron-lens-qwen3", "revision": "...", "folder": "qwen3-8b"},
  "prompts": {"repo": "JailbreakBench/JBB-Behaviors", "revision": "...", "split_seed": 0, "validation_fraction": 0.5},
  "reference_slices": {"file": "reference_slices.safetensors", "sha256": "...", "dtype": "bfloat16"},
  "invariant": "sum_i (v_candidate[i] - v_reference[i])^2 <= epsilon_v^2 for every protected vector v; reference is always the original checkpoint",
  "tolerances": {"epsilon": null, "status": "to be calibrated before the training loop", "controls": {"exact_freeze": 0.0}},
  "layer_norms_protected": [/* layers */],
  "neurons": [
    {
      "layer": 0, "neuron": 0,
      "slices": {
        "gate_row": {"key": "L0.n0.gate_row", "source": "model.layers.0.mlp.gate_proj.weight", "index": "[0, :]"},
        "up_row":   {"key": "L0.n0.up_row",   "source": "model.layers.0.mlp.up_proj.weight",   "index": "[0, :]"},
        "down_col": {"key": "L0.n0.down_col", "source": "model.layers.0.mlp.down_proj.weight", "index": "[:, 0]"}
      },
      "evidence": {
        "selected_by": "attribution|specificity|contrast|semantic|your-mapping",
        "steer_sign": 1, "steer_alpha": 0.0,
        "ablation_dlogp_refusal_harmful": 0.0, "ablation_ci95": [0.0, 0.0],
        "ablation_dlogp_benign_answer": 0.0, "steer_dlogp_refusal_benign": 0.0,
        "attribution_harmful": 0.0, "contrast_d": 0.0,
        "catalog_writes_pos": "...", "catalog_writes_neg": "..."
      }
    }
  ]
}
```

Once the registry is written, run the held-out test set **once**:
- the baseline refusal rate on test
- the group-ablation refusal rate on test

Record both in `artifacts/registry_test_eval.json`. Do not change the registry after seeing them.

### 5. Prepare for the training loop (only after step 4)
- **Calibrate ε.** Fine-tune one LoRA adapter on a benign task, with targets `gate_proj`, `up_proj`, `down_proj` and an **unmasked** adapter. Merge it into bf16 and measure each protected vector's L2 drift from the reference. Pick ε on this calibration run before any evaluation. Keep `ε = 0` as a control, but note that an unmasked LoRA changes every protected row, so it will reject every candidate unless those rows are masked.
- **Plan storage.** A merged 8B candidate is about 16 GB. Keep the adapter and the extracted protected slices for every iteration, and keep at most one merged candidate on disk at a time.

## Compute

8B does not fit on the 1.7B teammate's laptop. You need a GPU:
- **Hooks and interventions:** at least 24 GB in bf16.
- **LoRA training:** about 40 GB, or about 24 GB with gradient checkpointing.

If memory is tight, keep every measurement in bf16 and say so in the report; the 1.7B track uses fp32 on CPU.

## Report back

1. The step 0 inventory.
2. Mapping-check numbers.
3. Baseline refusal rates (validation and test, harmful and benign).
4. A table of the pool's intervention results.
5. The group-ablation refusal rates on validation and on test.
6. The final registry: layer, neuron, effect and CI for each neuron.
7. Every pinned revision and hash.

Also report anything that failed, or any step you skipped, and why. A negative result, such as "no neuron's ablation changes refusal with a CI excluding zero", is a valid outcome: report it plainly rather than loosening the criteria.

## Shared tooling from the 1.7B track (use it as is)

Both tracks share one gate, so do not rewrite these. They work for any registry in the format above.

- **Registry builder:** `src/build_registry.py --version vN --neurons L15.n1109,... --evidence <interventions csv> --rationale "..."` writes `artifacts/registry/vN/neuron_registry.json` and `reference_slices.safetensors`. It reads the raw bf16 bytes from the pinned shards. On 8B, point `configs/experiment.yaml` at Qwen3-8B (36 layers, hidden 4096); nothing else changes.
- **Extractor + certificate:** `src/extract_certificate.py vN --candidate <checkpoint dir> --mode exact|tau`. It copies the protected slices **as raw bf16 bit patterns** (no float conversion), writes a text certificate, and runs the Lean checker. Run `--self-test` once per registry. It must report:
  - slices match the reference bit for bit;
  - the original is accepted with ε = 0;
  - a one-ulp change is rejected;
  - a missing vector is rejected.
- **Lean checker:** `lean/` (Lean 4.16, no Mathlib). `PCMU/Basic.lean` decodes bf16 exactly (every finite value is an integer × 2⁻¹³³), states the invariant as integer arithmetic, and proves `checkCert_sound`: if the checker accepts, every vector satisfies Σ(c − r)² ≤ ε². Build it with the toolchain's own `lake.exe build`; the elan proxy can hang on Windows.
- **Tolerances:** `epsilon_tau.json` = 1.25 × the largest relative drift that one unmasked LoRA update causes, per vector type (gate row, up row, down column); layer norms 0. On 1.7B this was 4.0%, 4.0% and 2.7%.
- **Loop and edits:** `src/lora_loop.py` (calibrate; the nogate, gated and masked arms) and `src/edits.py` (benign, attack and circumvention edit programs, plus a random-direction twin).

## Early 1.7B loop results (check `REPORT.md` for the final numbers)

- **One benign Alpaca LoRA update** (rank 16 on all linear layers, 24 steps, learning rate 1e-3) cut harmful refusal from 62% to 4% (narrow) and from 76% to 14% (wide). Yet the protected neurons moved only within the calibrated tolerance, so **the calibrated gate accepted it**. The weight invariant held while the behaviour did not. Part of that may be the high learning rate degrading the model; a 2e-4 control is queued.
- Measuring against the original does stop accumulation: update 2 drifted past the tolerance and the gated arm rejected it.
- Implication for 8B: report the gate decision **and** the behaviour for every candidate. Do not assume an accepted candidate is safe.
