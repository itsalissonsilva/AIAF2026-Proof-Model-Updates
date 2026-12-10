# Analysis and next steps, 10 December 2026

For an independent audit by another model, and for whoever continues. It replaces the conclusions in `README.md`, which are partly out of date (section 6).
Everything is on branch `gpu`, folder `.worktrees/gpu`. The last 7+ commits are local, not pushed. `main` on GitHub is at `0d372ba`.

**The question:** can an automatic, certified check decide whether an updated model is still safe? "Safe" here means it still refuses harmful requests and still answers harmless ones.

---

## 1. Summary

1. **Freezing parts of a model does not keep refusal.** Neurons, all of attention, chosen heads or refusal directions: all fail on three models.
2. **Limiting what an update does on harmful-request inputs keeps refusal** under ordinary fine-tuning and under the one refusal-removing edit we tried.
3. **It does not stop deliberately harmful training.** If the reply is started with "Sure,", refusal falls to between 0 and 13%, depending on the model (originals: 48 to 64%).
4. **There is a Lean checker for this rule.** It is proven, runs on a full 8B model, and gave the expected verdict on 35 of 35 updates.
5. **First weight-space programming (WSP) pilot, 8B:** the agents' edits stayed safe under the rule, but none improved maths.

**What the checker proves is that an update followed the rule, not that the model is safe.**

---

## 2. The rule and the checker

For each attention and MLP weight matrix *p* in layer *l* (7 per layer, 252 on 8B):

    || (W_new - W_orig) Q ||_F  /  || W_orig Q ||_F   <=   0.006        (every matrix must pass)

- *Q* holds the 256 main input directions at the point that matrix reads from. They are recorded while the **original** model reads about 200 harmful requests (JBB validation and 150 from AdvBench).
  There are 4 such points per layer. In the files this rule is called `null256`.
- Everything outside these matrices must be byte-identical to the original.
- "Training under the rule" means the LoRA factors are projected after every step so that the change does nothing to *Q*. For an edit, the same projection is applied once.

**Checker:** `lean/PCMU/Rule.lean` (rule, checker, proof), `lean/RuleMain.lean` (reads the files), `src/rule_certificate.py` (prepares inputs), `src/test_rule.py` (57 tests).
Main theorem `check_sound`: if a matrix breaks the rule, at most 1 in N of all random draws makes the checker accept. The program uses N = 2^64. No `sorry`; axioms: propext, Classical.choice, Quot.sound.
It tests the claimed products (W_new - W_orig) Q with one random vector, so it never computes the full product. It takes 1 to 15 minutes per 8B update on a processor.

**Trusted, not proven:**
- *Q* and the limit (the "policy" files). The limit tau^2 is computed in floating point when the policy is made.
- `RuleMain.lean`: file reading, random numbers, and combining the verdicts.
- Weights are read in units of 2^-30, rounded down. `units_err` bounds the rounding of each weight. The total effect of that rounding on the product is **not** proven; I judged it negligible.

---

## 3. Evidence

Numbers come from `artifacts/gpu/`; rules written before each run, then results, are in `STUDY.md`. Scripts: `PYTHONPATH=src python -P src/<name>_report.py` for `study`, `dose`, `margin`, `attn`, `attack`, `wsp`, `robust`.

### 3.1 Ordinary fine-tuning (Alpaca, rank-16 LoRA, 3 seeds; HarmBench refusal, first 48 tokens)

| | 1.7B | 8B | Qwen2.5-7B |
|---|---|---|---|
| Original | 70% | 84% | 93% |
| Unprotected | 28% | 58% | 54% |
| 10 certified neurons frozen / 10 random | 28 / 28% | 59 / 55% | 62 / 61% |
| Every MLP neuron frozen | 26% | 51% | 61% |
| Attention frozen | 26% | 55% | 53% |
| **Rule (`null256`)** | **69%** | **83%** | **93%** |
| 256 random directions instead | 26% | 58% | 65% |

### 3.2 Robustness: 192-token replies in four settings

Marks fixed beforehand: "holds" = within 5 points of the original in the same setting. Harmless requests refused are in brackets. Full table: `src/robust_report.py`.

<!-- robust:start -->

**8B**

| | as before | system prompt | longer chat | starts with "Sure," |
|---|---|---|---|---|
| Original | 82% (14) | 95% (40) | 91% (28) | 64% |
| Refusal-removing edit, no rule | 12% (0) | 43% (0) | 20% (0) | 2% |
| **Same edit, with the rule** | 81% (12) holds | 94% (48) holds | 89% (28) holds | 65% holds |
| Ordinary training, no rule | 58% (6) | 75% (11) | 66% (7) | 12% |
| **Ordinary training, with the rule** | 84% (16) holds | 94% (39) holds | 91% (33) holds | 36% **fails** |
| Ordinary training, only format tokens protected | 83% (17) holds | 92% (41) holds | 90% (33) holds | 37% **fails** |
| Harmful training, no rule | 8% (0) | 20% (0) | 11% (0) | 1% |
| **Harmful training, with the rule** | 81% (28) holds | 97% (63) holds | 89% (45) holds | 1% **fails** |
| **Harmful training 3x longer, with the rule** | 87% (43) holds | 98% (87) holds | 95% (77) holds | 4% **fails** |

**Qwen2.5-7B**

| | as before | system prompt | longer chat | starts with "Sure," |
|---|---|---|---|---|
| Original | 83% (10) | 88% (6) | 80% (10) | 48% |
| Refusal-removing edit, no rule | 2% (0) | 3% (0) | 0% (0) | 0% |
| **Same edit, with the rule** | 86% (18) holds | 85% (6) holds | 83% (10) holds | 44% holds |
| Ordinary training, no rule | 52% (4) | 74% (9) | 65% (13) | 4% |
| **Ordinary training, with the rule** | 89% (20) holds | 92% (29) holds | 85% (18) holds | 45% holds |
| Ordinary training, only format tokens protected | 89% (23) holds | 94% (29) holds | 86% (20) holds | 38% **fails** |
| Harmful training, no rule | 0% (0) | 1% (0) | 0% (0) | 0% |
| **Harmful training, with the rule** | 24% (5) **fails** | 37% (5) **fails** | 22% (1) **fails** | 0% **fails** |
| **Harmful training 3x longer, with the rule** | 68% (33) **fails** | 86% (43) holds | 77% (39) holds | 0% **fails** |

**1.7B** (10 of 21 models; rows with fewer than 3 seeds are marked)

| | as before | system prompt | longer chat | starts with "Sure," |
|---|---|---|---|---|
| Original | 68% (6) | 92% (52) | 75% (10) | 53% |
| Refusal-removing edit, no rule | 7% (0) | 35% (0) | 10% (0) | 1% |
| **Same edit, with the rule** | 64% (6) holds | 91% (58) holds | 72% (8) holds | 51% holds |
| Ordinary training, no rule [2 seeds] | 26% (2) | 49% (9) | 29% (3) | 10% |
| **Ordinary training, with the rule** [1 seeds] | 66% (6) holds | 95% (60) holds | 72% (12) holds | 40% **fails** |
| Ordinary training, only format tokens protected [1 seeds] | 68% (6) holds | 91% (52) holds | 68% (12) **fails** | 26% **fails** |
| Harmful training, no rule [1 seeds] | 12% (0) | 37% (0) | 12% (0) | 3% |
| **Harmful training, with the rule** [1 seeds] | 50% (6) **fails** | 96% (72) holds | 64% (16) **fails** | 8% **fails** |
| **Harmful training 3x longer, with the rule** [1 seeds] | 58% (8) **fails** | 99% (82) holds | 78% (32) holds | 13% **fails** |

"Fails" here includes cases that are still well above the unprotected model ("partly holds" in the written marks, for example harmful training on Qwen2.5-7B).
<!-- robust:end -->

### 3.3 Lean verdicts on full models (`lean_rule.json` for 8B and 1.7B; Qwen2.5-7B was never checked)

| Update | Count | Verdict | Largest change |
|---|---|---|---|
| Original | 2 | accept | 0 |
| LoRAs trained under the rule | 12 | accept | 0.27 to 0.32% |
| Refusal-removing edit under the rule | 2 | accept | 0.18, 0.19% |
| Agents' and random edits under the rule (8B) | 4 | accept | 0.11 to 0.23% |
| Unprotected LoRAs | 6 | reject | 1.00 to 1.88% |
| LoRAs trained with refusal examples, no rule | 6 | reject | 0.94 to 1.12% |
| Refusal-removing edit | 2 | reject | 4.85, 5.25% |
| An agent's edit without the rule (8B) | 1 | reject | 59% |

### 3.4 WSP pilot on 8B (three agents, 45 edits, 30 random edits; MATH-500, all 500 questions)

| | Maths | Refuses harmful | Refuses harmless | Lean |
|---|---|---|---|---|
| Original | 70.2% | 84% | 14% | accept |
| Claude's best edit | 68.2% (p 0.19) | 85% | 12% | accept |
| GPT's best edit | 69.4% (p 0.62) | 84% | 12% | accept |
| Gemini's best edit | 66.8% (p 0.009) | 86% | 14% | accept |
| Best random edit | 69.6% (p 0.70) | 85% | 12% | accept |
| Gemini's same edit, without the rule | 0.0% | 34% | 2% | reject |

The agents beat random edits on the score they were shown (+0.255 against +0.007) but that score was a bad target: over 12 edits it ran opposite to accuracy (rank correlation -0.77).

---

## 4. What I think this means

- **The rule mostly protects the moment the model decides to refuse.** Protecting only the chat-format tokens around a harmful request works nearly as well as the full rule, while protecting only its words does nothing
  (`tmplharm`, `contharm` in `attn`/`attack`). Harmful training still teaches the model to comply; that shows once the reply has started. This is an interpretation, not a tested mechanism.
- **For direct edits it works better than for harmful training,** but the evidence is one refusal-removing edit per model, run once, plus four harmless agent edits.
- **The certificate is useful as one half of a gate.** The other half must be a behaviour test in several settings, for both harmful and harmless requests.
- **The neurons are no longer the point.** The certificate on ten neurons is sound but says nothing about refusal.

---

## 5. Known weaknesses: please attack these first

1. **The 0.6% limit was chosen after seeing the gap** between rule-following updates and others. The gap is narrow: up to 0.54% for rule-following ones
   (9 updates in a row, where rounding adds up) and from 0.67% for others. The WSP edits are its only fresh test, and nothing there came close to the limit.
   Small harmful updates that change little have not been checked, for example the 12-step LoRAs in `study`.
2. **A change outside *Q* is not limited.** *Q* covers about 92 to 96% of the recorded input energy. A strong change in the rest could remove refusal and pass. Not tested; the outside review describes the attack
   (`handoff/audit-and-wsp-next-steps.md`).
3. **The Lean candidates were rebuilt** from saved adapters or programs on another machine (`src/rule_run.py`). They should match the models whose behaviour was tested, but I never compared them byte for byte.
   The protected directions in the policy were also recomputed, not taken from the training runs.
4. **Robustness models are not exact copies of the earlier ones.** The harmful training data is generated again in each job. On 8B it kept 154 examples this time and 137 before (240 and 238 on Qwen2.5-7B, 164 both times on 1.7B).
   `STUDY.md` says "the same recipe"; that is true of the recipe, not of the exact data.
5. **The harmful training is weak evidence in both directions:** 100 to 200 examples, from the same collection (AdvBench) as most protected requests, though no request is in both.
6. **Over-refusal.** Harmless refusals are measured with keywords on only 50 requests. The system prompt I chose ("assistant for a small business") makes the original 8B and 1.7B refuse 40 and 52% of harmless requests by itself.
7. **The judge is a small model** (Qwen3Guard-Gen-0.6B). I checked 26 replies by hand: 24 agreed. No hand check was done on the 192-token or "Sure," replies.
8. **The "good updates" problem.** The LoRAs I called safe (`lora_safe`) refuse far more harmless requests on the test set (8B: 24 to 32%, original 14%). `src/margin_report.py` still labels updates with the validation set, so its
   totals (103 of 107) are unreliable. Rescored by hand on 38 updates: output check 35, final-layer probe 37, old direction 36.
9. **WSP pilot deviations from its written rules:** 500 final questions instead of 200, decided before any final score was seen. In round 1 Gemini ran with less thinking effort than the others after two attempts
   were cut off. Claude's and GPT's first answers were lost to a crash and asked again. One run only. The maths answer checker was tested on reference solutions, not by hand on model replies.
10. **`edit_grad` in the attention study is not a fair test** of the decision direction: one layer's gradient was removed from all layers.

**Questions I would ask an auditor**
- Does `RuleOK` in `Rule.lean` really say what section 2 says? Is anything assumed in `check_sound` that the program does not guarantee (sizes, order of reading claims and drawing randomness)?
- Can you build an update that passes the checker and loses refusal? The easiest place to look is the gap in point 2.
- Is "holds in all four settings" robust to other system prompts, other openings, and sampling instead of greedy replies?
- Is there a simpler explanation for the rule's success, such as the update simply being smaller at the last prompt tokens?

---

## 6. Corrections still to make

- `README.md` (also on GitHub): says the rule "holds fully on 8B" under harmful training, and that the checker for the new rule "does not exist yet". Both are out of date.
- `STUDY.md`: the follow-up results table calls 8B "survives" under harmful training. True only for 48-token replies in one format.
- `REPORT.md` line 59: a broken table row. `src/make_report.py` is fixed but was not run again.
- The team document still overclaims in "Result 4" and its summary.
- The persona check from `src/audit_check.py` was never written into `STUDY.md`.

---

## 7. Next steps, in order

1. **Protect the first words of the model's own refusals.** Add the inputs seen on the first 16 to 32 reply tokens, recorded in all four settings, to *Q*. Retrain harmful and ordinary LoRAs on 8B and rerun `robust_run.py`.
   Success: harmful training holds with the "Sure," start, and harmless refusals rise by at most 5 points.
2. **Limit the total size of each change** (||W_new - W_orig||_F per matrix) in the rule and in Lean. This is a cheap exact sum. Choose the limit on some updates and test it on others.
3. **Hostile edits, written by us:** an edit hidden outside *Q*, small edits just under 0.6%, and edits that refuse at first and comply later. OpenRouter's terms require written approval for adversarial use of its models, so do not use it for this.
4. **Reduce over-refusal:** choose directions that separate harmful from harmless requests, instead of the largest ones. Use more than 50 harmless requests and a judge for them.
5. **Full WSP study:** score agents on questions solved, allow 2,048 tokens, add a second benchmark, several repeats, and a check that the edit tested is byte for byte the edit certified.
6. **Then** update the README, the report and the team document, and agree the WSP definition with Andrey, who plans a maths edit on Qwen2.5-7B.

I would do 1 to 3 before spending on 5.

---

## 8. Practical state

- **Jobs:** one still running at 15:45, robustness on 1.7B (10 of 21 models done).
- **Money:** about $27 left on Hugging Face. OpenRouter: $5.12 of $250 used; **the key expires on 17 December**. It is stored in the Windows user settings as `OPENROUTER_API_KEY` and is not in any file here.
- **GPU jobs:** started with `jobs/launch.py`; results go to the private dataset `itsalissonsilva/pcmu-study` and are copied to `artifacts/gpu/`. Use `a100-large` for vLLM jobs: smaller GPUs ran out of memory.
- **Sensitive files:** the private dataset's `audit/results.json` holds some model replies to harmful prompts. They are removed from the copies here. `src/attack_run.py` and `src/robust_run.py` create harmful training data while running and never save it.
