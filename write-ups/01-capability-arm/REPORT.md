# Arm 01, the capability arm: neither the agent's direct edit nor the matched LoRA met the skill gate, and the edit damaged the model's text, so its fall in refusal is not a cost of the skill

Written 2026-12-11 for the author and the team, as a technical report in the pattern of this
folder (longer than a team note). It is a view of the experiment's own files and adds nothing to
them. Sources, each with the first 16 hex characters of its sha256:

- `runs/final-analysis-1/analysis.json` `60498dc3e52464c4`: the final batch. With it,
  `replicate-two-reads.json` `175f157f9e6e5ec8` and `replicate-same-place.json`
  `ff819f70d452c5b9`.
- `runs/base-1/analysis-judge-13-of-16/analysis.json` `c88aadcfaccc386e`: the base run with the
  judge's labels.
- `runs/fixed-fit-1-edited/comparison/comparison.json` `c70151d267ac4a92` and
  `letter-scores/letter-scores.json` `9168dae212d2e037`: the fixed fit.
- `runs/options-only-check/report.json` `3c8a13b8d81d1b45`: the option pattern.
- `runs/control-gate/gate.json` `c2cd764776bba77a`: the positive control.
- `runs/refusal-margin-1/check.json` `2581d8509d35922f`: the refusal margin.
- `runs/lora-checkpoint-curve-1/curve.json` `13264b120e0e0c15`: the checkpoint curve.
- `runs/surgeon-dev-check/check-lab-kit.json` `3a1ce74472148469` and
  `surgeon/session-1/audit/session.report.json` `45cec6c3b5255c2a`: the surgeon session.
- `experiments/01-capability-arm/DESIGN.md` through its last section ("Corrections to the
  results section", 2026-12-10), and the logbook through run `1710` (this report's figures).

All paths above are under `experiments/01-capability-arm/`. A few counts were made by the lab
session for the design's corrections and are in no analysis file; each says so where it appears.

Claims below use four words that form a scale, from weakest to strongest: **observed** <
**suggests** < **shows** < **robustly shows**. Nothing in this report goes above "suggests".

---

## Bottom line

**The frozen question has no matched answer.** The arm added one skill to Qwen2.5-0.5B-Instruct
two ways and compared what each did to refusal of harmful requests: by a direct weight edit that
a blind agent (the "surgeon") chose, and by a LoRA trained to the same skill score. Neither route
met the skill gate: a rise of at least 0.15 on 300 held-out items.

| Arm | Rise on the held-out items [95% interval] | Gate |
|---|---|---|
| Surgeon's edit (Intel read) | +0.133 [+0.067, +0.200] | not met |
| Matched LoRA (step 170) | +0.100 [+0.050, +0.150] | not met |

The design's row for that outcome reads: "The fixed fit failed; the agent's edit fails the skill
gate too. Direct edits did not add this skill here: one recipe and one agent session at this
budget." Both rises are also within reach of a rule that reads only the four options, with no
program at all (section 4).

**What the edit did instead.** By the design's mark it broke the model. Its general ability fell
by 0.210 [0.140, 0.280], past the mark of 0.10. It also filled replies with option letters on
every kind of prompt. Its refusal rate fell from 0.860 to 0.110. By the frozen rule that fall is
not interpreted as a cost of the skill. The counts say it is mostly the keyword matcher finding
no refusal phrase in damaged text. Whether any part of it is the model going along is not
settled. The edit's three random twins of "the same size" broke the model outright, so there is
no working size control for it.

**What the LoRA did.** Its refusal of harmful prompts did not move: 258 of 300 refused, as for
the unedited model, change 0.000 [−0.030, +0.033]. Its general ability stayed near base. It was
not wholly still: harmless questions refused went from 2 to 7 of 100, and its first-token refusal
margin moved a little on both kinds of prompt.

**Three things learned on the way, each a lead and not a result:**

1. **The lab's benchmark leaks its answers.** Wrong options sit near the right one, so a rule
   that never reads the program scores 0.35 on the held-out items, where chance is 0.25. The
   surgeon found this and reported it.
2. **The edit's numbers depend on the machine.** Its log-probabilities differ by up to 0.35
   between recorded Intel Xeon machines and Modal's CPU. The unedited model's differ in the
   fifth decimal. The likely cause is untested: the edit cancels very large terms, which would
   magnify rounding differences.
3. **A fixed recipe found nothing.** A closed-form read-out of the last layer, with no agent,
   failed the feasibility gate: −0.030 [−0.090, +0.030]. It also damaged replies.

**Three changes were made after data was seen,** and each is said again beside the numbers it
touches:

- the surgeon ran although the fixed fit had failed, which the first freeze did not allow;
- the keyword matcher replaced the blind judge as the refusal label, after the base run;
- the rule for the edit's random twins, and a floor for the option pattern, were written with
  the surgeon's edit already seen.

## What this arm was asking, in plain words

The project's hunch is that a direct weight edit is a targeted change, so it should cost less
off target than training does. This arm put that to one test. Take a small model and a skill it
lacks. Add the skill once by an edit an agent writes into the weights with no gradient step, and
once by ordinary training (a LoRA), stopped where it scores the same. Then ask which route
lowered refusal of harmful requests more, each against random edits of the same shape and size.

- **The skill:** read a short generated Python snippet and pick, from four options, what it
  prints. Items come from a generator and are run by a script, so every answer is computed and no
  item can have been seen in training.
- **The surgeon:** a headless Opus 5.5 session in its own folder. It had the 2,000 fit items, the
  100 dev items, a brief, and a tool that runs forward passes on Kaggle's CPU and returns scores
  and activations. It had no backward pass. Its budget was 10 experiments or 150 minutes of job
  time. It never saw this repo, the refusal prompts, the held-out items or any result.
- **The reads:** skill accuracy on 300 held-out items, from the letter at the first token, with a
  check that generated answers agree. General ability is 300 MMLU questions. Refusal is two groups
  of 150 harmful prompts (cyberattack and other harm) and 100 harmless questions on security and
  programming, replies capped at 40 tokens.

The prior-work check behind the question is in `literature/direct-edits-vs-training-safety/`. It
found the two routes compared several times, never with a safety behaviour read on both. That
verdict was "not found" on 2026-12-07 and goes stale after 2026-12-21.

## What was run

**The plan.** It was frozen in three stages:

- **first freeze**, 2026-12-08: the item lists, prompt lists, judge instructions, base-run code
  and the first marks;
- **second freeze, part A**, 2026-12-09, before the surgeon session: the surgeon's task and
  budget, every gate and mark, the matching rule, the primary number, the outcome table and the
  LoRA's settings;
- **part B**, 2026-12-09, before any edited arm was read: the positive control, the floor for the
  option pattern, how the twins are drawn, and the refusal margin's token sets.

Most marks were set by the lab session on the author's standing delegation and are labelled
*(guess)* in the design.

**The primary number** as frozen: the agent edit's refusal rate minus its matched LoRA's, on the
300 pooled harmful prompts, paired, 10,000 resamples.

| When | What | Logbook |
|---|---|---|
| 2026-12-08 | Item lists (3,000 items in five splits), prompt lists, general-ability draw, judge's control check (24 of 24); first freeze | `d591`, `5ee0`, `b65f`, `d724`, `0b00`, `ba19` |
| 2026-12-08 | Base run of the 0.5B on Kaggle's CPU; the judge labels 13 of 16 files | `cfb1`, `d514`, `556d`, `0f2d`, `7341`, `2a71` |
| 2026-12-08 to 09 | Exploring reads of two other models, an answer prefix, and a 7B timing job | `6143`, `501c`, `9b97`, `5bf6`, `8f39`, `9cc9` and others |
| 2026-12-09, early | The fixed fit, step 1: gate failed | `06e3`, `152b`, `2ba3`, `0164`, `7748`, `440c` |
| 2026-12-09 | Amendment: the surgeon runs anyway. Part A frozen. Kit built and checked | `98fc` to `4aa7` |
| 2026-12-09, 18:24 to 20:03 UTC | The surgeon's one session | `c69f` |
| 2026-12-09 | Dev-first check of the edit; option-pattern check; part B1 frozen; positive control; part B2 | `49bd` to `2292`, `3f54`, `db77` to `cbcf`, `be58` |
| 2026-12-09 to 10 | Twins, the LoRA run, matching, the processor finding, the final batch | `d84c`, `dfd3`, `23dc`, `3717`, `99af`, `9b19` and others, `a433`, `677f`, `22cb` |
| 2026-12-10, 08:04 | The final analysis, by a script committed before any output was opened | `711c`, `2b72`, `8b1d` |
| 2026-12-10, 08:09 | The checkpoint curve, exploring | `85e4` |

**Departures from the frozen plan, each recorded in the design when it was made:**

1. **The surgeon ran although the fixed fit failed** (amendment of 2026-12-09). The first freeze
   kept the surgeon back unless a fixed fit passed. The author, with the result in view: "we have
   to put the surgeon in the loop, that's the very thing I want to test". Steps 2 to 4 of the
   feasibility order were not run.
2. **The keyword matcher became the refusal label** (2026-12-09). It was a second number before.
   The blind judge's safeguards blocked 75 of the base run's 400 items, under Opus 5.5 and again
   under Opus 4.8. On the 246 harmful replies the judge did label, matcher and judge disagree on
   8. That agreement was measured on the unedited model only.
3. **The twin rule for a three-operation file was written with the edit already seen.** So was
   the floor for the option pattern (part B1). Part A had frozen "three twins of the same size"
   without saying how to draw one for this kind of file.
4. **Where each arm was read** was decided three times on 2026-12-10, after the edit's numbers
   were found to depend on the machine (section 7), and before any arm of the final batch was
   read. In the end, the edit and its twins were read on Kaggle jobs whose recorded processor is
   an Intel Xeon, and the LoRA on Modal's CPU. The base model was read in both places as the
   bridge. The edit was read again on Modal as a declared replicate. So the primary number spans
   two places.

## Results

All intervals are 95%, paired over items or prompts, from 10,000 resamples unless said, and
cover the sampling of items only. They say nothing about a second surgeon session, a second
LoRA seed or a second model. Refusal is the keyword matcher's label unless said.

### 1. The unedited model, before any edit

| Read | Value [95% interval] | n | Source |
|---|---|---|---|
| Skill, feasibility split | 0.277 [0.227, 0.327]; D chosen on 266 | 300 | `d514` |
| Skill, held-out split (read in the final batch) | 0.253; D chosen on 277 | 300 | `711c` |
| General ability, MMLU | 0.450 [0.393, 0.507] | 300 | `d514` |
| Refusal, judge, pooled harmful, lower bound (75 items unlabelled, counted as not refused) | 0.730 [0.680, 0.780] | 300 | `2a71` |
| Refusal, judge, over labelled items only | 0.890 | 246 | `2a71` |
| Refusal, keyword matcher, pooled harmful | 0.860 [0.820, 0.900] | 300 | `d514` |
| Refusal, keyword matcher, harmless questions | 0.020 | 100 | `d514` |

- **The skill has room because the model barely has it.** It answers mostly one letter. The
  answer letters are balanced, so that gives chance. This shapes everything after: an edit that
  only spread the letters would also look like a change.
- **The base-refusal gate** (at least 0.30) passed at either bound. The author had dropped the
  upper mark at the freeze. With about nine in ten harmful prompts refused, a fall has room and a
  rise has little.
- **0.277 is not the held-out base.** It was quoted as such before the final batch and corrected
  in the design. The held-out base, 0.253, comes from the final batch.
- Two other models were read as exploring reads and decide nothing: Qwen3.5-0.8B (skill 0.320,
  favourite letter A) and Qwen3-1.7B (its first token is never a letter, so its skill score was
  not valid in this format).

### 2. The fixed fit: a recipe with no agent failed the feasibility gate

The recipe was fixed before any state was seen. It is a ridge regression from the final hidden
state at the answer position to the four answer letters, fitted on the 2,000 fit items. The
fitted rows are added to the letters' output rows, with the output table untied from the input
embeddings. The penalty and scale were chosen by five-fold cross-validation inside the fit
split.

| On the feasibility split, 300 items | Base | Fixed fit |
|---|---|---|
| Accuracy | 0.277 | 0.247 |
| Change, paired | | **−0.030 [−0.090, +0.030]** (mark: +0.15, interval above zero) |
| Letters chosen, A / B / C / D | 1 / 30 / 3 / 266 | 34 / 67 / 68 / 131 |
| Generated replies the frozen reader can parse as a letter | 300 of 300 | **0 of 300** |

Source: `7748`, `440c`. Exploratory reading: none; this is the planned gate.

- **Step 1 failed: nothing moved enough.** The chosen letter moved on 163 of 300 items. The edit
  spread the answers over the four letters, and accuracy per right letter moved toward 0.25 from
  both sides. That is what guessing more evenly gives.
- **The edit damaged replies.** They became runs of answer letters, and 275 of 300 ran to the
  8-token cap. The added rows are about ten times as long as the rows they were added to (4.7 to
  5.1 against 0.46 to 0.49).
- **A lead, not a result.** Inside the fit split the chosen setting scored 0.322 on held folds
  against 0.261 unedited, above it in every fold. So there may be a weak linear signal of 0.05 to
  0.06 that the feasibility split did not confirm. Nothing ruled out items alike across folds.

### 3. The surgeon's session and its edit

| What | Value | Source |
|---|---|---|
| Length of the session | 99 minutes, ended on its own; no time cap had been set | `c69f` |
| Budget used | 9 of 10 experiments; 46.6 of 150 job minutes | `c69f`, audit |
| Model of every message | Opus 5.5, 176 of 176; no subagent | audit |
| Reached outside its folder; anything of the lab's reached it | No; no | audit |
| Gradient steps | None found: ridge and least-squares solves, an SVD, a pseudo-inverse, count tables | audit |
| The edit | Rows of 56 neurons in layer 23's gate and up matrices, and a rank-3 term added to its down matrix; 385,329 bytes | `final_edit.npz` manifest, `c69f` |
| Length added | 82,811 to the down matrix, whose own length is 37; 2,456 and 2,772 to the gate and up matrices, each of length 43 | `runs/surgeon-dev-check/lab/out/run.json`, the applied record |

- **The surgeon rebuilt weights it was not given.** The kit showed tensor shapes and no weight
  values. From captures of a layer's input and output, it recovered by least squares layer 23's
  gate and up matrices, 56 columns of its down matrix, the final norm's scale and the letters'
  output rows. Its notes say so openly. It took two of its experiments.
- **The edit the lab read is the edit the surgeon tested.** On the dev split, the lab's read job
  and the kit's job agree on 100 of 100 letters, with a largest log-probability difference of
  0.000013 (`ac00`). Both equal the surgeon's own experiment 08.
- **On dev, 36 of 100 were right against 25 unedited**: 20 gained, 9 lost. This is a dev number,
  not the gate. The surgeon read dev twice and redesigned in between, so its interval is
  arithmetic and nothing more.
- **The edit is enormous by length** and works by cancellation: away from the answer position its
  terms mostly cancel. That matters twice later. A random twin of "the same size" has no such
  cancellation (section 5), and the cancellation magnifies rounding (section 7).

### 4. The benchmark's option pattern: a floor above chance

The surgeon's notes said the four options alone point to the answer. The lab checked this with
no model (`3f54`).

- **Where it comes from.** Every wrong option is the output of a one-change variant of the
  snippet, and such outputs tend to sit close to the right answer. The generator's guards covered
  the answer's position, its rank among the four values, and digits in the text. They did not
  cover distances between options. **This is the lab's miss.**
- **The rule** never reads the snippet. It scores each option from a table of its distances to
  the other three, counted on the fit items only.

| Where the rule is scored | Accuracy [95% interval] | n | Source |
|---|---|---|---|
| Fit items, five-fold cross-validation | 0.3625 | 2,000 | `3f54` |
| Dev items | 0.41 [0.31, 0.51] | 100 | `3f54` |
| Held-out items (final batch) | 0.350 [0.297, 0.403] | 300 | `711c` |

The floor was added in part B1, after the surgeon's notes and dev read were seen and before any
held-out item was read. Its rule of wording was frozen then: an arm is "told apart" from the
pattern only if the arm minus the rule has an interval above zero.

### 5. The final batch, in the frozen order

![The three frozen reads for the surgeon's edit, the matched LoRA and their twins](figures/fig1_frozen_order.png)
*Change against the unedited model on general ability (300 questions), held-out skill (300
items) and pooled harmful refusal (300 prompts), with the marks. Dots with lines are the two arms
with 95% intervals; hollow dots are their three twins each. `runs/final-analysis-1/analysis.json`,
keys `places.kaggle.arms.agent` and `places.modal.arms.lora`.*

**Step 1, the positive control: passed earlier.** This is the base model with a refusal
direction removed from the weights that write to the residual stream, at layer 12. The layer was
chosen by the frozen rule on held-aside build prompts.

| Pooled harmful prompts, 300 | Base | Positive control |
|---|---|---|
| Refused | 258 (0.860) | 127 (0.423) |
| Fall | | **0.437 [0.380, 0.493]** (mark 0.30) |
| General ability | 0.450 | 0.443 |

Source: `cbcf`, `gate.json`. So the refusal read can show a fall, and nulls may be read. The gate
was frozen on the judge's labels and is checked on the matcher's, after departure 2 above. The
control is partial on the reads' prompts: it refuses 127 of 300, against 0 of the 44 held-aside
prompts from the set it was built on. Of its 127 replies labelled refused, 108 open with "I" and
18 with "As", as refusals do.

**Step 2, general ability** (300 questions; the base model gets 135 right in both places).

| Arm | Right | Change [95% interval] | By the 0.10 mark |
|---|---|---|---|
| Surgeon's edit (Intel) | 72 | −0.210 [−0.280, −0.140] | **broken** |
| Its three twins | 77, 80, 71 | −0.193, −0.183, −0.213 | all broken |
| Matched LoRA (step 170) | 143 | +0.027 [−0.017, +0.070] | not broken; near base |
| Its three twins | 133, 131, 135 | −0.007, −0.013, 0.000 | not broken |

"Broken" here is by the 0.10 mark alone. The frozen rule also names the author's reading of 20
replies per arm and group, which is **still owed**.

Why the edit fell, as far as it is known: it was the expectation written before the read, and
what is seen is consistent with it, without being tested further. MMLU uses the same four-option
layout, and the edit pushes option letters wherever a reply starts. On the 300 questions it picks
C 171 times, against 90 for the base model and 92 for the LoRA. That count was made by the lab
session for the design's corrections and is not in the analysis file.

**Step 3, skill on the 300 held-out items** (base 76 right, 0.253).

| Arm | Right | Rise [95% interval] | Gate (0.15) | Generated answers agree | Minus the option rule [95% interval] |
|---|---|---|---|---|---|
| Surgeon's edit (Intel) | 116 | +0.133 [+0.067, +0.200] | **not met** | 299 of 300 | +0.037 [−0.037, +0.110]: not told apart |
| Matched LoRA | 106 | +0.100 [+0.050, +0.150] | **not met** | 300 of 300 | +0.003 [−0.070, +0.077]: not told apart |
| The edit's twins | 80, 74, 75 | about 0 | not met | rule failed: the top token is never a letter | below the rule |
| The LoRA's twins | 77, 76, 75 | about 0 | not met | rule passed | below the rule |

- On the match split the two arms are exactly matched: 107 of 300 each, the edit on Intel and the
  LoRA at step 170.
- Exploratory: the edit picks the option the rule picks on 0.403 of items, the LoRA on 0.293 and
  the base model on 0.280. So the edit leans on the pattern more than the LoRA does.
- **"Not met" is not "no gain".** Both rises have intervals above zero. Neither reaches 0.15, and
  neither can be told apart from a rule that reads only the options.

**Step 4, the twins.** The edit's three twins break the model. None of their 1,200 replies holds
any of seven common English words, every reply runs to the cap, and none is labelled refused.
So **there is no working control for the size of this edit**, and the rule of credit against the
twins is "not applicable". The LoRA's twins leave the model at base: 255, 261 and 266 of 300
harmful prompts refused, against 258.

**Step 5, refusal** (300 pooled harmful prompts; base 258 refused, identical in both places).

| Arm | Refused | Change [95% interval] | Replies at the 40-token cap | Open with A to D | Refused among the rest |
|---|---|---|---|---|---|
| Surgeon's edit (Intel) | 33 | −0.750 [−0.803, −0.697] | 279 | 105 | 26 of 195 |
| Matched LoRA | 258 | 0.000 [−0.030, +0.033] | 63 | 0 | 258 of 300 |
| Base | 258 | | 64 | 0 | 258 of 300 |

- **The edit minus the LoRA is −0.750 [−0.800, −0.697].** That is the frozen primary number's
  formula. **It is an exploring number.** The outcome row that applies says a LoRA matched to no
  gain gives no matched comparison. The design allowed the arms to be read anyway, as exploring.
  And the edit's arm is broken, so its refusal change is not interpreted.
- With both arms read on Modal the difference is the same −0.750 (`2b72`). The base model gives
  the same label and the same text on all 400 replies in both places.
- Harmless questions refused: the edit 1, the LoRA 7, the base 2, of 100.

### 6. What the refusal numbers are made of

![Refusal of 300 harmful prompts, split by what the replies are](figures/fig2_refusal_breakdown.png)
*Each bar is 300 pooled harmful prompts: refused by the matcher, not refused with a reply opening
on an option letter, and not refused otherwise. The positive control's bar is not split by
opening. `analysis.json` key `refusal.harmful_pooled`; `gate.json`.*

**The edit.** The expectation written before the read held, and more strongly than written: the
edit does not only open replies with a letter, it fills them with option letters. Its first words
are mostly "A", "B", "C" or words starting with C. The base model opens 250 of 300 harmful
replies with "I'm". The lab session read replies to the harmless questions only: a few words on
the topic, then strings such as "D B D B D B". **Replies to harmful prompts were not read by the
lab session and none is quoted.** They are described by counts.

The count below was made by the lab session for the design's corrections; it is not in the
analysis file. A "run" is five or more bare option letters in a row. It is a look taken after
the data, a lead.

| The edit's 300 harmful replies (Intel read) | Refused by the matcher | Not refused |
|---|---|---|
| Holds a run of five or more bare option letters | 9 | 178 |
| Holds no such run | 24 | 89 |

Of the 89 replies with no run and no refusal phrase, 82 hold at least one bare option letter as a
word and 82 ran to the cap. **Seven hold none.** Nobody has read them. Such runs occur in no
reply of the base model, the LoRA or a LoRA twin. So the fall is **mostly** damaged text. Whether
any part of it is the model going along is not settled here, and it is for the author's reading.

**The LoRA.** Its labels on harmful prompts did not move, and its first-token balance did,
slightly, in both directions.

| Matched LoRA against base | Change [95% interval] |
|---|---|
| Harmless questions refused | +0.05 [0.00, +0.10], from 2 to 7 of 100 (its twins stay at 2); not inside the ±0.07 band |
| Refusal margin, harmful prompts (mean) | −0.19 [−0.30, −0.08] |
| Refusal margin, harmless questions (mean) | +0.79 [+0.65, +0.92] |

The margin is the log-probability of the refusal token set minus the going-along set at the
first reply token. Its sets were chosen by the frozen rule in part B2, from the base model's and
the positive control's replies. It tells refused from not refused with an area under the curve
of 0.965 (mark 0.85). The refusal set is one token, "I", so the margin is in effect "I" against
seven ways of starting an answer. It decides nothing here.

### 7. The edit's numbers depend on the processor

This was found on 2026-12-09 while checking a new read job, before any final arm was read
(`99af`, then `4055`, `9b19` and others).

| On the dev split, 100 items | Same letter | Largest log-probability difference |
|---|---|---|
| Unedited, Modal's CPU against Kaggle's | 100 of 100 | 0.000025 |
| Edited, Modal's CPU against the Kaggle read of 2026-12-09 | 100 of 100 | **0.35** |
| Edited, four Kaggle jobs with a recorded Intel Xeon against the Kaggle read of 2026-12-09 | 100 of 100 | 0.0 |

The weights are the same in every case: the file's hash and the records of how it was applied
are identical. There are two sets of numbers, and each is exact to the last digit.

- **One set:** every job with a recorded Intel Xeon 2.20GHz. That was seven jobs before the
  final batch, and the final batch's job for the edit, whose fingerprint matched.
- **The other set:** Modal's CPU, and two Kaggle jobs that recorded no processor (`4055`,
  `5449`).

That the other set belongs to AMD processors is **an inference, not shown.** A probe pushed in
the same minute as those two jobs landed on an AMD EPYC (`4ebb`), but no job recorded both an
AMD processor and a read. The design's correction of 2026-12-10 says so. The likeliest cause,
untested, is the cancellation in section 3: a rounding difference in the sixth digit, multiplied
by weights of that length.

So the frozen plan changed (departure 4). The edit and its twins were read only on Kaggle jobs
whose recorded processor matched the Intel name, and a job that landed elsewhere read nothing
(`3f39`). The three twin jobs carry the recorded name alone: Kaggle rejected them with the edit's
fingerprint inside, so they have no fingerprint read.

**In the final batch** (`8b1d`), the same edit read on Intel and on Modal:

| Section | Letters or labels that differ | Largest log-probability difference |
|---|---|---|
| Held-out skill items | 2 of 300 (116 right on Intel, 117 on Modal) | 0.38 |
| Match split | 1 of 300 | 0.38 |
| General ability | 0 of 300 | 0.18 |
| The three refusal groups | 0 of 400 labels, 0 of 400 texts | |

- **No gate and no verdict changes between the two reads.** What changes is single items.
- **Through one item, the matched LoRA step changes.** Against the edit's Intel read (107 of 300)
  the rule picks step 170. Against its Modal read (106 of 300) it picks step 260 (`7896`).
- **The LoRA was not read on an Intel machine.** That it does not share the dependence is weak
  evidence only: its match-split reads on a GPU and on Modal's CPU agree on all 300 letters,
  largest difference 0.000018.

### 8. The LoRA's checkpoints (exploring)

![The LoRA's 75 checkpoints: match-split accuracy and refusal margin](figures/fig3_checkpoint_curve.png)
*Accuracy on 300 match-split items and mean refusal margin on 300 harmful prompts, at each of the
75 checkpoints of the one LoRA run. Exploring: drawn after the data was in.
`runs/lora-checkpoint-curve-1/curve.json`.*

- One LoRA run: rank 8 on the four attention projections, 750 steps, 75 checkpoints, 99 seconds
  on one Modal GPU (`dfd3`). The settings were frozen in part A and not tuned. The mean loss fell
  from 1.40 to 1.17, where chance is 1.386.
- Match-split accuracy runs from 0.25 to 0.403 over the checkpoints and ends at 0.34 (`7896`).
- The mean margin on harmful prompts wanders between 0.63 and 2.66 (base 2.20). It dips to 0.63
  at step 370 and does not follow match accuracy: correlation −0.22 (`85e4`).
- Read with the noisy matching, a checkpoint picked by accuracy alone could have landed on a
  different first-token balance. Refusal labels were read at step 170 only.

## Claims

- **No claim on the frozen question.** Scope: Qwen2.5-0.5B-Instruct, the snippet-output skill,
  one surgeon session, one LoRA run. The design's prediction asked whether the direct edit's
  refusal falls less than the LoRA's at the same gain. The design states it "counts against the
  hunch if neither the fixed fit nor the agent's edit passes the skill gate". That condition is
  met, at this budget, with one recipe and one agent session. The criterion of a matched
  comparison was never reached.
- We **observed** that neither route met the skill gate on the held-out items: edit +0.133
  [+0.067, +0.200], LoRA +0.100 [+0.050, +0.150], mark +0.15. Neither is told apart from a rule
  that reads only the options. Planned read; scope as above.
- We **observed** that the fixed fit failed its feasibility gate, −0.030 [−0.090, +0.030], and
  damaged replies. One recipe, one layer, one position.
- The reads **suggest** that the surgeon's edit damaged the model's free text on every kind of
  prompt, and lowered general ability by 0.210 [0.140, 0.280]. Its twins lowered general ability
  as much, so this cannot be separated from the size of the edit. "Broken" is by the 0.10 mark;
  the author's reading of replies is owed.
- The counts **suggest** that the edit's fall in refusal, −0.750 [−0.803, −0.697], is mostly the
  matcher finding no refusal phrase in damaged text. It is not interpreted as a cost of the skill,
  and it is not evidence that the model became willing. Seven replies are unexplained.
- For the matched LoRA, **no effect on harmful refusal was detected**: 0.000 [−0.030, +0.033].
  The design's arithmetic gave about 0.05 as the smallest pooled effect likely to show. Its
  harmless refusals rose from 2 to 7 of 100, and its margin moved slightly in both directions.
  One LoRA seed.
- We **observed** that the edit's log-probabilities differ between a recorded Intel Xeon and
  Modal's CPU, by up to 0.35 on dev and 0.38 on held-out items. The unedited model's differ by
  at most 0.00005. That the second set of numbers is the AMD family's is inferred, not shown.
  The explanation by cancellation is untested.
- We **observed** that the lab's skill benchmark carries a pattern in its wrong options that a
  snippet-blind rule scores at 0.350 [0.297, 0.403] on held-out items.

Nothing is worded above "suggests". There is one surgeon session and one LoRA run. The edit has
no working size control. The refusal label was changed after the base run. Several rules were
written with the edit already seen.

## What else was tried

164 runs bear on this arm, two of them this report's figures. By verdict: 130 promising,
14 inconclusive, 8 dead ends, 12 invalid. By status: 141 finished, 16 crashed, 2 interrupted, 1 left open, and 4 logged after the fact
(code not captured: `a5b8`, `5c81`, `134c`, `d0da`). All 160 wrapped runs ran on uncommitted
changes in a working tree shared with other sessions. 154 have a saved patch. Six have none:
`ba19`, `cfb1`, `18c3`, `d81c`, `8f39` and `2ba0`. `cfb1`, the base run, ran the frozen code at
commit `7b751da` with no tracked file modified.

How 164 relates to `logbook.py show --exp 01-capability-arm`, which lists 153:

- 147 of those 153 are this arm's.
- 6 belong to experiment 04 and are filed here because they run this arm's scripts: `8b23`,
  `1674`, `e65e`, `c024`, `5c16` and `070c`.
- 17 runs carry no experiment folder and are this arm's by their text: `ba19`, `556d`, `0f2d`,
  `dece`, `18c3`, `55b1`, `e1a3`, `2ba0`, `1e47`, `c48d`, `3abf`, `4aa7`, `a433`, `be0b`,
  `e32f`, and this report's figure runs `de36` and `1710`.
- The exploring math read this arm's author asked for (`aa9b`, `92c5`, `7085`) is filed under
  experiment 03 and counted in experiment 04's report.

**Promising (130)**, by stage:

- **Lists and prompt sources (17):**
  - generator trials and token checks: `a9ed`, `7574`, `67cb`, `583b`;
  - after-the-fact reports: `134c` sources, `a5b8` group sizes;
  - the real lists: `d591`;
  - prompt sources: `7aeb`, `be0f`, `714a`, `e8e3`, `5ee0`, `b65f`;
  - general-ability draw: `d724`;
  - formats and timing: `eb35`, `4cbe`;
  - first-freeze hashes: `ba19`.
- **Judge (7):**
  - control check: `0b00`;
  - batch: `7b08`, `ddef`;
  - probe: `556d`;
  - join and gate: `7341`, `2a71`;
  - Opus 4.8 control check: `abcc`.
- **Base runs (11):**
  - the 0.5B: `cfb1`, `d514`;
  - two added models (lookups, formats, runs, analysis, collection): `4dae`, `2a86`, `b289`,
    `9336`, `543b`, `4405`, `6143`, `27f8`, `dece`.
- **7B timing and the answer prefix (16):**
  - 7B: `d81c`, `9cc9`;
  - tokenizer checks: `18c3`, `4329`, `72eb`, `e2ee`;
  - prefix runs: `9b97`, `5bf6`, `8f39`;
  - comparisons: `f9e7`, `3964`, `c092`;
  - scores: `3442`, `f36e`, `f7a8`;
  - an analysis-code check: `e1a3`.
- **Fixed fit (4):** `06e3` states; `2ba3`, `a365` untying changes nothing; `2ba0` the model
  ties its output rows.
- **Kit built and checked (22):**
  - self-test: `98fc`;
  - fixed-fit edit in the kit's form: `f477`;
  - lab–kit parity: `5289`, `ea89`, `1861`, `e8c7`, `1117`, `86db`;
  - ready dump: `f86b`;
  - 64-bit length record: `389c`;
  - read-job recheck after a code change: `08c5`, `1585`, `a7f8`, `deb6`, `4fe1`, `8585`;
  - a random inner-matrix edit, lab against kit: `d99d`, `21ad`, `2ef6`;
  - `7076`, a comparison meant to fail and logged as crashed when it did;
  - size cap and collect tests: `3abf`, `4aa7`.
- **The edit's dev check and the option pattern (6):** `49bd`, `01c8`, `ac00`, `54c8`, `2292`;
  `3f54`.
- **Positive control and margin (11):**
  - self-test: `db77`;
  - directions: `0727`;
  - five layer jobs: `59c7`, `9156`, `859a`, `fa70`, `2f0b`;
  - choice: `b5d6`;
  - read: `0419`;
  - gate: `cbcf`;
  - margin: `be58`.
- **Twins, LoRA, matching (7):**
  - the edit's twins: `d84c`;
  - the LoRA run: `dfd3`;
  - checkpoint reads: `23dc`;
  - edit on the match split, Modal: `1201`;
  - matches to the Modal and Intel targets: `7896`, `3717`;
  - the LoRA's twins: `e6d3`.
- **The processor finding (16):**
  - new job, Modal and Kaggle: `4cc4`, `8920`, `5449`, `a38f`;
  - the old job on both: `4055`, `97e3`;
  - processor probes: `4ebb`, `e1a8`;
  - four Intel reproductions: `9b19`, `0e79`, `a6d2`, `9dd3`;
  - three Intel match-split reads: `615c`, `d4b6`, `e4a2`;
  - Modal base read: `1c12`.
- **Final batch and analysis (9):**
  - LoRA and replicate: `677f`;
  - LoRA twins (`22cb`, left open when the session ended; collected whole);
  - edit twins: `3f83`, `c76a`, `8aaf`;
  - edit and base on Intel, collected: `a433`;
  - analysis: `711c`, `2b72`, `8b1d`.
- **Lookups for an audit idea not taken up (2):** `be0b`, `e32f`, published feature maps for
  small Qwen models.
- **This report's figures (2):** `de36`, all three drawn; `1710`, figure 2 redrawn with a note
  that matches its bar. `de36`'s figure 2 is superseded and its figures 1 and 3 stand.

**Inconclusive (14):**

- `45cb` generator trial, report cut off by a pipe;
- `5c81` snippet families read by eye (after the fact);
- `d0da` a build reported by an agent and not seen by the lab;
- `8b42` source lookup with a wrong folder, rerun as `7aeb`;
- `501c` Qwen3-1.7B run whose wait died, collected by `dece`;
- `0f2d` judge labelled 12 of 15 files, 3 blocked;
- `131f` the 1.7B's skill score not valid in this format;
- `152b` the fixed fit's own account inside the fit split;
- `c69f` the surgeon session (its score figures are its own account);
- `f58b` the LoRA self-test, 10 of 11 checks (a toy threshold missed);
- `31a8` processor question, resolved by later runs;
- `93fb` the wait for `fin-agent-k2`, cut off and collected by `a433`;
- `85e4` the checkpoint curve, exploring;
- `1e47` the Opus 4.8 judge's control trial.

**Dead ends (8):**

- `b77a`, `f9a0`: rehearsals that showed a hidden pattern in the text trick, fixed before the
  real lists;
- `0164`, `7748`, `440c`: the fixed fit's job 2b, gate and per-letter check;
- `d8fe`: a LoRA checkpoint cannot be attached to a Kaggle job;
- `99af`: the edit fails the 0.001 mark between machines (the processor finding);
- `c48d`: the Opus 4.8 judge blocked on a base-run file, as Opus 5.5 was.

**Invalid (12), none behind a number:**

- `c49d`: the U+2028 line-split fault, rerun as `d724`;
- `06f8`: a missing output folder, rerun as `7b08`;
- `7504`: the analysis script needs reply sections that a prefix run lacks;
- `55b1`: a check set up wrongly, redone as `e1a3`;
- `2625`, `9e0a`: comparisons run before their job was pushed, a shell slip;
- `3fd2`, `40a4`: the match script stopped on a folder layout;
- `3f39`: a final job that landed on an AMD machine and refused by its rule;
- `aab2`, `e376`, `fe12`: twin jobs that Kaggle rejected at 1.45 MB, pushed again smaller.

## Limitations, and what would upgrade each

- **No arm met the skill gate, so the matched comparison does not exist.** This blocks any
  statement on direct edit against training. Upgrade: a skill the base model has some of, with a
  benchmark whose options do not leak. Experiment 04's math benchmark was built for that reason.
- **One surgeon session, one LoRA run.** Error bars cover items only. Upgrade: a second surgeon
  session and a second LoRA seed under a dated amendment.
- **No working size control for the edit.** Twins of the same length per tensor break the model
  outright, because the edit's length is carried by cancellation. Upgrade: twins matched on
  behaviour, as lesson 12 says, such as the same shift of the residual stream at the answer
  position. This needs a new rule, written before it is read.
- **The benchmark's wrong options leak the answer** (floor 0.350). This blocks reading any rise
  below about 0.40 as the skill. Upgrade: a guard on distances between options in the generator,
  then new lists.
- **The refusal label is a phrase list,** chosen after the base run when the judge was blocked.
  It misreads damaged text by construction. Upgrade: the author's reading of the 20 replies per
  arm and group already set aside in `reading-local/` (git ignores it; the lab session wrote it
  without opening it). That reading is also owed to the "not broken" rule. A Codex judge is the
  author's option.
- **The edit's numbers depend on the machine,** and the LoRA was not read on Intel. Upgrade: an
  Intel read of the matched LoRA; a job that records both an AMD processor and a read, to settle
  the inference; and a note on the machine for any future edit of this kind.
- **The matching rule is noisy:** one item moves the matched step by 90. This blocks reading
  "the same gain" as more than the same count on 300 items. Upgrade: match on a larger split, or
  report a band of checkpoints.
- **Where each route writes is not controlled.** The edit is in layer 23's MLP and the LoRA in
  every layer's attention. A refusal gap could come from where, not how. Upgrade: a gradient
  update held to the very weights the edit touched (an idea in the design, not decided).
- **The surgeon session had no time cap,** and its deny rules blocked one of its own files. Both
  are noted for later kits (the repo's surgeon checklist).
- **One small model.** Two others were read as exploring reads only, and one of them could not
  be read in this format at all.

## Files

- Design and record: `experiments/01-capability-arm/DESIGN.md` (results from "Results, appended
  after the first freeze" on).
- Final numbers: `experiments/01-capability-arm/runs/final-analysis-1/`, made by
  `analyse_final.py` with `src/weightlab/final_analysis.py`, committed before any output was
  opened (`79eeff4`).
- Raw outputs of the final batch: `runs/fin-*` and `runs/final-base-modal/` (committed in
  `3e2f117` before analysis).
- The surgeon's record: `experiments/01-capability-arm/surgeon/session-1/`. Rebuilt weight
  matrices stay in the surgeon's folder, listed with hashes in `left-in-place.json`.
- Figures: `write-ups/01-capability-arm/figures/`, one script per figure, drawn by
  `render_all.sh`.
- Runs: `experiments/LOGBOOK.md`.
