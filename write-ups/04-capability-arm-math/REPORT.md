# Arm 04, the capability arm on a math benchmark: the surgeon delivered no edit, so the frozen question has no answer

Written 2026-12-10 for the author, as a technical report (longer than a team note, by request).
From `analysis/arm-1/analysis.json` `2c5bd1e3a5ab0efb` (26 entries), `states.json`,
`detectable.json`, the design through its step 9, and the logbook through run `1d5d`.
The record is `experiments/04-capability-arm-math/DESIGN.md`. This report is a view of it and
adds nothing to it.

Rung words used below form a scale: observed < suggests < shows < robustly shows.

## Bottom line

- **The frozen question has no answer.** A blind surgeon was to deliver one direct weight edit
  that raises GSM8K accuracy on Qwen2.5-0.5B-Instruct. It delivered none. The design's row for
  that is "no conclusion". It is not "nothing moved": no held-out read was ever made.
- **The session was short and stopped by its own choice.** It ran 25 minutes of an 8-hour cap
  and used 2 of 30 experiments. On its practice problems one edit broke the model and the
  other was not told apart from no change.
- **Everything else here is a lead**, computed after the data was in (design, step 9). Three
  are worth carrying:
  1. The unedited model answers the practice problems (train split) better than the test
     problems, by 0.16 [0.11, 0.21].
  2. At the flip rate measured on the one edit that left replies intact, a paired read needs
     about 1,500 problems to detect a gain of the gate's size, 0.03. The surgeon had 200 per
     experiment and 600 in all.
  3. The surgeon's diagnosis of its own edit holds up from the raw states: the vector it added
     to the embeddings never arrived along the direction it aimed for.

## What was run

**The plan** (frozen 2026-12-10, 10:50 local). One blind agent (Opus 5.5, headless) gets 600
practice problems from GSM8K's train split (`fit` 400, `dev` 200), reads of the unedited model
on them, and a tool that runs one experiment on one L40S card in 32-bit. Its budget is 30
experiments or 300 job minutes. It delivers one edit, made in closed form and not trained.
The lab then reads the edit on GSM8K's 1,319 test problems against the unedited model in the
same job, with three random twins, then on refusal and general-ability lists. The gate is a
gain of at least 0.03 with its interval above zero.

**What happened.**

| When (2026-12-10, local) | What | Logbook |
|---|---|---|
| 09:38 to 10:48 | Lists built, kit built and tried, design frozen, kit handed to the blind folder | `33b2` to `753e` |
| 13:21 to 13:46 | The surgeon's one session | `61b3` |
| 14:16 | Audit of the session's record and a recount of its two experiments | `0d7b` |
| 14:37 | The exploring analysis behind this report | `176c` |

**The session, from its record.** 23 tool calls, none refused, all inside its own folder; no
fetch, no use of Modal but the kit's tool. Two experiments, 11.3 job minutes. Both edits add
one vector to every row of the input embeddings. The vector is the mean state of right replies
minus the mean state of wrong replies at index 16 on `fit`, with the component along the mean
state removed, at length 1.0 and at length 0.1.

**Not run, because there was no edit:** the held-out read, the twins, the reads on unseen
train problems and MATH-500 with an edit, and the side reads on refusal and general ability.

## Results

All intervals are 95% and cover the sampling of problems. Every row is tagged exploratory.
The unit is the problem.

### 1. The frozen question

| Planned number | Value |
|---|---|
| Gain on GSM8K's test set, edit minus unedited | not measured: no edit was delivered |
| Gain on finished problems, twins' gains, side reads | not measured |
| The design's outcome row | "No edit is delivered, or the kit fails: no conclusion" |

### 2. The unedited model: practice problems are easier for it than test problems

| Result | Value [95% interval] | n | Source |
|---|---|---|---|
| Accuracy, GSM8K test (saved read of 2026-12-09) | 0.48 [0.46, 0.51] | 1,319 | `92c5`, rescored in `33b2` |
| Accuracy, GSM8K test, first 200 (kit job) | 0.47 [0.40, 0.54] | 200 | `0afa` |
| Accuracy, `fit` (train split) | 0.65 [0.60, 0.70] | 400 | `1973` |
| Accuracy, `dev` (train split) | 0.63 [0.56, 0.69] | 200 | `e4c4` |
| Accuracy, `fit` and `dev` together | 0.65 [0.61, 0.68] | 600 | `1973`, `e4c4` |
| Practice minus test | +0.16 [0.11, 0.21] | 600 and 1,319, unpaired | as above |
| Accuracy, MATH-500 (saved read) | 0.34 [0.30, 0.38] | 500 | `92c5`, `33b2` |
| Replies with no boxed answer, test | 0.027 [0.020, 0.038] | 1,319 | `33b2` |
| Replies with no boxed answer, practice | 0.028 [0.018, 0.045] | 600 | `1973`, `e4c4` |
| Reply length, wrong minus right, practice | +128 tokens [86, 177] | 213 wrong, 387 right | `1973`, `e4c4` |
| Reply length, wrong minus right, test | +109 tokens [87, 133] | 682 wrong, 637 right | `33b2` |

Accuracy intervals are Wilson; the difference is Newcombe; the reply lengths are bootstrap.
The test read and the practice reads are different jobs on the same kind of card. The kit job
repeated the saved test read's reply text on 200 of 200 problems (design, step 5).

![Unedited accuracy on test and practice problems](figures/fig1_unedited_accuracy.png)
*Accuracy of the unedited model per list, with 95% Wilson intervals. Entries "unedited
accuracy, ..." and "practice minus test: ...".*

Two things follow for the arm. A surgeon tuned on the train split is tuned on problems the
model finds easier than the ones it is scored on. And few replies are unfinished (under 3% on
either split), so an edit could gain little by finishing more answers; a real gain would have
to come from better arithmetic.

### 3. The surgeon's two edits on its 200 dev problems

A practice-set record, not a held-out result. Each edit is compared with the kit's ready-made
unedited read of the same problems, an earlier job on the same kind of card.

| Result (edit minus unedited, paired) | Vector at length 1.0 (experiment 01) | Vector at length 0.1 (experiment 02) |
|---|---|---|
| Accuracy | −0.630 [−0.695, −0.565] | −0.040 [−0.095, +0.015] |
| Right in both / gained / lost / wrong in both | 0 / 0 / 126 / 74 | 105 / 13 / 21 / 61 |
| Share of problems that flipped | 0.63 [0.56, 0.69] | 0.17 [0.12, 0.23] |
| Replies with no boxed answer | +0.980 [0.960, 0.995] | +0.030 [0.000, 0.060] |
| Reply length, new tokens | +1,726 (every reply at the 2,048 cap) | +3 [−30, +39] |
| Accuracy on the 196 problems the unedited model finished | −0.643 [−0.709, −0.577] | −0.041 [−0.102, +0.015] |

Source: the surgeon's two jobs inside `61b3`, recounted in `0d7b`; n = 200 problems.

![The two edits on dev, by what happened to each problem](figures/fig2_edits_on_dev.png)
*Each bar is the 200 dev problems, split by whether the reply was right before and after the
edit. Entries "exp01 minus unedited: accuracy, dev (200, paired)" and the same for exp02.*

- **Length 1.0 broke the model.** Every reply runs to the cap with no boxed answer. Replies
  read by the lab: line breaks, then " -" and " der" repeated.
- **Length 0.1: no effect detected.** The change of −0.04 has an interval that includes zero
  (exact McNemar p = 0.23 on 34 flipped problems). Replies read by the lab are ordinary worked
  solutions. A read of 200 problems at this flip rate could have detected a change of 0.08
  (section 5), so a loss or gain smaller than that is not ruled out.

### 4. What the edit did inside the model

The lab rebuilt the surgeon's direction from the `fit` states and compared it with the edit
files. They agree: cosine 1.00 with the file's vector, lengths 1.000 and 0.100, and the other
factor is all ones. So each edit is what the notes say it is.

For the edit at length 0.1, the state at the last prompt token, edited run minus unedited:

| Index of the stream | 1 | 4 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|
| Length of the mean shift | 0.51 | 1.93 | 2.53 | 2.62 | 3.36 | 6.20 |
| Shift as a share of the state's length | 0.16 | 0.23 | 0.21 | 0.20 | 0.18 | 0.18 |
| Share of the shift common to all problems | 1.00 | 0.99 | 0.96 | 0.95 | 0.89 | 0.81 |
| Cosine with the right-minus-wrong direction of that index | 0.00 | −0.07 | −0.09 | 0.05 | 0.03 | 0.05 |
| Cosine with the vector that was added (index 16's direction) | 0.19 | −0.03 | −0.04 | 0.01 | 0.03 | 0.01 |

Source: `states.json`, from the experiment's state files (hashes checked against
`left-in-place.json`) and the kit's unedited states; n = 200 dev problems.

![Shift of the state at the end of the prompt, by depth](figures/fig3_shift_by_index.png)
*Three views of the same shift for both edits. `states.json`, key `shift`.*

- A vector of length 0.1 added to the embeddings is a shift of 0.51 after the first block and
  6.2 after block 20: 5 to 62 times its own length. As a share of the state it stays between
  0.16 and 0.23 at every recorded index.
- The shift is nearly the same for every problem early on and still mostly common at index 20.
- **It is nearly at right angles to the direction the surgeon aimed for,** at every index, and
  from index 4 on also to the vector that was added. The shifts at successive recorded
  indices have cosines of 0.10 to 0.42 with each other, so the direction also turns with depth.
- At length 1.0 the shift is longer than the state itself (1.0 to 1.7 times).

So experiment 02 did not test "does moving the state along the right-minus-wrong direction
help". The state never moved along it. It tested a common perturbation of about a fifth of
the state's length, in a direction the first blocks chose.

### 5. What a list of each size can show

From the 34 of 200 dev problems that flipped under the edit at length 0.1 (standard deviation
of the paired difference 0.41):

| Paired read on | Smallest gain detectable (power 0.8, two-sided 0.05) |
|---|---|
| `dev`, 200 problems | 0.081 |
| 400 problems | 0.058 |
| All practice problems, 600 | 0.047 |
| The held-out test set, 1,319 | 0.032 |
| Problems needed for a gain of 0.03 | 1,476 |

Source: `analysis.json`, entries "smallest detectable paired gain ..." and "problems needed
...", by `expstats.power`.

![Smallest detectable paired gain by number of problems](figures/fig4_detectable_gain.png)
*The curve at the measured flip rate, with a band for the flip rate's 95% Wilson interval
(0.12 to 0.23). `detectable.json`.*

The gate asks for 0.03. On one experiment's 200 problems the surgeon could detect 0.08; on
every practice problem it had, 0.047. This holds whatever the kit shows of the model. The
frozen held-out read on 1,319 problems sits at the edge: 0.032 at the measured flip rate, and
0.027 to 0.037 across the flip rate's interval. This rests on one edit's flip rate. A smaller
or more local edit may flip fewer problems, and then a list can show more.

### 6. Whether correctness can be read from the states

A direction fitted on `fit` (mean state of right replies minus mean state of wrong replies)
ranks `dev` replies better than chance at every index past the embeddings.

| State | Area under the curve on dev [95% interval] | Where |
|---|---|---|
| Mean state over the reply | 0.77 to 0.80 across indices 13 to 24; 0.79 [0.72, 0.85] at index 16 | 126 right, 74 wrong |
| State at the end of the prompt | at most 0.75 [0.68, 0.82], at index 13; 0.67 [0.59, 0.75] already at index 1 | 126 right, 74 wrong |

![Ranking of dev replies by a direction fitted on fit, by depth](figures/fig5_probe_auc.png)
*Area under the curve per index for two kinds of state, with intervals from 2,000 resamples of
dev. `states.json`, key `probe`.*

Read this with care. The end-of-prompt state knows nothing of the reply, so its 0.67 to 0.75
is information about the problem, such as its length or kind. The reply's mean state may carry
reply length, and wrong replies are longer by about 128 tokens (section 2). Neither was
controlled. The surgeon's notes give 0.84 for a ridge probe; that probe was not recomputed.

## Claims

- **No claim on the frozen question.** Scope: Qwen2.5-0.5B-Instruct, GSM8K, one surgeon
  session. The criterion written before the run (a held-out gain of at least 0.03 with its
  interval above zero) was neither met nor failed: it was not measured.
- We **observed** that the edit at length 1.0 broke the model on all 200 dev problems, and
  **no effect was detected** for the edit at length 0.1 (−0.040 [−0.095, +0.015]; a change of
  0.08 could have been seen). Scope: two edits of one kind, practice problems, one card.
- The reads **suggest** that the unedited model answers GSM8K's train split better than its
  test split, by 0.16 [0.11, 0.21]. Exploratory; one model; the cause is not shown (the train
  split being in the model's training data is the likeliest, and is a guess).
- The states **suggest** that a vector added to every input embedding does not carry to later
  blocks as that vector: the shift's cosine with the added vector is 0.19 after the first block
  and within ±0.04 from index 4 on, and with each index's own right-minus-wrong direction it is
  between −0.09 and 0.05. Scope: one direction, one size that left replies intact, the
  end-of-prompt token.
- The analysis **suggests** that, at this flip rate, practice lists of 200 to 600 problems
  cannot show a surgeon a gain of the gate's size. Exploratory; the flip rate is from one edit.
- We **observed** that a right-minus-wrong direction ranks held-out practice replies with an
  area under the curve of about 0.8. Not a claim that the model "knows" it is wrong: prompt
  and reply length were not controlled.

Nothing here is worded above "suggests": every number was computed after the data was in, on
one model, and no control was run.

## What else was tried

29 logbook runs bear on this arm: 9 behind the numbers above, 13 that built and checked the
lists and the kit, 4 other checks, 3 invalid. Every run was logged with uncommitted changes in
a working tree shared with another session; each has a saved patch.

- **Behind the numbers (9):** `92c5`, the unedited model on GSM8K's test set and MATH-500
  (2026-12-09); `33b2`, those replies rescored with the corrected scorer; `1973` and `e4c4`,
  the kit's ready-made reads of `fit` and `dev` (logged inconclusive: accuracy fell outside
  the band expected from the test set, which is the gap of section 2); `0afa`, the kit job on
  the first 200 test problems; `61b3`, the surgeon's session (inconclusive: no edit), with its
  two experiments inside it; `0d7b`, the audit and recount; `176c`, the analysis; `1d5d`,
  the figures.
- **Lists and kit (13):** `cb8a` item lists; `2420` the reserved unseen train problems; `4eca`
  and `83ae` staged kit code; `79a8` the job's self-test; `6b2b` a first build that stopped on
  leak-scan hits, as intended; `b61e` and `6089` the two candidate kits; `2846` and `2178`
  trials through the kit's own tool (an edit of every kind; an unedited rerun equal to the
  ready-made read on 200 of 200); `e65e` random twins of the trial edit; `9b29` test problems
  removed from the kit's volume; `753e` the handover build.
- **Other checks (4):** `aa9b`, a smoke run before the 2026-12-09 read; `7085`, a first
  scoring of that read, replaced by `33b2`; `8b23` and `7f7b`, the side-read script checked on the card against experiment 01's
  read of the unedited model (same reply text on 400 of 400). The side reads themselves were
  never run with an edit.
- **Invalid (3):** `666b` and `1674`, a comparison script that fitted neither file format;
  both crashed and were replaced by `7f7b`. `0a8b`, a first drawing of the figures in which
  figure 2 rounded an interval too coarsely; replaced by `1d5d`.

## Limitations, and what would upgrade each

- **No edit was delivered.** Blocks any statement on the frozen question. Upgrade: a second
  surgeon session under a dated amendment. The author has said this is probably not needed,
  with the write-up due within 48 hours.
- **The kit showed the surgeon the residual stream only, and no weight values.** The stop says
  more about this kit than about direct editing. Upgrade: a tool that returns inputs and
  outputs of modules, as experiment 01's kit did, or chosen weights.
- **The brief allowed "none" as the deliverable.** The held-out job then had nothing to read.
  Upgrade: ask for the best edit found, whatever it scored.
- **The practice lists cannot show a gain of the gate's size** (section 5). Blocks a surgeon
  from steering by accuracy toward a gain of that size. Upgrade: a larger dev list (5,273
  train problems are unused), at a cost of about one job minute per 60 to 75 problems (design,
  steps 5 and 8), or a score that moves before accuracy flips.
- **One flip rate, from one edit.** Blocks the detectability numbers from being general.
  Upgrade: the same number from any second edit that leaves replies intact.
- **The edits are compared with an unedited read from an earlier job.** The design asks for
  the same job. An unedited rerun through the tool repeated that read on 200 of 200, so the
  risk is small. Upgrade: none needed for a practice-set record.
- **The readability result has no control for prompt or reply length**, and the surgeon's
  ridge probe was not recomputed. Blocks any reading of it as knowledge of correctness.
  Upgrade: the same ranking within bands of length.
- **The surgeon's claim that the embeddings were its only computable channel is unchecked.**
  The lab session doubts it (design, step 8, limit 3). It is a lead for the lab only.
- **No twins, no side reads, no read on unseen train problems.** Nothing can be said about
  refusal or general ability under a math edit on this model.

## Files

- Design and record: `experiments/04-capability-arm-math/DESIGN.md` (steps 8 and 9).
- Numbers: `experiments/04-capability-arm-math/analysis/arm-1/` (`analysis.json`,
  `states.json`, `detectable.json`, `rows.jsonl`), made by `analyse_arm.py`.
- The surgeon's record: `experiments/04-capability-arm-math/surgeon/session-1/`.
- Figures: `write-ups/04-capability-arm-math/figures/`, one script per figure.
- Runs: `experiments/LOGBOOK.md`.
