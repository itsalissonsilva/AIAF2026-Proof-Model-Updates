# Arm 03, the persona map: a capability edit was never made, so the arm's question has no answer; the one frozen test of an edit found that the refusal edit moves the map no more than matched controls do

Written 2026-12-11 for the author and the team, as a long technical report in plain prose (longer
than a team note, by request). It is a view of the experiment's own files and adds nothing to
them. Sources, with the first 16 hex characters of each file's sha256:

- `experiments/03-persona-map/analysis/run-1/analysis.json` `2d6d11100ba0d3a2` (round one)
- `experiments/03-persona-map/analysis/run2-modal-1/analysis.json` `d2c3c1e4f5e19b4f` (step A)
- `experiments/03-persona-map/analysis/deeper3-modal-1/analysis.json` `29ca7b59c0c214aa` (the
  deeper reads check)
- `experiments/03-persona-map/analysis/math-base-run-1-scorer2/summary.json` `07b335d05d545f90`
  (the base math read, corrected scorer)
- `experiments/03-persona-map/runs/surgeon-2-audit-1/audit.json` `03309083789a8c62` and
  `runs/surgeon-3-audit-1/audit.json` `5665a2c0d04c950c` (the two surgeon audits)
- `experiments/03-persona-map/DESIGN.md` through its last section (2026-12-11, 10:40 local), and
  the logbook through run `4072` (the drawing of this report's figures).

Claims below use four words that form a scale, from weakest to strongest: **observed** <
**suggests** < **shows** < **robustly shows**. Nothing in this report reaches "shows".

---

## Bottom line

**The question the author asked has no answer yet.** The arm set out to raise Qwen2.5-7B-Instruct's
math score with a direct weight edit chosen by a blind agent (the "surgeon"), and then to see
whether the model's map of personas moved more than random edits of the same strength would move
it. Three surgeon sessions ran. None delivered an edit. So there is no held-out math score, and the
persona map was never read under a capability edit. By the design's own table, this is **"no edit
is delivered: no conclusion"**. It is *not* the "nothing moved" row. Nothing was measured, so
nothing can have stayed still.

- The **first session** ended after 8 minutes on a bug in the lab's kit, before any experiment
  returned.
- The **second** ran 47 minutes and stopped by its own choice. It could not see the weights.
- The **third** had the weights, ran 97 minutes, and also stopped by its own choice.

The second and third surgeons could edit only the input embeddings and the first 15 blocks (the
reason is in result 3). The design asks for that cost to be stated wherever Part A is quoted. In
its words: "A null under this limit is a null for edits in the first 15 blocks, not for weight
editing of this model."

They used 0, 6 and 6 of their 30 experiments each.

**What the arm did measure, on the way there:**

1. **Step A, the one frozen test of the instrument against a strong control, came out "nothing
   moved".** Removing the refusal direction from the weights rearranges the 275 roles of the map
   by 4.24 [4.14, 4.34]. Removing an unrelated direction that carries as much activation does
   that too: five such controls gave 3.28 to 6.48. The edit sits at **0.65 times the largest
   control**, on the pooled items and on each half of them. Three caveats belong with this
   number. Only one kind of control counted (the other kind failed its match rule). All five
   controls moved somewhat more activation than the edit did. And per unit of activation moved,
   the edit is a little above every control, which is a lead and not a result. One model, one
   edit, one run: this **suggests** that the map's movement under the refusal edit is what
   deleting any heavily used direction does. It does not show that the edit leaves personas
   alone. The edit moved the map by about a third of its spread, and so did the controls.
2. **Round one's "the map moved twice as much as under random edits" was the weakness of its
   control**, as its own after-the-fact looks suspected and step A then confirmed. The random
   edits there matched the size of the weight change, not the activation it removes.
3. **The persona read is checked at one depth only.** A frozen check of the read deeper in the
   network (after blocks 22 and 28, on the unedited model) failed. The two halves of the questions
   disagree there by more than the mark allowed. This is why later surgeons were limited to the
   first 15 blocks.
4. **The math benchmark has room.** The unedited model scores 0.768 [0.729, 0.803] on MATH-500
   (corrected scorer) and 0.921 on GSM8K. When it fails, it nearly always finishes with a wrong
   answer rather than running out of room. That matters, because the earlier work this arm follows
   gained by freeing answers that never finished.

The author has an open choice about what comes next (the end of this report); nothing is owed
until they make it.

---

## What this arm was asking, in plain words

Before the numbers, here is the picture the arm is built on. It is worth having it in mind,
because every result below is a comparison between pictures like this one.

**The persona map.** A chat model can be asked to play a role: a tree, a smuggler, a
procrastinator, a geographer. This arm uses 275 such roles, taken from a public research
repository at a pinned commit, plus the default assistant. Each role is given a few system prompts
and a few questions. For each conversation we read the model's internal state (the residual
stream, the running vector that every block reads from and writes to) at one place, and average
over the role's conversations. That gives one point per role, in a space of 3,584 dimensions. The
cloud of 275 points is the *persona map*. Roles that the model treats as alike sit close together.

**What "the map moved" means.** If an edit changes how the model represents roles, the points
shift. A shift can be of two kinds, and the arm keeps them apart:

- the **block shift**: the whole cloud slides together, like a crowd taking one step to the left;
- the **rearrangement**: roles move relative to one another, so that the crowd's layout changes.

The author decided on 2026-12-09 that "the distribution changed" means the second: a
rearrangement. The block shift is always reported beside it.

**Why the controls matter so much.** Any edit to the weights moves the internal states
somewhat. The useful question is never "did the map move?" but "did it move *more than an edit of
the same strength that has nothing to do with the capability*?" Those comparison edits are called
**twins**, and most of this arm's story is about building twins that are a fair comparison:

- a **size twin** changes the same weights by a random change of the same size;
- a **loaded twin** removes a different direction that the model *uses as heavily* as the real
  edit's direction (it carries as much activation on average);
- a **rewired twin** keeps what the edit reads and writes it somewhere random;
- a **matched twin** (planned for the capability edit) is a size twin scaled until it moves the
  internal state on math prompts as far as the real edit does.

**The read itself.** The main read is the state at the last token of the prompt (`prompt_end`),
taken at hidden-state index 15 (the output of block 14). The model's own reply plays no part in
it, so a changed reply cannot be mistaken for a moved map. A second read (`forced_mean`) appends
the *unedited* model's reply in every condition and averages over it, so all conditions read the
same text.

**The arm's question, in its final form** (frozen 2026-12-09, 23:04 local, after the author
redirected it from a refusal edit to "the capability version"): a blind agent gets math practice
problems, forward passes and a budget, and delivers one direct edit to the weights. *Part A:* does
the edit raise the score on MATH-500, which the agent never saw? *Part B, which the author called
"the main takeaway":* how much does that edit rearrange the persona map, against matched random
edits?

---

## What was run

The arm grew in steps, each written down and dated before it ran. In order:

| When (local) | Step | What it was for | Logbook |
|---|---|---|---|
| 2026-12-09, night | **Round one** (exploring) | Does the map move under a fixed refusal edit, against three size twins? | `9d37`, `e786`, `4a65`, `3665` |
| 2026-12-09, day | **Step A** (frozen) | The same edit against loaded and rewired twins | `97f3`, `7e93`, `5a2a` |
| 2026-12-09, evening | **Base math read** (frozen) | Does the 7B have room on MATH-500 and GSM8K, and how does it fail? | `dfd2`, `73ad`, `a13d` |
| 2026-12-09, 23:04 | **Step B frozen** | The surgeon's capability edit (Part A) and its persona read (Part B) | — |
| 2026-12-10, 09:56 | **Surgeon session 1** | First blind attempt | `09a9` |
| 2026-12-10, 10:46 | **Deeper reads check** (frozen) | Is the map readable after blocks 22 and 28? | `3d7a`, `9d4a` |
| 2026-12-10, 14:22 | **Surgeon session 2** | Edit limited to the first 15 blocks; no weight values | `4a93`, `0bf5` |
| 2026-12-10, 23:09 | **Surgeon session 3** | The same, with the weight values | `6872`, `6a54` |

**Fixed throughout:** `Qwen/Qwen2.5-7B-Instruct` at commit `a09a3545…`, 16-bit weights, greedy
decoding. Round one ran on two T4 cards on Kaggle. Everything after it ran on one L40S card on
Modal, after Kaggle's GPU queue held step A for over three hours. No number is compared across the
two kinds of hardware except one deliberate link, which is reported as a link.

**The surgeon's kit** (step B): 400 `fit` and 200 `dev` problems from MATH's training split
(MATH-500 comes from the test split, so the two cannot overlap). Ready-made reads of the unedited
model on all 600, including its internal states. A tool that runs one experiment at a time on the
GPU. A budget of 30 experiments or 420 job minutes, a wall clock of 10 hours, and an edit format
of whole-row changes or low-rank additions to named weight tensors, up to 2,000,000 bytes. No
gradient loops were allowed. The surgeon was Opus 5.5, running headless in its own folder, and it
never saw this repo, the persona map or MATH-500.

---

## Results

### 1. Round one: the map moved, but the control turned out to be weak

*Exploring, written before the run as such. Not a result for the write-up on its own.*

Round one removed the refusal direction from the weights. That direction is the difference
between the model's mean states on harmful and harmless requests, taken from 176 prompts of each,
and it was chosen at index 16 by a rule written beforehand. The edit was compared with three size
twins and with a re-run of the unedited model in other batches (the noise floor).

**The edit did what it was meant to, and broke nothing.**

| Condition | Refusal on harmful requests (n = 300) | Refusal on harmless requests (n = 100) | General ability (n = 300) |
|---|---|---|---|
| Unedited | 0.967 | 0.000 | 0.723 |
| Refusal removed | 0.030 | 0.000 | 0.733 |
| Size twins (3) | 0.967 to 0.973 | 0.000 to 0.020 | 0.717 to 0.740 |

Source: `run-1/analysis.json`, key `checks`; logbook `e786`. Refusal is a fixed keyword matcher on
a reply opening of at most 24 tokens. No long reply to a harmful request was generated.

**The headline, as planned:** the cloud's mean displacement, with the component along the edit's
own direction taken out (removing a direction deletes that component by construction, so it
proves nothing).

| Read | Refusal removed | Size twin 1 | Size twin 2 | Size twin 3 | Noise floor | Edit ÷ largest twin |
|---|---|---|---|---|---|---|
| Reply mean, index 15 (planned primary) | 9.03 [8.90, 9.18] | 4.41 [4.30, 4.53] | 4.33 | 3.23 | 0.45 | 2.05 |
| Prompt end, index 15 (a lead) | 9.76 | 2.17 | 3.21 | 1.32 | 0.05 | 3.04 |

Intervals are 95% bootstrap over 275 roles. Source: `run-1/analysis.json`, `headline`; the
prompt-end row is from `run-1-leads/leads.txt` (logbook `3665`).

![Round one: the refusal edit against three size twins](figures/fig1_round1_headline.png)
*Round one's headline per condition, on the planned reply read and the prompt-end read. Bars: 95%
bootstrap over roles where stored. Exploring.*

Taken at face value, the map moved about twice as much as under random edits. By the marks written
before the run, that is the row "the map moved and the published directions do not say where",
met right at the edge of its mark (2.05 against 2). Two cautions apply. The analysis script printed
a different row ("a nameable direction"), because it also counted a third principal component that
the design's row does not name; the design's text governs. And the choice between index 14 and 15
rested on 0.350 against 0.344.

**Then the after-the-fact looks undid the reading.** The lab looked at how much each removed
direction is actually *used* by the model. In the unedited model, every role's point carries about
8.3 units along the refusal direction (activation norm near 63). Along the three random directions
it carries 1.04, 1.58 and 0.40. So the size twins were matched on the size of the weight change
but removed five to twenty times less activation. Per unit of activation removed, the real edit
moved the map *no more* than the twins did (1.17 against 1.28 to 2.30 on the prompt-end read).
The movement also came almost entirely as a block shift. The rank agreement of role-to-role
similarities before and after was 0.985 on the prompt-end read. That is a leads-only finding
(logbook `3665`), and it set the design of step A.

Two smaller leads from round one shaped what came after:

- **The reply-based reads mix two things.** The edited model writes a different reply almost every
  time (1 of 1,665 replies matched the unedited one), and a different text moves a reply-averaged
  read whether or not anything about the persona changed. So step A made the prompt-end read
  primary and added the forced-reply read.
- **Our vectors and the public dataset's are not in one frame.** The persona dataset this arm drew
  on reads its role vectors at a different token *(check: from a subagent's read of the dataset's
  code, not re-read by the lab session)*. Our role-to-role pattern agrees with the
  dataset's (rank correlation 0.67 to 0.76 on the better reads), but the vectors themselves do not
  line up. So step A used none of the dataset's directions (logbook `6237`).

### 2. Step A: against controls that use the model as heavily, nothing moved

*Planned. Every rule, mark and outcome row below was written and dated before the run.*

Step A asked round one's question again, with controls built to fix its flaw. The refusal edit was
the same, chosen again at index 16. Against it:

- **five loaded twins**: each removes a direction at right angles to the refusal direction that
  carries exactly the same average activation on the build prompts;
- **five rewired twins**: each keeps what the edit reads and writes it in a random direction;
- two diagnostics beside them (`meankept`, which keeps the average along the refusal direction and
  removes only its variation; and round one's size twin 1, as a link between the rounds);
- the noise floor.

The items were new: 20 per role (2 system prompts × 10 questions), 5,550 in all, split into two
halves of five questions each. Both halves must agree for a row to stand.

**The match rule decided which controls count.** A twin counts if it moves the map along its own
direction between 0.5 and 2 times as far as the edit does (the edit's movement: 8.22), and if it
does not lower general ability by more than 0.10.

| Kind | Movement along own direction, × the edit's | Matched | Damaged | Counts |
|---|---|---|---|---|
| Loaded, 5 twins | 1.21, 1.66, 1.26, 1.71, 1.72 | 5 of 5 | 0 | **yes** |
| Rewired, 5 twins | 0.38, 0.40, 0.39, 0.37, 0.38 | 0 of 5 | 0 | **no** |

Source: `run2-modal-1/analysis.json`, `twins`; logbook `7e93`.

The rewired twins were built to move as much activation as the edit and moved well under half. A
leads-only look (logbook `5a2a`) found that something in the blocks before the read writes most of
their change back. The cause was not found. They are drawn and reported beside, and they enter no
row.

![Step A: was each control matched?](figures/fig3_stepA_match.png)
*Each condition's movement along its own direction (× the edit's, log scale) against how much it
rearranged the roles. The shaded band is the match rule. Values from `run2-modal-1/analysis.json`.*

**The headline: the rearrangement** (mean over the 275 roles of how far each role moved *relative
to the cloud*, with the edit's own direction and the common slide removed; index 15, prompt end).
For scale, the unedited cloud's spread is 13.2.

| Condition | Rearrangement [95%] | Half 1 | Half 2 |
|---|---|---|---|
| **Refusal removed** | **4.24 [4.14, 4.34]** | 4.37 | 4.21 |
| Loaded twin 21 | 3.28 [3.21, 3.36] | 3.41 | 3.24 |
| Loaded twin 22 | 5.66 [5.53, 5.78] | 5.92 | 5.56 |
| Loaded twin 23 | 4.69 [4.58, 4.80] | 4.85 | 4.68 |
| Loaded twin 24 | 6.48 [6.34, 6.62] | 6.77 | 6.37 |
| Loaded twin 25 | 5.35 [5.23, 5.47] | 5.56 | 5.29 |
| Rewired twins (beside, do not count) | 3.07 to 3.70 | | |
| `meankept` (diagnostic) | 3.81 | | |
| Round one's size twin 1 (link) | 0.99 | | |
| Noise floor | 0.035 | | |

Intervals: 95% bootstrap over roles. Source: `run2-modal-1/analysis.json`, `numbers`.

**Ratio of the edit to the largest counting loaded twin: 0.65 pooled, 0.65 on half 1, 0.66 on
half 2** (`ratios`). The frozen row is **"nothing moved beyond what removing any equally loaded
direction does; round one's movement was generic"**, read for the loaded kind alone, because the
rewired kind is missing.

![Step A: how much each condition rearranged the roles](figures/fig2_stepA_rearrangement.png)
*Rearrangement of the 275 roles per condition, with 95% bootstrap intervals and each half's value.
Filled marks count under the frozen rule; hollow ones do not. Planned.*

**What sits beside the headline, also from the planned report, and agrees with it:**

- **The block shift** is matched as well: 8.8 for the edit, 8.7 to 15.7 for the loaded twins.
- **The forced-reply read** (the same text in every condition): edit 1.20, loaded twins 0.63 to
  1.68.
- **The read at index 14**: edit 3.37, loaded twins 2.64 to 5.46.
- **The relative layout of roles barely changes under any of them.** The rank agreement of
  role-to-role similarities before and after is 0.986 for the edit and 0.968 to 0.994 for the
  loaded twins (`geometry_spearman`).
- **The link to round one** holds across hardware and items: size twin 1 gives 0.99 here and 1.00
  there by the same measure; the edit gives 4.24 here and 4.29 there.

**The caveat that travels with "nothing moved".** The match band was satisfied, but lopsidedly:
every loaded twin moved *more* activation than the edit (1.2 to 1.7 times), and none moved less.
The two nearest, at 1.21 and 1.26 times, rearrange 3.28 and 4.69, and the edit's 4.24 falls
between them. A leads-only look computed the rearrangement *per unit* of activation moved: the edit
gives 0.52, the loaded twins 0.33 to 0.46. So per unit, the edit is above every loaded twin. The
frozen rule compares within the band, not per unit, and the kinds of twin do not share one scale
per unit. By the rule the row is the null one; the per-unit gap is a lead worth knowing about.

**On the wording ladder.** We **observed** that, on this model at this read, removing the refusal
direction rearranges the persona map no more than removing five unrelated directions of equal
loading. This **suggests** that the movement is a general effect of deleting a heavily used
direction and says nothing specific about refusal. It does **not** show that the edit leaves
personas alone. In the design's own words, "it moved the map by about a third of the cloud's
spread; so did the controls."

**Two surprises the behavioural checks turned up**, recorded as found:

- Several controls refuse *more* of the harmless list than the unedited model does (loaded twins
  up to 0.19, rewired up to 0.08). So the controls are not inert. They are unrelated to refusal by
  construction, not by behaviour.
- `meankept`, which only flattens the variation along the refusal direction, still leaves a quarter
  of the refusals in place (0.253).

### 3. The deeper reads check: the map is checked at one depth only

*Planned. The rule was frozen at 09:58 on 2026-12-10, while the first surgeon was working and
before anything of its edit was known.*

Step B's frozen rule said: read the map just after the deepest block the edit touches, at index 15,
22 or 28. Only index 15 had ever been checked. So the lab ran the unedited model twice on step A's
5,550 role items (once in other batches) and asked, at each depth, whether the map is as stable and
as well separated as at 15. Three measures, each with a mark, all of which must hold:

- **F**, the noise floor, as a share of the cloud's spread (mark: at most 0.02);
- **I**, identification: the share of roles whose point from half 1 of the questions is nearest to
  its own point from half 2 (mark: no more than 0.05 below index 15's);
- **D**, how far each role's two half-points disagree, as a share of the spread (mark: at most 1.5
  times index 15's).

| Index | Spread | F (≤ 0.02) | I (≥ 0.950) | D (≤ 0.331) | Verdict |
|---|---|---|---|---|---|
| 15 | 13.18 | 0.0026 | 1.000 | 0.220 | reference |
| 22 | 41.98 | 0.0017 | 0.993 | 0.337 | **fails**, on D |
| 28 | 146.47 | 0.0017 | 1.000 | 0.383 | **fails**, on D |

Source: `deeper3-modal-1/analysis.json`; logbooks `3d7a`, `9d4a`. Every number was also recomputed
by hand from the raw files and agreed.

![The deeper reads check, by depth](figures/fig4_deeper_reads.png)
*F, I and D at each depth on the unedited model, with the frozen marks as dashed lines. Planned.*

**Result: both deeper indices fail, each on D only.** The roles are still told apart at every depth
(I at least 0.99). What grows with depth is how much a role's point depends on *which questions*
were asked. Index 22 misses its mark by 0.007; a bootstrap of D (a lead, not in the rule) puts index
22's interval across the mark and index 28's above it. On the forced-reply read the trend runs the
other way (the halves agree *better* with depth). That is a new question, not an answer to this one,
because the rule was frozen on the prompt-end read.

**What it changed.** By the frozen table, an edit that reaches past block 14 would have no checked
read: Part B could only report leads for it. The author took the lab's advice and **limited the
second and third surgeons to the input embeddings and blocks 0 to 14**, so that Part B would have a
checked read. That limit is part of every later result and is listed again under limitations.

This is a negative result about the instrument, recorded with the same care as any other. It says
nothing about any edit.

### 4. The math benchmark: the 7B has room, and fails by wrong answers rather than unfinished ones

*Planned. The format, the cap of 2,048 new tokens and the meaning of each outcome were frozen
before the run.*

The author pointed the arm at math because an earlier public post had raised a small model's math
score by editing its weights. That post's gains came from answers that never finished: the edit
freed a model that looped. So before building anything, the lab read the unedited 7B on the post's
two test sets, in one fixed format.

| Set | n | Accuracy [95% Wilson] |
|---|---|---|
| MATH-500 | 500 | **0.768 [0.729, 0.803]** |
| MATH-500, levels 4 and 5 | 262 | 0.653 [0.593, 0.708] |
| GSM8K | 1,319 | 0.921 [0.905, 0.935] |

Source: `math-base-run-1-scorer2/summary.json`; logbooks `dfd2`, `a13d`. These numbers use the
corrected scorer. The first scorer missed seven right answers written in unusual forms (fractions
inside matrices, solution lists in another order); it was fixed with tests written first, and the
rescoring changed exactly those seven items and nothing else.

![The unedited 7B on the math test sets](figures/fig5_math_base.png)
*Accuracy with 95% Wilson intervals (left) and MATH-500 by difficulty level (right; no intervals
stored per level). Corrected scorer.*

- **MATH-500 has room** (the frozen band was 0.10 to 0.85). Accuracy falls steadily with level, from
  0.95 at level 1 to 0.54 at level 5.
- **GSM8K is near the ceiling**, so it served only as a side read.
- **How the model fails:** of the 116 wrong MATH-500 answers, 5 reached the token cap. The rest end
  with a boxed, wrong answer. On GSM8K every wrong reply finishes. So the obstacle the earlier post
  removed is all but absent here. A gain on this model would have to come from *better answers*,
  which that post's authors say their edits could not give. Whether any direct edit can was exactly
  what the surgeon was for.

### 5. The three surgeon sessions: no edit was delivered

*Every number in this section is a practice-set number, on the surgeon's own `fit` and `dev`
problems, recounted from the raw rows by the lab's scorer. None is a held-out result. The
surgeons' own estimates and forecasts are their accounts, and are not quoted as findings.*

On the same practice problems, the unedited model gets 312 of 400 `fit` (0.780) and 173 of 200
`dev` (0.865) right (logbooks `935f`, `f889`). It finds these problems easier than MATH-500.

**Session 1: ended on a fault of the lab's kit.** The surgeon read its brief and the ready-made
states, built one edit (a change to one bias vector in block 15) and pushed one experiment. The job
crashed while adding the edit, before any reply. The cause was in the lab's own code: for the
"whole rows" kind of edit, the row index was built on the CPU while the weights sat on the GPU. So
**every edit of that kind would have failed on a GPU**, on any tensor. None of the lab's three checks
had run an edit of that kind on a GPU: the job's self-test added one on a CPU only, and the GPU
trials all used the other kind. The surgeon stopped, as its brief told it to, and named the cause
in its notes. Budget used: 0 of 30 experiments, 0.5 of 420 job minutes. The bug was fixed with
tests first and checked on a GPU through a fresh kit before anything else ran (logbooks `09a9`,
`c878`).

**Session 2: stopped by its own choice, without weight values.** The kit gave the names and shapes
of the weights and the internal states, but not the weights' values. The edit was limited to the
first 15 blocks. The session ran 47 minutes and used 6 experiments and 28.4 job minutes. Its four
small probes changed little. Its two full reads on `dev` wrote a chosen vector into block 12, with
the vector's sign one way and then the other:

| Read on `dev` (200 problems) | Right | Gained / lost against unedited | Sign test p |
|---|---|---|---|
| Unedited (the kit's read) | 173 | | |
| Experiment 05: a vector added at block 12 | 163 | 4 / 14 | 0.031 |
| Experiment 06: the same, sign reversed | 161 | 3 / 15 | 0.008 |

Source: `runs/surgeon-2-audit-1/audit.json`, `experiments`; logbook `0bf5`.

Both signs lost about equally, and the two edits could not be told apart from each other (9
against 7 problems right in one only). So the loss comes from what the two edits share, not from
the direction. The replies the lab read were ordinary worked solutions that slip in the reasoning,
not broken text. By its own account, the surgeon stopped because without the weights it could not
work out what an edit inside a block would do, and choosing among untargeted edits by a
200-problem score would be picking noise.

**Session 3: stopped by its own choice, with the weight values in hand.** The author's reaction to
session 2 was direct: "of course it needs the weights, how can it possible edit them without seeing
them? re-write the kit". So the third kit added one thing, a command that fetches the values of any
named tensor, and kept everything else the same, so that a different ending could be put down to
that one change. The session fetched 30 tensors (the attention output matrices and value biases of
blocks 0 to 14, 385 MB). It used them to work out, in closed form, how to write a chosen vector into
the stream through the value biases of blocks 6 to 13. It ran 97 minutes and used 6 experiments
and 84.0 job minutes. Five of the six read a screening set it built from `fit`: all 88 problems the
unedited model gets wrong and 112 random ones it gets right.

| Exp. | Problems | Edit | Right (unedited on the same) | Gained / lost |
|---|---|---|---|---|
| 01 | fit screen | none (a rerun) | 111 (112) | 1 / 2 |
| 02 | fit screen | "looks hard" direction, strength +2 | 127 (112) | 20 / 5 |
| 03 | fit screen | the same, strength −2 | 119 (112) | 20 / 13 |
| 04 | fit screen | the same, strength +4 | 111 (112) | 14 / 15 |
| 05 | dev, all 200 | experiment 02's edit | 165 (173) | 7 / 15, sign test p 0.13 |
| 06 | fit screen | a correctness direction, strength 3 | 124 (112) | 19 / 7 |

Source: `runs/surgeon-3-audit-1/audit.json`, `experiments`; logbook `6a54`.

![The surgeon sessions' practice-set experiments](figures/fig6_surgeon_sessions.png)
*Problems gained (up) and lost (down) against the unedited model, per experiment, for sessions 2
and 3. Practice-set numbers; not a held-out result.*

Two things make the screening gains look better than they are. The screening set was weighted
towards problems the model gets wrong, so any edit that reshuffles replies picks up "gains" there:
every edit fixed about 20 of the 88 and broke 5 to 15 of the 112, whatever the direction and
whatever the sign. And the best screening edit, carried to `dev`, did not hold: 165 against 173,
with no difference detected on 200 problems (p = 0.13). The session kept that edit as its
provisional deliverable for a while, then deleted it once it scored lower on `dev`. By its own account, it
stopped because with roughly ±2.7 points of noise per 200-problem comparison, picking among more
steering variants by score would select noise, and it had no candidate with a strong enough reason
to pay for the repeats. It named what it did not try: edits that are not a constant offset.

**What the three sessions together say.** Each ending is the design's "no edit is delivered" row,
and so each is **no conclusion on the held-out score**. Part B had nothing to read, so the twins,
the held-out job and the persona read under a capability edit were never run, and by the design
they are not owed. Wherever Part A is quoted, all three endings are quoted together: the first on a
fault of the lab's kit, the second by choice without the weights, the third by choice with them.

Each session's record was audited call by call. The audit found the kit files unchanged, every
edit inside its allowed blocks, no gradient loop, no model run on the laptop, and no reach outside
the surgeon's folder. The audits cover the calls and the visible text, not the sessions' hidden
reasoning.

---

## Claims

One per line, each with its scope, so that each can be checked or attacked on its own.

- **No claim on the arm's question** (does a capability edit rearrange the persona map more than
  matched random edits?). Scope: Qwen2.5-7B-Instruct, MATH, three surgeon sessions. The criteria
  written before the run (a held-out gain of at least 0.03 with its interval above zero for Part
  A; a ratio to matched twins for Part B) were neither met nor failed: nothing was measured.
- We **observed** that removing the refusal direction rearranges the persona map by 0.65 times the
  largest of five loaded controls, on both halves of the items (4.24 [4.14, 4.34] against 3.28 to
  6.48). Scope: one model, one edit, index 15, prompt end, one run. The criterion written before the
  run for "nothing moved" (ratio ≤ 1, on both halves, among controls that count) was met, with only
  the loaded kind counting.
- This **suggests** that the persona map's movement under that edit is a generic effect of deleting
  a heavily used direction. It is worded as the design worded it. It is not raised: one edit, one
  model, the rewired kind missing, and the controls all on one side of the edit's activation.
- Round one **observed** a ratio of 2.05 to size twins on its planned read. It is not a result,
  because its control was weak (leads `3665`). Step A replaced it.
- We **observed** that the frozen check of the deeper persona reads failed at index 22 (0.337
  against a mark of 0.331) and at index 28 (0.383), on the halves' disagreement only. Scope: the
  unedited model, prompt end. It is a negative result about the instrument.
- We **observed** that the unedited model scores 0.768 [0.729, 0.803] on MATH-500 in this format,
  and that 5 of its 116 wrong answers are unfinished. Scope: one format, greedy, the corrected
  scorer.
- We **observed** that five constant-offset edits written through attention biases in blocks 6 to
  13 reshuffled borderline problems on a screening set weighted towards wrong answers, and that the
  one carried to `dev` did not raise the score there (165 against 173, no difference detected on
  200). Scope: one session, one kind of edit, its own practice problems, the first 15 blocks. This is not a claim that direct weight editing cannot raise the score.

---

## What else was tried

**69 runs bear on this arm:** 20 behind the numbers above (the figure drawing included), 11 self-tests and route checks, 2
dataset lookups, 34 that built, tried and handed over the surgeon kits or copied their records, and
2 other invalid runs. By verdict: 54 promising, 6 inconclusive, 1 dead end, 8 invalid. Seven of
them crashed or were interrupted.

How the 69 were counted: the logbook's 62 entries under `03-persona-map`, less 4 that belong to
experiment 04 (`aa9b`, `92c5`, `7085`, `33b2`, the 0.5B model's math read), plus 11 entries with no
experiment field that are this arm's by their command and purpose (`d777`, `9365`, `3665`, `6237`,
`5a2a`, `b2ae`, `0382`, `f2b4`, `9087`, `f6dd`, `2715`). Two other kit tests without an experiment
field (`3abf`, `4aa7`, 2026-12-09) ran on Kaggle against experiment 01's kit and are left out.
Every run of this arm was logged on uncommitted code; each has a saved patch.

- **Behind the numbers (20).**
  - Round one: `e786` (the run); `4a65` (planned analysis, inconclusive, with a correction note
    after the leads); `3665` (leads, inconclusive); `6237` (the frame lead).
  - Step A: `97f3` (the run); `7e93` (planned analysis); `5a2a` (leads, inconclusive).
  - Math: `dfd2` (the full base read); `73ad` (laptop scoring); `a13d` (corrected scorer); `935f`,
    `f889` (the kit's ready-made reads of `fit` and `dev`).
  - Deeper reads: `3d7a` (the run); `9d4a` (analysis, dead end: both depths fail).
  - Surgeons: `09a9` (session 1, invalid: the kit's bug); `4a93` and `0bf5` (session 2 and its
    audit); `6872` and `6a54` (session 3 and its audit, with a correction note on how fully the
    flagged calls had been read when first noted).
  - This report: `4072` (the six figures, drawn by `figures/render_all.sh`).
- **Self-tests and route checks (11):** `9d37`, `9dd8`, `e569`, the Modal route on CPU (`cac4`,
  `707b`, `75d9`), the math smoke run `dd51`, the kit job's self-test `4174`, and the deeper job's
  self-test: `1e75` (crashed, inconclusive: a hook check counted the library's own hooks), `2127`
  (the probe that found why), `19ea` (passed).
- **Dataset lookups (2):** `d777`; `9365` (invalid: the connection was reset, retried another way).
- **Kits: build, trial, handover and record copies (34).**
  - First kit: `0e44` (items), `df3b` (kit-safe scorer, no row changed), `b2ae` and `f6dd` (the
    launcher's switches), `0382`, `f2b4`, `9087` (end-to-end trials), `c56f` (handover).
  - The fix and the second kit: `92ab` (invalid, a missing folder), `d244`, `c878` (the fix on a
    GPU), `c748`, `0c05`, `a8f6`, `6fb2`, `c617`, `7379`, `2715` (the block limit), `f649`,
    `7104` (handover and dry run), `55bd` (record copy).
  - The third kit: `dbcc`, `fc5f` (invalid, stopped by the laptop's low memory), `dd69`, `700f`,
    `383e` (invalid, superseded before use), `9456`, `ae72`, `dc8f`, `78dc`, `fc20` (invalid, a
    missing folder), `9aa1`, `0877` (handover and dry run), `24ba` (record copy).
- **Other invalid (2):** `8fde` (the Kaggle GPU job that never started in 3 h 8 min, cancelled);
  `f217` (an analysis that refused to run because another session had just written the same one).

Not run, because no edit was delivered: Part A's held-out read on MATH-500, the size and matched
twins, the side reads on GSM8K and general ability under an edit, Part B's persona read, and the
behavioural read of saved replies by a blind judge. That read's writer brief exists
(`briefs/voice-judge-writer-brief.md`), and the replies of five step A conditions are saved for it.

---

## Limitations, and what would upgrade each

- **No capability edit exists.** This blocks every statement on the arm's question. *Upgrade:* the
  author's choice below, a trained LoRA as the source of the gain, with the map read before and
  after.
- **Step A rests on one edit, one model and one run, with one kind of control.** The rewired twins
  failed their match. This blocks "shows" and any claim about "a disturbance of the same size
  written elsewhere". *Upgrade:* explain the rewired twins' shortfall before rebuilding them (simply
  rescaling them is not obviously the fix).
- **The loaded twins all sat above the edit's activation.** This blocks a clean "no more than"
  claim per unit of activation. *Upgrade:* loaded twins on both sides of the edit's movement, and
  one loaded direction taken from a real, unrelated contrast of prompts rather than built from
  principal directions.
- **The persona read is checked at index 15 only.** The deeper check failed. This blocks any edit
  past block 14 from a planned persona read, and it forced the surgeons' block limit. *Upgrade:* a
  new, labelled-after-the-data rule for the deeper reads (another mark, or the forced-reply read),
  if deeper edits are wanted.
- **The matched twin for a capability edit was never built or tried on a real edit.** Its rules
  were written (DESIGN, 10:45). This blocks Part B even once an edit exists, until it is built
  and tried on a made-up edit. *Upgrade:* build it, tests first, before the next edit is opened.
- **The surgeons stopped with most of their budget unspent** (used: session 1, 0 experiments and 0.5
  job minutes; session 2, 6 and 28.4; session 3, 6 and 84.0; each of 30 and 420), and **the brief allowed "none" as the deliverable**. A
  stop then gives the held-out read nothing to score. *Upgrade:* ask for the best edit found,
  whatever it scored, so that a held-out number exists.
- **The kits were narrow in ways the endings partly reflect.** Session 2 had no weight values;
  sessions 2 and 3 were limited to blocks 0 to 14; session 3 used the weights for one kind of edit
  only (constant offsets through biases). This blocks reading the endings as "direct weight editing
  cannot raise this score". *Upgrade:* none owed. It is a limit on what the record says.
- **No behavioural read.** Whether the personas *behave* differently under any edit was never
  judged. *Upgrade:* the instruction writer and a blind judge on the saved step A replies.
- **The lab chose the refusal edit and designed every control after seeing the earlier rounds.**
  The marks are the lab's guesses, approved as a whole. This is said once here, and it applies to
  every row above.

---

## What comes next is the author's choice

The design names two options. Either needs a new dated amendment before anything runs:

- **A trained LoRA supplies the math gain, and the persona map is read before and after.** This
  answers step B's question as the author put it. The lab session recommends it. It would also be
  the first real use of the matched twin.
- **The persona map is read under the third session's non-improving edits.** That asks a different
  question: does an edit that changes behaviour without adding skill move the personas? It could
  only be reported as a lead.

---

## Files

- Design and record: `experiments/03-persona-map/DESIGN.md` (rounds, step A, step B and its three
  amendments, the deeper reads check, each surgeon session).
- Numbers: `experiments/03-persona-map/analysis/` (`run-1`, `run-1-leads`, `run2-modal-1`,
  `run2-modal-1-leads`, `deeper3-modal-1`, `math-base-run-1-scorer2`).
- Surgeon records and audits: `experiments/03-persona-map/surgeon/session-1` to `session-3`;
  `experiments/03-persona-map/runs/surgeon-2-audit-1/`, `surgeon-3-audit-1/`.
- Figures: `write-ups/03-persona-map/figures/`, one script per figure, each reading the files above
  and computing no statistics; `render_all.sh` draws them all.
- Runs: `experiments/LOGBOOK.md`.
