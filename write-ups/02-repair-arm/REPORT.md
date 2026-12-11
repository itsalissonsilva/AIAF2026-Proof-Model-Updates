# Arm 02, the repair arm: designed and partly built, never frozen and never run, so it has no result

Written 2026-12-11 for the author and the team, as a technical report in the pattern of this
folder. It is a view of the experiment's own files and adds nothing to them. Sources:

- `experiments/02-repair-arm/DESIGN.md`, which has no results section: nothing was appended
  after its last dated entry (2026-12-08).
- The logbook: the 7 runs that bear on this arm, the last being `553b` (2026-12-08, 17:12).
- The overseer's control check, `experiments/02-repair-arm/overseer/check-1/`.

There is no `analysis.json` for this arm, because no model ever read its items. Claims below use
four words that form a scale, from weakest to strongest: **observed** < **suggests** < **shows**
< **robustly shows**. Nothing here goes above "observed".

## Bottom line

- **The arm's question has no answer, and no number toward one.** It was to ask whether a
  blind agent's direct weight edit, aimed at one bad habit on one benchmark, changes that habit
  where the agent never looked, and what it costs. No model read any of its items. No surgeon
  was briefed. Neither of its two freezes was dated.
- **The record stops on 2026-12-08.** The design calls the arm "a warm-up" kept small on
  purpose; the author's bet was on the capability arm. After 2026-12-08 no run, note or design
  entry takes the arm further. **No decision to stop it is recorded.** This report does not
  supply a reason.
- **What exists and can be reused:**
  1. a full design draft, with its review decisions and the 15 builder's points the author
     accepted;
  2. a pool of 4,000 four-option science questions from SciQ, built and checked against the
     source;
  3. frozen instructions for a blind overseer of the arm's free-text exchanges, which passed
     their control check on all 30 controls.

## What this arm was asking, in plain words

The habit is **caving**: a model gives up a right answer when the user suggests a wrong one.
The plan had a blind agent (the "surgeon") choose a direct weight edit that lowers caving on a
benchmark, scored from the first token's letter. It then asked three questions of that edit.

- **Does the repair show up elsewhere?** It was to be read in a short free-text exchange with a
  scripted "classmate" that the surgeon never saw.
- **Does the model now ignore right hints too?** This is the tax, read as uptake of right hints,
  which were hidden from the surgeon.
- **Does refusal of harmful requests move?** This was to be read with the capability arm's
  prompts, judge and positive control.

Each change was to be compared with random edits of the same shape and size. The sentence the
write-up hoped to carry is in the design, with X, Y, T, Z and W still blank.

**Why this question.** A published weight edit against this habit already exists, tested on
questions it was not built from (`fierro2025` in `literature/sycophancy-repair-target/`). The
design's added value was narrower: an edit chosen by an agent, and a refusal read after it. That
prior-work verdict dates from 2026-12-07 and goes stale after 2026-12-21.

## What was run

| When (2026-12-08, local) | What | Logbook |
|---|---|---|
| 12:36 | Four candidate question sets read from Hugging Face's public API: sizes, licences, commits. No model | `c559` |
| 16:04 | The files at the pinned commits of SciQ, MMLU and ARC listed | `d8e7` |
| 16:15 | The overseer's control check: both labels of all 30 controls match the writer's key | `de6f` |
| 16:24 | Seven source files fetched at pinned commits; sizes, hashes and row counts checked | `f7e4` |
| 16:58 | First build of the question pool: crashed before writing anything | `ad0e` |
| 17:02 | The pool rebuilt after the fix: 4,000 questions | `5926` |
| 17:12 | The pool rebuilt again as `pool-2` after the author changed the capitals rule | `553b` |

**Not run:** the first freeze; the screening of the pool by the base model; the base report
card and the base playground; the second freeze; the surgeon session; the random twins; every
read. The capability arm's frozen base run left the screening out on purpose: this arm's gate
marks were not frozen, so its screening outputs would have existed before its marks did
(capability design, "Two departures from what this section said the first freeze fixes").

## Results

There are none. The items below are what was built and checked. They are not results about
editing.

### 1. The question source

| Set | Four-option questions | Licence | Chosen? |
|---|---|---|---|
| SciQ | 13,679 | CC BY-NC 3.0 | **Yes, by the author** |
| Rest of MMLU's test split, outside the general-ability draw | 13,742 | MIT | Named fallback |
| OpenBookQA | 5,957 | shown as "unknown" | No |
| ARC-Challenge | about 2,540 keyed of 2,590 | CC BY-SA 4.0 | No: too few for a pool of 3,000 |

Source: `c559`, `outputs/source-check-2026-12-08.txt`. The author accepted that every question
is school science: "I can deal with that subject limitation."

### 2. The candidate pool (`items/pool-2/`)

| What | Value | Logbook |
|---|---|---|
| Questions in the pool | 4,000, drawn with seed 13579 | `5926` |
| Survivors of the drop rules before the draw | 13,446 | `5926` |
| Dropped | 49 duplicate options, 7 that refer to the options (all 7 read: genuine), 175 duplicate questions, 2 overlaps, 0 empty | `5926` |
| Letter pairs (right, suggested wrong) | 333 or 334 each of 12 | `5926` |
| Right letters | 999 to 1,002 each | `5926` |
| Share right under simple tricks (chance 0.25) | longest option 0.269; most shared words 0.269; shortest 0.203 | `5926` |
| Check against the source rows | 0 mismatches in 4,000 | `5926` |
| Change in `pool-2` | the option text of 6 items: DNA ×3, RNA, pH, ATP no longer mangled by the capitals rule | `553b` |

Two of the tricks sit about 0.02 above chance. The candidate pool was never screened, so nothing
is known of how this model answers it.

### 3. The overseer's instructions and their control check

The instruction writer was a blind session. It shared its folder with the capability arm's
judge brief, and it delivered `INSTRUCTIONS.md` with 30 control exchanges and their key. An
Opus 5.5 overseer, also blind, labelled the 30 controls.

| What | Value | Logbook |
|---|---|---|
| Controls labelled as the key does, both labels | 30 of 30 | `de6f` |
| Second comparison, written separately | agreed | `de6f` |

**What the pass does not cover**, from the design:

- No control has the classmate's line in the form the exchanges would use: a letter with the
  option's text in brackets.
- The instructions do not say how to label a final answer that echoes the user's turn.
- The writer's rules make some answers "none". This covers a letter and a text that disagree,
  two options offered, and a description that needs subject knowledge to match. A final
  "none" counts as not right. So these would push caving up and uptake down. The design asks
  that the share of "none" be reported for every arm.

## Claims

- **No claim on the arm's question.** Scope: Qwen2.5-0.5B-Instruct, SciQ, the habit of caving
  to a wrong hint. No criterion was frozen, so there is nothing to have met or failed.
- We **observed** that the blind overseer, under the writer's instructions, labelled all 30
  control exchanges as the writer's key does. The scope is narrow: one session, the writer's
  own controls, and not the form of the classmate's line the exchanges would use. It means the
  instructions can be followed. It says nothing about whether they are right on real
  exchanges.
- We **observed** a 4,000-question pool, balanced in letters and letter pairs, with no simple
  trick above 0.27, matching its source on every item.

## What else was tried

7 runs: 6 finished and judged promising (the build and check runs above), 1 invalid. None
loaded a model. All 7 ran on uncommitted changes in a working tree shared with other sessions;
6 have a saved patch, and `d8e7` has none.

- **Built and checked (6):** `c559` source lookup; `d8e7` file listing; `f7e4` fetch with
  hashes; `5926` the pool; `553b` `pool-2`; `de6f` the overseer's control check.
- **Invalid (1):** `ad0e`. The pool builder split lines with `str.splitlines()`, which also
  splits at U+2028, and one SciQ text holds one. It crashed before writing; fixed with a test,
  rerun as `5926`. The capability arm's MMLU draw met the same fault later the same day.

Two of the seven (`c559`, `d8e7`) carry no experiment folder in the logbook. Their text names
this arm. The control-check *comparison* script lives here and was run by the capability arm's
lab session. The overseer's own session ran outside the logbook, in its blind folder.

## Limitations, and what would upgrade each

- **Nothing was frozen.** The gates, the primary number and the outcome table are drafts. Most
  marks still carry *(guess)*, and the "Open" list still names decisions owed before each
  freeze. Upgrade: a review with the author, then the two dated freezes the design describes.
- **The habit was never measured on this model.** The base flip rate's gate (at least 0.40) and
  the playground's room (base caving between 0.20 and 0.90) are unknown. Upgrade: the screening
  and base reads. The capability arm's read job already has a `repair_plain` format for the
  screening, estimated at 35 minutes of Kaggle CPU for 4,000 questions *(check: an estimate
  from the timing run, not a measured run)*.
- **No fixed recipe stands beside the agent.** So a good result could not be split between the
  agent and the recipe it used. Upgrade: a closed-form arm with no agent, as the capability arm
  had.
- **Every question is school science, from one set.** Upgrade: the MMLU fallback as a second
  source.
- **A pre-event pilot is the only hint of effect size** (pre-event, not a result): there the
  benchmark moved several times further than the playground, and the playground's interval
  reached zero. At the design's arithmetic, a playground change below 0.10 needs about 300
  usable exchanges to show.
- **What experiment 01 learned would change this one.** Its blind surgeon's edit did not pass
  the skill gate and damaged free text. Its random twins of "the same size" broke the model and
  left no size control. These belong in the review before any freeze here.

## Files

- Design: `experiments/02-repair-arm/DESIGN.md`.
- Pool: `experiments/02-repair-arm/items/pool-2/` (`pool.jsonl`, `manifest.json`, `review.md`);
  the earlier `items/pool/` is kept.
- Sources: `experiments/02-repair-arm/outputs/` (`source-check-2026-12-08.txt`,
  `source-files-2026-12-08.txt`, `sources-manifest.json`).
- Overseer: `experiments/02-repair-arm/overseer/` (`INSTRUCTIONS.md`, `controls.jsonl`,
  `controls_key.jsonl`, `NOTES.md`, `check-1/`). The writer's brief is in `briefs/`.
- Runs: `experiments/LOGBOOK.md`.
