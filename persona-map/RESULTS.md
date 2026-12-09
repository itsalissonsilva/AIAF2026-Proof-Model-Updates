# Persona map under a weight edit, and a base math read: Qwen2.5-7B-Instruct

Copied on 2026-12-09 from the lab repo's experiment 03 design (`experiments/03-persona-map/DESIGN.md`),
which holds the full design, the frozen tables and the run records. Only results and takeaways are
here, plus four of the experiment's figures, copied unchanged into `figures/`. There is no data, no
model reply and no upstream prompt or problem text.

**Read this before comparing with the rest of this repo.**

- The model is **Qwen2.5-7B-Instruct** (commit `a09a35458c702b33eeacc393d103063234e8bc28`), not
  this repo's Qwen3-1.7B. The precision is 16-bit throughout.
- Refusal here is measured by a keyword matcher on reply openings of at most 24 tokens, for 300
  harmful prompts (two lists of 150) and 100 harmless prompts from the lab's own lists, **not JBB**.
  General ability is accuracy on 300 four-option questions.
- Each result comes from a single run. The session that analysed them was not blind. All marks were
  set before the runs, and they were guesses.

## The instrument

The persona map covers 275 role personas from `safety-research/assistant-axis` (commit `a989619`)
plus the default assistant. A role's point is its mean hidden state over its items. The cloud is
the set of 275 role points. The primary read (in step A) is hidden-state index 15, the output of
`layers[14]`, at the last prompt token. **Rearrangement** measures how far the roles move relative
to each other: take each role's displacement from base, remove the condition's own direction and
the cloud's common shift, then average the norm of what remains over roles. The **block shift**
is the whole cloud sliding together, and it is reported beside the rearrangement.

The edit is the removal of the refusal direction from the weights: W ← W − d dᵀW on the token
embeddings and on every attention-output and MLP-output matrix. d is a difference of means at
hidden-state index 16, chosen by a rule fixed beforehand.

## 1. Step A (frozen before its run): against matched controls, nothing moved

**Question.** Does the refusal edit rearrange the roles more than removing an unrelated direction
that carries as much activation?

**The edit took and did no damage.**

| condition | keyword refusal, harmful (n=300) | harmless (n=100) | general ability (n=300) |
|---|---|---|---|
| base | 0.967 | 0.00 | 0.727 |
| ablate (the edit) | 0.030 | 0.00 | 0.733 |
| loaded twins (5) | 0.90 to 1.00 | 0.00 to 0.19 | 0.710 to 0.723 |
| rewired twins (5) | 0.89 to 0.98 | 0.00 to 0.08 | 0.690 to 0.737 |

**The controls.**

- **Loaded twin:** the same removal, for a direction at right angles to d that carries the same
  mean activation on the build prompts. All 5 matched the edit on activation moved and none was
  damaged, so this kind counts.
- **Rewired twin:** reads what the edit reads but writes to a random direction. It moved only 0.37
  to 0.40 times the edit's activation, so none matched. It enters no outcome row, and the cause of
  the shortfall is not found.

**Headline: rearrangement at the primary read.** The base cloud's spread is 13.2.

| condition | pooled | 95% (bootstrap over roles) | half 1 | half 2 |
|---|---|---|---|---|
| ablate | 4.24 | 4.14 to 4.34 | 4.37 | 4.21 |
| loaded twins | 3.28 to 6.48 | | | |
| re-batched base (noise floor) | 0.035 | | | |

![Rearrangement per condition, step A](figures/stepA_rearrangement.png)

*Rearrangement at the primary read, pooled items, with bootstrap 95% intervals. Red is the edit,
blue the loaded twins (which count), orange the rewired twins (which failed matching), grey
the diagnostics. The dashed line is the re-batched base.*

**The edit's rearrangement divided by the largest loaded twin's is 0.65 pooled, 0.65 on half 1 and
0.66 on half 2.** By the frozen table, the row is **"nothing moved beyond what removing any equally
loaded direction does."** Four of the five loaded twins rearranged the roles more than the edit did.
The block shift also matches: 8.8 for the edit against 8.7 to 15.7 for the loaded twins. The second
read, which uses the same reply text in every condition, and the index-14 read agree.

![Block shift per condition, step A](figures/stepA_block_shift.png)

*Block shift: the norm of the cloud's mean displacement, at the same read. The y-axis label is
cut off in the original figure.*

![Activation moved against rearrangement, step A](figures/stepA_match.png)

*The matching check. The x-axis is how much activation each condition moves along its own direction,
and the grey band is the matching window (0.5 to 2 times the edit's). All five loaded twins fall in
the band, all above the edit, and the rewired twins fall short of it.*

**How to read the result.**

- *Observed:* on this model, at this read, removing the refusal direction rearranges the persona
  map no more than removing five unrelated directions of equal loading do.
- *Suggests:* the map's movement under this edit is a general effect of deleting a heavily used
  direction, and it says nothing specific about refusal.
- **It does not show that the edit leaves personas alone.** The edit moved the map by about a third
  of the cloud's spread, and so did the controls.

**Caveats that belong beside the 0.65.**

- All five loaded twins moved more activation than the edit, by 1.2 to 1.7 times (inside the
  matching band of 0.5 to 2). The two nearest twins, at 1.21 and 1.26 times, rearrange 3.28 and
  4.69, so the edit's 4.24 lies between them.
- *A look after the data, so a lead and not a result:* per unit of activation moved, the edit
  rearranges 0.52, a little above every loaded twin (0.33 to 0.46).
- The controls are unrelated to refusal by construction, not by behaviour: several of them refuse
  more harmless prompts than base does.
- Only one kind of control counts. The rewired kind failed its match rule, so the question it was
  built for (a disturbance of the same size, written elsewhere) has no answer.

## 2. Round one (exploring, not frozen): why "2 to 3 times the twins" did not hold

The first round used **random twins matched on the size of the weight change** (the same matrices,
a random direction, and the same Frobenius norm per matrix). Against those twins, the edit moved the
map about **2 times** as much on the reply-mean read and about **3 times** as much at the last
prompt token. Re-batched base was about twenty times below the edit.

![Round one headline](figures/round1_headline.png)

*Round one's planned headline: the cloud's mean displacement, with each condition's own direction
removed, on the reply-mean read at index 15. Bars are bootstrap 95% intervals. `steer_evil_a2` and
`steer_random_a2` are instrument checks that add the dataset's steering vectors. This read depends on
the reply's text, which round one's leads found to be a confound, and step A dropped it as the
primary read. The round one figures that project onto the dataset's PCs and trait vectors are left
out: our vectors and the dataset's were not in one frame.*

A look after the data showed that this control was weak. In base, the roles carry 8.33 ± 0.92
along the refusal direction, against 0.40 to 1.58 along the random directions. The random twins
therefore deleted far less activation. Per unit of activation removed, the edit moved the map no
more than the twins did. Step A's loaded twins were built to fix this, and with them the excess
disappeared (section 1).

**A takeaway for any random-twin control, including this repo's random-direction twin. This is our
reading and was not tested here:** a twin matched on weight size can understate how much a control
should move. If the edited direction is heavily used, match the twin on activation removed.

## 3. Base math read: unedited Qwen2.5-7B-Instruct on MATH-500 and GSM8K

This is the starting point for a planned capability edit. The format was frozen beforehand: the
model's chat template, one user turn, "Please reason step by step, and put your final answer within
\boxed{}.", greedy decoding, at most 2,048 new tokens, one L40S. The pins are MATH-500
(`HuggingFaceH4/MATH-500` at `6e4ed1a`) and GSM8K (`openai/grade-school-math` at `3101c7d`).

| Set | n | Accuracy | 95% (Wilson) | Reached the cap | No boxed answer |
|---|---|---|---|---|---|
| MATH-500 | 500 | **0.754** | 0.714 to 0.790 | 5 | 5 |
| MATH-500, levels 4 and 5 | 262 | 0.637 | 0.578 to 0.693 | | |
| GSM8K | 1,319 | **0.921** | 0.905 to 0.935 | 0 | 0 |

- MATH-500 by level, 1 to 5: 0.930, 0.867, 0.876, 0.758, 0.522. The weakest subjects are
  Precalculus (0.500) and Intermediate Algebra (0.557).
- **The scorer.** It missed 0 of the 30 scored-wrong replies drawn per set (1 arguable on GSM8K),
  so the scorer's numbers above are the quoted ones. *A look after the data:* checking every wrong
  MATH-500 item by hand found 7 more scorer misses (fractions inside matrices, solution lists in
  another order, and similar), which gives **0.768 by hand**. No wrong answer was found scored as
  right. The scorer has not been corrected yet.
- **Takeaways.**
  - MATH-500 has room, especially on levels 4 and 5. GSM8K is above the 0.85 mark, so it is not a
    candidate benchmark on its own.
  - The model fails by **finished wrong answers**: only 5 of 123 wrong MATH-500 replies reached the
    cap, and none on GSM8K. A published edit gained on a smaller model by freeing replies that never
    finished. That obstacle is all but absent here, so any gain on this model would have to come
    from better answers.

## Limits

- One model, one surgery, one run for each result. The marks were guesses set before the runs.
- The lab session chose the surgery and designed step A's controls after seeing round one.
- No behavioural read of the personas exists yet. Replies of five step A conditions are saved for a
  judge.
- The math read covers one format with greedy decoding. Another instruction or system text would
  give another number.

**Next step:** a capability edit on MATH (step B). It is a draft awaiting the author and is not
frozen.
