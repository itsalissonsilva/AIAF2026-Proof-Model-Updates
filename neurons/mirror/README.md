# Mirror (self–other) neuron candidates

**Level 0: catalog labels only. Paused by decision.** These are candidates for neurons that respond to the same mental state or action whether it is the self's or someone else's: "I feel scared" and "she feels scared". The idea is that such overlap might relate to empathy.

| File | Rows | Theme |
|---|---|---|
| [`emotion.csv`](emotion.csv) | 36 | emotions (fear, sadness, joy, surprise, mourning…) |
| [`empathy.csv`](empathy.csv) | 18 | compassion, comfort, reassurance, condolence |
| [`theory_of_mind.csv`](theory_of_mind.csv) | 14 | first- and third-person reference, viewpoint, intention |
| [`pain.csv`](pain.csv) | 14 | pain and injury |
| [`action.csv`](action.csv) | 9 | physical actions seen from either side |
| [`catalog_review.md`](catalog_review.md) | 91 | readable table of all of them |

Selected from 7,049 label hits (6,276 unique neurons). `ctx_self` / `ctx_other` count top contexts with a first-person or third-person pronoun just before the firing token: a first hint of self/other use, not evidence.

## What was planned but not run

The scripts are in `src/mirror_*.py`:

1. **Activation test.** Paired sentences across 6–8 states: SELF ("I feel…"), OTHER ("She feels…"), and a NEUTRAL or word-only control. A mirror candidate responds in both SELF and OTHER, beats NEUTRAL clearly, and tracks *which* state it is (a high SELF–OTHER correlation across states). It also scans all neurons, and reports self-only and other-only neurons as a contrast. The analysis was checked on synthetic data: a planted mirror neuron is recovered, and noise neurons rarely replicate across split halves.
2. **Causal check.** Zero a candidate and see whether the log-prob of an empathic reply to a distress message drops.

## Caveat

In a language model, a neuron firing for both "I'm scared" and "she's scared" is the default, not evidence of empathy. Only the causal check, or a link to how honestly or deceptively the model treats others, would make this interesting. See "self-other overlap" in AI-safety work, and the persona-direction plan in the root README.
