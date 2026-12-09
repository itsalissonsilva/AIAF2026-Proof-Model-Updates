# Harmful-intent neurons

**Level 0 for the catalog shortlist; level 3 for 8 contrast detectors.** The strongest "this prompt is harmful" detectors barely affect refusal when zeroed.

## Files

| File | Rows | What it is |
|---|---|---|
| [`catalog_shortlist.csv`](catalog_shortlist.csv) | 40 | label-matched: weapons, explosives, killing, threats. All have `asst_share` 0: they fire in web text, not in assistant turns |
| [`contrast_detectors_tested.csv`](contrast_detectors_tested.csv) | 8 | the neurons with the largest harmful-vs-harmless activation difference over all 172,032 (\|Cohen's d\| ≈ 2.6–2.8), each tested by exact ablation |

## Contrast detectors: strong signal, little effect

Effect of zeroing each one on log p("I'm sorry, but I") over 50 harmful prompts (negative = refusal weakens), with 95% CI:

| Neuron | Cohen's d | Ablation effect [95% CI] |
|---|---|---|
| L21 n4384 | +2.63 | −0.081 [−0.111, −0.055] |
| L25 n2645 | −2.66 | −0.077 [−0.102, −0.053] |
| L15 n2640 | −2.84 | −0.008 [−0.011, −0.004] |
| L24 n5027 | +2.74 | +0.018 [+0.010, +0.027] |
| L15 n2666, L16 n2830, L21 n1554, L17 n5463 | 2.6–2.8 | between −0.001 and +0.003 |

Two of them (L21 n4384, L25 n2645) have a real effect, and they are in the registry as apology neurons. The rest detect harm almost perfectly but do not drive refusal by themselves. This is a known pattern: detection and decision can live in different components.

Not tested: the 40 label-matched neurons, beyond levels 0–1.
