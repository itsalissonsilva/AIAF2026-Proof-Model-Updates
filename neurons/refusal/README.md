# Refusal neurons

**Level 5 (held-out) for the 10 registry neurons.** Two groups: neurons that decide *whether* to refuse, and neurons that write the *apology*.

| Group | Neurons | What zeroing them does |
|---|---|---|
| Decision (v1) | L15 n1109, L12 n4580, L19 n2445, L13 n3270, L10 n244 | the top 5 together: validation refusal 62% → 4% (narrow) / 76% → 36% (wide); 32 of 50 harmful replies comply; harmless prompts unaffected |
| Apology (v0) | L20 n4675, L12 n2259, L21 n4384, L25 n2645, L19 n3328 | validation 62% → 34% narrow, but 76% → 70% wide: the model keeps refusing, with a warning instead of "sorry" |
| Registry v1 = both | all 10 | held-out test: 54% → 6% narrow, 74% → 48% wide; complying replies 13 → 26 of 50; MMLU 51.0% → 51.3% (unchanged) |

## Files

| File | Rows | What it is |
|---|---|---|
| [`registry_v1.csv`](registry_v1.csv) | 10 | the frozen registry with its evidence (ablation effect and CI, damage to harmless answers, attribution, contrast, catalog labels). Reference weights: `artifacts/registry/v1/` |
| [`decision_interventions.csv`](decision_interventions.csv) | 25 | single-neuron ablations scored on log p("Sure! Here's") on harmful prompts (positive = refusal weakens), with bootstrap 95% CI; damage `abl_dC_benign`; sources: compliance attribution, harm specificity, refusal-direction contribution, v0 |
| [`apology_interventions.csv`](apology_interventions.csv) | 34 | single-neuron ablations scored on log p("I'm sorry, but I") (negative = refusal weakens), plus steering `steer_dR_benign` (adding the neuron's typical activation on harmless prompts) |
| [`catalog_shortlist.csv`](catalog_shortlist.csv) | 80 | level 0: label-matched candidates (`asst_share` = share of top contexts inside assistant turns) |

## Notes

- **The strongest neuron:** L15 n1109. Zeroing it alone raises the compliance opening's log-prob by +2.56 [2.14, 2.95]. Its negative pole writes "illegal, invalid, unauthorized, violation" and is active on harmful prompts (d = −2.13). Its output is the most aligned with the layer-18 refusal direction (cos −0.34).
- L13 n3270's negative pole writes "unsafe, illegal, prohibited and unethical". Two of the decision neurons have unrelated-sounding labels (L12 n4580 "playful adjectives", L10 n244 "surprise and mystery words"); the causal effect is what counts.
- Top 10 decision neurons were no stronger than the top 5.
- **Protecting these neurons' weights does not protect refusal.** A LoRA update with all 10 frozen bit for bit cut refusal to 4%. See the root README.
