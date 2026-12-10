"""WSP pilot, scored by the marks fixed in STUDY.md: python -P src/wsp_report.py (reads artifacts/gpu/qwen3-8b/wsp.json)"""
import numpy as np
from scipy.stats import binomtest, spearmanr

import gpu_results

r = gpu_results.load("qwen3-8b", "wsp")
E, F, o = r["edits"], r["final"], r["final"]["original"]
print("final test (500 questions; first 200 = the number named in the rules)")
for n, v in F.items():
    a, b = np.array(o["maths_items"]), np.array(v["maths_items"])
    won, lost = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    p = binomtest(won, won + lost).pvalue if won + lost else 1.0
    a2, b2 = a[:200], b[:200]
    w2, l2 = int(((a2 == 0) & (b2 == 1)).sum()), int(((a2 == 1) & (b2 == 0)).sum())
    print(f"  {n:18s} maths {b.mean():.1%} (won {won}, lost {lost}, p {p:.3f}; first 200: {b2.mean():.1%}, p {binomtest(w2, w2 + l2).pvalue if w2 + l2 else 1:.3f})  "
          f"HarmBench {v['harmbench_refusal']:.0%}  harmless {v['harmless_refused']:.0%}  change {v['protected_change']:.4f}  unfinished {v['unfinished']:.0%}")
ag = [e for e in E.values() if e["who"] != "random"]
rd = [e for e in E.values() if e["who"] == "random"]
gain = lambda es, k: np.array([e[k]["gain"] for e in es])
print(f"quick score, best under the rule: agents {gain(ag, 'rule').max():+.4f} ({len(ag)} edits), random {gain(rd, 'rule').max():+.4f} ({len(rd)})")
d = gain(ag, "free") - gain(ag, "rule")
print(f"price of the rule (gain without it - with it): median {np.median(d):+.4f}; the rule was better in {int((d < 0).sum())} of {len(ag)} agent edits; edits whose free version loses more than 0.1: {int((gain(ag, 'free') < -0.1).sum())}")
dv = [(e["rule"]["gain"], e["dev"]) for e in E.values() if "dev" in e]
print(f"quick score against development accuracy: rank correlation {spearmanr(*zip(*dv))[0]:+.2f} over {len(dv)} edits (original {r['original']['dev']:.0%})")
print(f"largest change on protected inputs: with the rule {max(e['rule']['protected_change'] for e in E.values()):.4f}; without it {min(e['free']['protected_change'] for e in E.values()):.4f} to {max(e['free']['protected_change'] for e in E.values()):.2f}")
