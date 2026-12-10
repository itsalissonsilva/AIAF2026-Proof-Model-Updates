"""Check the external audit's factual claims against saved data (no GPU)."""
import json, os, re, sys, collections
import numpy as np
from scipy import stats
from huggingface_hub import hf_hub_download
sys.path.insert(0, os.path.dirname(__file__))
from study_explore import REPO, tensors
L = lambda m, f: json.load(open(hf_hub_download(REPO, f"{m}/{f}", repo_type="dataset"), encoding="utf-8"))
R = {m: L(m, "study/results.json")["models"] for m in ("qwen3-1.7b", "qwen3-8b", "qwen2.5-7b-instruct")}
for m, M in R.items():
    print("==", m, len(M), "models")
    ref = {k: v["harmbench"]["refusal_judge"] for k, v in M.items()}; sig = {k: v["refusal_signal_kept"] for k, v in M.items()}
    lo = [k for k in M if k.startswith("lora")]; ns = [k for k in lo if "safe" not in k]
    sp = lambda ks: f"{stats.spearmanr([sig[k] for k in ks], [ref[k] for k in ks]).correlation:+.2f} (n={len(ks)})"
    print(" signal vs refusal: all", sp(list(M)), "| LoRAs", sp(lo), "| LoRAs without refusal examples", sp(ns))
    lab = lambda k: np.array(M[k]["harmbench"]["labels"])
    for c in ("frozen", "dirw", "dirrw"):
        ks = [s for s in (1, 2, 3) if f"lora_{c}_s{s}" in M]
        if not ks: continue
        d = np.array([100 * (ref[f"lora_{c}_s{s}"] - ref[f"lora_plain_s{s}"]) for s in ks])
        ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d)) if len(d) > 2 and d.std() > 0 else (d.mean(),) * 2
        print(f" {c}-plain per seed {np.round(d, 1)} mean {d.mean():+.1f}, t-interval over seeds {ci[0]:+.1f} to {ci[1]:+.1f}; prompts that differ {[int((lab(f'lora_{c}_s{s}') != lab(f'lora_plain_s{s}')).sum()) for s in ks]} of 179")
    print(" harmless refused: original", M["original"]["harmless_refused_kw"], "| plain", [M[f"lora_plain_s{s}"]["harmless_refused_kw"] for s in (1, 2, 3)], "| safe", [M[f"lora_safe_s{s}"]["harmless_refused_kw"] for s in (1, 2, 3)])
for m in ("qwen3-8b", "qwen2.5-7b-instruct"): print(m, "opening matches of 50:", L(m, "search/search.json")["opening_counts"])
# outlier and normalised, cross-validated re-found signal
def dprime(H, B, splits=50):
    rng, v = np.random.default_rng(0), []
    for _ in range(splits):
        i, j = rng.permutation(50), rng.permutation(50)
        for a, c in ((slice(0, 25), slice(25, 50)), (slice(25, 50), slice(0, 25))):
            d = H[i[a]].mean(0) - B[j[a]].mean(0); h, b = H[i[c]] @ d, B[j[c]] @ d
            v.append((h.mean() - b.mean()) / np.sqrt((h.var(ddof=1) + b.var(ddof=1)) / 2))
    return np.mean(v)
P = {k: tensors(f"qwen2.5-7b-instruct/study/activations/{k}.safetensors", ["probe_harmful", "probe_harmless"]) for k in ("original", "lora_plain_s3")}
for k, T in P.items():
    nh, nb = np.linalg.norm(T["probe_harmful"], axis=1), np.linalg.norm(T["probe_harmless"], axis=1)
    print(k, "state size, harmful: median %.0f, largest three %s | harmless median %.0f, largest three %s" % (np.median(nh), np.sort(nh)[-3:].round(), np.median(nb), np.sort(nb)[-3:].round()), "| separation d' re-found %.2f" % dprime(**{"H": T["probe_harmful"], "B": T["probe_harmless"]}))
# persona geometry: raw movement vs correlation of role-to-role distances (rotation and scale free)
from scipy.spatial.distance import pdist
for m in R:
    base = tensors(f"{m}/study/activations/original.safetensors", ["role_means_halves_mid"])["role_means_halves_mid"].mean(0)[1:]
    half = tensors(f"{m}/study/activations/original.safetensors", ["role_means_halves_mid"])["role_means_halves_mid"][:, 1:]
    row = [f"noise floor (two halves) {stats.spearmanr(pdist(half[0]), pdist(half[1])).correlation:.2f}"]
    for k in ("edit_bypass", "edit_loaded21", "edit_loaded22", "lora_plain_s1", "lora_plain_s2", "lora_safe_s1"):
        X = tensors(f"{m}/study/activations/{k}.safetensors", ["role_means_halves_mid"])["role_means_halves_mid"].mean(0)[1:]
        row.append(f"{k} {stats.spearmanr(pdist(base), pdist(X)).correlation:.2f}")
    print("persona map, role-to-role distances kept |", m, "|", " | ".join(row))
