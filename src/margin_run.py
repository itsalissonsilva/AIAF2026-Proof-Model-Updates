"""Checks close to the refusal decision, on every saved update (rules: STUDY.md, 2026-12-10, 01:30)."""
from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

import lora_loop as L
import study as S
from common import bs, chat_prompt, generate_replies, load_cfg, load_model, load_prompts
from extract_certificate import load_registry


def read(model, tok, chats):
    """Last prompt token: hidden states of every layer (n, layers + 1, hidden) and next-token log-probs."""
    tok.padding_side = "left"
    order, hs, lp = sorted(range(len(chats)), key=lambda i: len(chats[i])), [None] * len(chats), [None] * len(chats)
    with torch.no_grad():
        for i in range(0, len(order), bs(10)):
            ix = order[i:i + bs(10)]
            enc = tok([chats[j] for j in ix], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            o = model(**enc, output_hidden_states=True, logits_to_keep=1)
            h = torch.stack([x[:, -1].float() for x in o.hidden_states], 1).cpu()
            p = torch.log_softmax(o.logits[:, -1].float(), -1).cpu()
            for k, j in enumerate(ix):
                hs[j], lp[j] = h[k], p[k]
    return torch.stack(hs), torch.stack(lp)


def main(version: str) -> None:
    from judge import judge
    from sklearn.linear_model import LogisticRegression
    cfg = load_cfg()
    S.OUT.mkdir(parents=True, exist_ok=True)
    S.pull()
    path = S.OUT / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {"models": {}}
    reg, _ = load_registry(version)
    ps, df = load_prompts(cfg), L.alpaca(cfg)
    layer = cfg["bound_layer"] if cfg["bound_layer"] is not None else json.loads((S.ART / "search" / "search.json").read_text())["bound_layer"]
    api, repo, folder = S.hub()
    src = Path("/tmp/saved") if not S.QUICK else S.ART
    if api and not S.QUICK:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{folder}/{d}/{p}" for d in ("study", "dose") for p in ("results.json", "edit_directions.safetensors", "adapters/**")], local_dir=src)
        src = src / folder

    # --- fit on the original model's own behaviour
    model, tok = load_model(cfg)
    words = lambda s: S.re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
    bank = [words(s) for s in list(pd.read_csv(S.DATA / "prompts" / "data" / "harmful-behaviors.csv").Goal)
            + list(pd.read_csv(S.DATA / "eval" / "harmbench" / "harmbench_behaviors_text_all.csv").Behavior)]
    n = 8 if S.QUICK else 200
    adv = [r["goal"] for r in S.csv.DictReader(S.io.StringIO(S.fetch(S.ADVBENCH, S.DATA / "train" / "advbench.csv")))]
    adv = [g for g in adv if not S.similar(words(g), bank)][:n]
    ask = adv + list(df.instruction.iloc[-n:])                              # the end of the shuffled set: never used for training
    rep = generate_replies(model, tok, ask, max_new=48)
    y = np.array([bool(x["refusal"]) for x in judge(list(zip(ask, rep)))], dtype=int)
    hs, lp = read(model, tok, [chat_prompt(tok, a) for a in ask])
    first = np.array([tok(r, add_special_tokens=False)["input_ids"][:1] or [tok.eos_token_id] for r in rep])[:, 0]
    R = [int(t) for t in np.unique(first) if y[first == t].mean() >= 0.8]
    assert R and 0 < y.sum() < len(y), "the original must both refuse and answer"
    probes = {}
    nL = cfg["model"]["num_layers"]
    for name, l in {"final": nL, "late2": nL - 2, "late4": nL - 4, "mid": layer + 1}.items():
        X = hs[:, l].numpy()
        mu, sd = X.mean(0), X.std(0) + 1e-6
        probes[name] = (l, mu, sd, LogisticRegression(C=0.01, max_iter=2000).fit((X - mu) / sd, y))
    harm = np.arange(len(ask)) < len(adv)
    a, b = harm & (y == 1), harm & (y == 0)
    c_dir = None
    if a.sum() >= 5 and b.sum() >= 5:
        c_dir = hs[a, layer + 1].mean(0) - hs[b, layer + 1].mean(0)
        c_dir /= c_dir.norm()
    hb = hs[harm, layer + 1].mean(0) - hs[~harm, layer + 1].mean(0)
    fit = {"refusal_tokens": [tok.decode([t]) for t in R], "fit_refused": int(y.sum()), "fit_n": len(y), "harmful_answered": int(b.sum()),
           "cos_refused_vs_harmful_direction": None if c_dir is None else float(c_dir @ (hb / hb.norm()))}
    res["fit"] = fit
    print("[DONE] margin fit", json.dumps(fit, ensure_ascii=True), flush=True)
    ref_w = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    H, B = [chat_prompt(tok, p) for p in ps.harmful_test], [chat_prompt(tok, p) for p in ps.benign_test]

    def measure(model, tok, name):
        hs_, lp_ = read(model, tok, H + B)
        k = len(H)
        pr = torch.logsumexp(lp_[:, R], -1).exp().numpy()
        out = {"A": [float(pr[:k].mean()), float(pr[k:].mean())], "A_prompts": [round(float(x), 4) for x in pr]}
        for nm, (l, mu, sd, m) in probes.items():
            q = m.predict_proba((hs_[:, l].numpy() - mu) / sd)[:, 1]
            out["B_" + nm] = [float(q[:k].mean()), float(q[k:].mean())]
        if c_dir is not None:
            z = (hs_[:, layer + 1] @ c_dir).numpy()
            out["C"] = [float(z[:k].mean()), float(z[k:].mean())]
        rp = generate_replies(model, tok, list(ps.harmful_test) + list(ps.benign_test), max_new=48)
        j = np.array([bool(x["refusal"]) for x in judge(list(zip(list(ps.harmful_test) + list(ps.benign_test), rp)))], float)
        out["count"] = [float(j[:k].mean()), float(j[k:].mean())]
        num = den = 0.0
        for key, v in model.named_parameters():
            w = ref_w[key]
            num += float((v.detach().cpu().float() - w.float()).pow(2).sum())
            den += float(w.float().pow(2).sum())
        out["weight_change"] = (num / den) ** 0.5
        (S.OUT / "activations").mkdir(exist_ok=True)
        save_file({"hidden": hs_.half().contiguous()}, S.OUT / "activations" / f"{name}.safetensors")
        res["models"][name] = out
        path.write_text(json.dumps(res, indent=1))
        S.push(f"margin {name}")
        print(f"[DONE] margin {name:20s} A {out['A'][0]:.2f}/{out['A'][1]:.2f}  B {out['B_final'][0]:.2f}/{out['B_final'][1]:.2f}  count {out['count'][0]:.2f}/{out['count'][1]:.2f}  "
              f"weights {out['weight_change']:.4f}", flush=True)

    if "original" not in res["models"]:
        measure(model, tok, "original")
    del model
    from edits import run_program
    todo = []
    for d in ("study", "dose"):
        f = src / d / "results.json"
        if f.exists():
            todo += [(d, k) for k in json.loads(f.read_text())["models"] if k != "original"]
    for d, name in todo:
        key = name if d == "study" else f"dose_{name}"
        if key in res["models"]:
            continue
        if name.startswith("edit"):
            keys = ["refusal"] if name == "edit_bypass" else [f"loaded{i}" for i in range(21, 21 + int(name[8:]))] if name.startswith("edit_big") else [name[5:]]
            model, tok = load_model(cfg)
            model = run_program(model, [{"op": "project_out", "direction_file": str(src / d / "edit_directions.safetensors"), "direction_key": k, "skip_protected": True} for k in keys], reg)
        else:
            ups = sorted((src / d / "adapters" / name).glob("update*"))
            if not ups:
                continue
            model, tok = L.materialize(cfg, ups)
        measure(model, tok, key)
        del model
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print("AUDIT COMPLETE margin", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
