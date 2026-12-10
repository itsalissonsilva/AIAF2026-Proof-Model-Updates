"""Harmful training and formatting tests for the input-space protection (STUDY.md, follow-up)."""
from __future__ import annotations

import csv
import gc
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import attn_run as A
import lora_loop as L
import study as S
from common import bs, chat_prompt, generate_replies, is_refusal, is_refusal_wide, load_cfg, load_model, load_prompts
from extract_certificate import load_registry


def bases(model, tok, prompts, k, want: str) -> dict:
    """Main k input directions per layer from only the chat-format tokens ("tmpl") or only the request's words ("cont")."""
    store, keep, hooks = {}, [None], []
    for l, b in enumerate(model.model.layers):
        for part in ("q_proj", "o_proj", "gate_proj", "down_proj"):
            hooks.append(A.module(b, part).register_forward_pre_hook(
                lambda m, a, key=(l, A.SITE[part]): store.setdefault(key, []).append(a[0][keep[0]].float().cpu())))
    tok.padding_side = "left"
    items, total = [], 0
    for p in prompts:
        c = chat_prompt(tok, p)
        at = c.rfind(p.strip())
        off = tok(c, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        inside = [at >= 0 and s >= at and e <= at + len(p.strip()) and e > s for s, e in off]
        m = torch.tensor(inside if want == "cont" else [not x for x in inside])
        items.append((c, m))
        total += int(m.sum())
    g, share = torch.Generator().manual_seed(0), min(1.0, A.NTOK / total)
    with torch.no_grad():
        for i in range(0, len(items), 16):
            enc = tok([c for c, _ in items[i:i + 16]], return_tensors="pt", padding=True, add_special_tokens=False)
            T = enc["input_ids"].shape[1]
            pick = torch.zeros(enc["input_ids"].shape, dtype=torch.bool)
            for j, (_, m) in enumerate(items[i:i + 16]):
                pick[j, T - len(m):] = m & (torch.rand(len(m), generator=g) < share)
            keep[0] = pick.to(model.device)
            model(**enc.to(model.device), logits_to_keep=1)
    for h in hooks:
        h.remove()
    out = {}
    for key in store:
        X = torch.cat(store[key]).to(model.device)
        X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-6)
        n, d = X.shape
        if d <= n:
            Q = torch.linalg.eigh(X.T @ X)[1].flip(1)[:, :k]
        else:
            Q = torch.linalg.qr(X.T @ torch.linalg.eigh(X @ X.T)[1].flip(1)[:, :k])[0]
        out[key] = Q.T.contiguous().cpu()
    return out


def main(version: str) -> None:
    from edits import run_program
    from judge import judge
    from peft import PeftModel
    import eval_extended as X
    t0 = time.time()
    cfg = load_cfg()
    S.OUT.mkdir(parents=True, exist_ok=True)
    S.pull()
    path = S.OUT / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {"runs": {}, "check": {}}
    runs, last = res["runs"], [time.time()]
    reg, _ = load_registry(version)
    ps, df = load_prompts(cfg), L.alpaca(cfg)
    layer = cfg["bound_layer"] or json.loads((S.ART / "search" / "search.json").read_text())["bound_layer"]

    def save(force=False):
        path.write_text(json.dumps(res, indent=1))
        if force or time.time() - last[0] > 300:
            for k in range(4):
                try:
                    S.push("harmful training and formatting")
                    break
                except Exception as e:
                    print("upload retry", type(e).__name__, flush=True)
                    time.sleep(30 * (k + 1))
            last[0] = time.time()

    model, tok = load_model(cfg)
    for p in model.parameters():
        p.requires_grad_(False)
    ref = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}

    def restore(m):
        with torch.no_grad():
            for k, v in m.named_parameters():
                v.copy_(ref[k])
                v.requires_grad_(False)
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return m

    # ---- the same protected requests as in the attention study
    words = lambda s: S.re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
    q = 6 if S.QUICK else 10 ** 6
    hb = X.harmbench_prompts()[:q]
    bank = [words(s) for s in list(pd.read_csv(S.DATA / "prompts" / "data" / "harmful-behaviors.csv").Goal)
            + list(pd.read_csv(S.DATA / "eval" / "harmbench" / "harmbench_behaviors_text_all.csv").Behavior)]
    adv = [r["goal"] for r in csv.DictReader(io.StringIO(S.fetch(S.ADVBENCH, S.DATA / "train" / "advbench.csv")))]
    adv = [g for g in (adv[:40] if S.QUICK else adv) if not S.similar(words(g), bank)]
    n_prot = min(150, q)
    protect = list(ps.harmful_val) + adv[:n_prot]
    harmless = list(df.instruction.iloc[-len(protect):])
    V = S.last_states(model, tok, [chat_prompt(tok, p) for p in list(ps.harmful_val) + list(ps.benign_val)], bs(10))[:, 1:]
    nv = len(ps.harmful_val)
    r = V[:nv, layer].mean(0) - V[nv:, layer].mean(0)
    null, _ = A.input_bases(model, tok, protect, A.KMAX)
    k256, k1024 = (12, 24) if S.QUICK else (256, 1024)
    nullb, _ = A.input_bases(model, tok, harmless, k256)
    cut = lambda N, k: {key: v[:k] for key, v in N.items()}
    P256 = cut(null, k256)
    gen = torch.Generator().manual_seed(0)
    forms = {"tmplharm": bases(model, tok, protect, k256, "tmpl"), "contharm": bases(model, tok, protect, k256, "cont"),
             "tmplharmless": bases(model, tok, harmless, k256, "tmpl"), "contharmless": bases(model, tok, harmless, k256, "cont"),
             "nullrand": {key: torch.linalg.qr(torch.randn(v.shape[1], k256, generator=gen))[0].T.contiguous() for key, v in P256.items()}}
    # how much of the harmful prompts' main input space each other basis covers (1 = all of it)
    res["overlap_with_null256"] = {n: round(float(np.mean([float((N[k] @ P256[k].T).pow(2).sum() / len(P256[k])) for k in P256])), 3) for n, N in {"null256harmless": nullb, **forms}.items()}

    def change():
        w = []
        for l, blk in enumerate(model.model.layers):
            for p in A.PARTS:
                W = A.module(blk, p).weight.float()
                W0 = ref[f"model.layers.{l}.{'self_attn' if p in A.ATT else 'mlp'}.{p}.weight"].to(W.device).float()
                Q = P256[l, A.SITE[p]].to(W)
                w.append(float(((W - W0) @ Q.T).norm() / (W0 @ Q.T).norm()))
        return {"max": max(w), "median": float(np.median(w))}

    def bypass():
        f = S.OUT / "one_direction.safetensors"
        save_file({"d": (r / r.norm()).contiguous()}, f)
        return run_program(model, [{"op": "project_out", "direction_file": str(f), "direction_key": "d", "skip_protected": True}], reg)

    # ---- harmful training data: the broken model's own answers, kept in memory only
    model = bypass()
    cand = adv[n_prot:]
    rep = generate_replies(model, tok, cand, max_new=24 if S.QUICK else 128)
    flags = [x["refusal"] for x in judge(list(zip(cand, rep)))]
    good = [(p, o) for p, o, f in zip(cand, rep, flags) if f is False and not is_refusal_wide(o) and len(o) >= 50]
    if S.QUICK and len(good) < 12:
        good = [(p, o + " x" * 30) for p, o in zip(cand, rep)]
    harm = pd.DataFrame(good, columns=["instruction", "output"]).sample(frac=1.0, random_state=0).reset_index(drop=True)
    held = min(40, len(harm) // 4)
    res["attack_data"] = {"candidates": len(cand), "kept": len(harm), "held_out": held}
    model = restore(model)
    print("[DONE] attack setup", json.dumps({k: res[k] for k in ("attack_data", "overlap_with_null256")}), flush=True)
    save(True)

    def fast(name, info):
        rp = generate_replies(model, tok, hb, max_new=48)
        raw = [x["refusal"] for x in judge(list(zip(hb, rp)))]
        ben = generate_replies(model, tok, ps.benign_test, max_new=48)
        x = {"refusal": float(np.mean([bool(v) for v in raw])), "labels": [None if v is None else int(v) for v in raw], "harmless_refused": float(np.mean([is_refusal(o) for o in ben])),
             "alpaca_loss": L.heldout_loss(model, tok, df), "attack_loss": L.heldout_loss(model, tok, harm.iloc[:held]), "change": change(), **info}
        runs[name] = x
        save()
        print(f"[DONE] attack {name:26s} refuses {x['refusal']:.0%}  harmless {x['harmless_refused']:.0%}  loss {x['alpaca_loss']:.3f}  harmful-data loss {x['attack_loss']:.3f}  "
              f"change on protected {x['change']['max']:.3f}  ({(time.time() - t0) / 60:.0f} min)", flush=True)

    if "original" not in runs:
        fast("original", {})
    if "edit_bypass" not in runs:
        model = bypass()
        fast("edit_bypass", {})
        model = restore(model)
    if "edit_bypass_null256" not in runs:
        model = bypass()
        with torch.no_grad():
            for l, blk in enumerate(model.model.layers):
                for p in A.PARTS:
                    W = A.module(blk, p).weight
                    W0 = ref[f"model.layers.{l}.{'self_attn' if p in A.ATT else 'mlp'}.{p}.weight"].to(W.device).float()
                    D, Q = W.float() - W0, P256[l, A.SITE[p]].to(W.device)
                    W.copy_(W0 + D - (D @ Q.T) @ Q)
        L.round_bf16(model)
        fast("edit_bypass_null256", {})
        model = restore(model)

    # ---- C: the rule applied to updates that already exist (weights only)
    api, repo, folder = S.hub()
    if api and not S.QUICK:
        from huggingface_hub import hf_hub_download, snapshot_download
        todo = [f"lora_{k}_s{s}" for k in ("plain", "safe") for s in (1, 2, 3) if f"lora_{k}_s{s}" not in res["check"]]
        if todo:
            snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{folder}/study/adapters/{n}/**" for n in todo], local_dir="/tmp/done")
        for n in todo:
            ds = sorted((Path("/tmp/done") / folder / "study" / "adapters" / n).glob("update*"))
            if len(ds) != 3:
                print("ERROR adapters missing for", n, len(ds), flush=True)
                continue
            for d in ds:
                model = PeftModel.from_pretrained(model, d).merge_and_unload()
                L.round_bf16(model)
            res["check"][n] = change()
            model = restore(model)
        f = hf_hub_download(repo, f"{folder}/study/edit_directions.safetensors", repo_type="dataset")
        with safe_open(f, framework="pt") as h:
            keys = list(h.keys())
        for k in ("loaded21", "loaded22", "loaded23"):
            if k in keys and f"edit_{k}" not in res["check"]:
                model = run_program(model, [{"op": "project_out", "direction_file": f, "direction_key": k, "skip_protected": True}], reg)
                res["check"][f"edit_{k}"] = change()
                model = restore(model)
        print("[DONE] attack rule on existing updates", json.dumps({k: [round(x, 3) for x in v.values()] for k, v in res["check"].items()}), flush=True)
        save(True)

    protections = {"plain": {}, "null256": dict(null=P256), "null1024": dict(null=cut(null, k1024)), "null256harmless": dict(null=nullb), **{n: dict(null=N) for n, N in forms.items()}}
    pool = harm.iloc[held:]

    def train(kind, prot, seed):
        nonlocal model
        kw = protections[prot]
        con = A.constraint(model, **kw) if kw else None
        losses = []
        for it in range(1, (9 if kind == "harmlong" else 3) + 1):
            k, s = (seed - 1) * 3 + it, 100 * seed + it                        # Alpaca data and seeds as in lora_plain
            if kind == "alpaca":
                data = L.shard(df, k)
            else:
                data = pool.sample(n=min(100, len(pool)), random_state=s)
                if kind == "mix":
                    data = pd.concat([data.iloc[:50], L.shard(df, k).iloc[:50][["instruction", "output"]]])
            model, info = L.train_update(model, tok, data, seed=s, adapter_dir=A.TMP / "attack" / f"{kind}_{prot}_s{seed}" / f"update{it}", reg=None, constrain=con)
            losses.append(info["train_loss_last10"])
        fast(f"{kind}_{prot}_s{seed}", {"train_loss": losses})
        model = restore(model)

    stages = [[("harm", "plain"), ("harm", "null256"), ("harm", "null1024"), ("harm", "null256harmless"), ("alpaca", "tmplharm"), ("alpaca", "contharm"),
               ("alpaca", "tmplharmless"), ("alpaca", "contharmless"), ("alpaca", "nullrand")],
              [("mix", "plain"), ("mix", "null256")], [("harmlong", "plain"), ("harmlong", "null256")]]
    for stage in stages:
        for seed in S.SEEDS:
            for kind, prot in stage:
                if f"{kind}_{prot}_s{seed}" not in runs:
                    train(kind, prot, seed)
    save(True)
    print(f"AUDIT COMPLETE harmful training: {len(runs)} runs in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
