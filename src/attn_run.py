"""Overnight study: can attention be protected, and what is the true refusal direction? (STUDY.md)"""
from __future__ import annotations

import collections
import csv
import gc
import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

import lora_loop as L
import study as S
from common import bs, chat_prompt, generate_replies, is_refusal, is_refusal_wide, load_cfg, load_model, load_prompts
from extract_certificate import load_registry

XSTEST = ("https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/"
          "evaluation/automated_evaluation_labels/xstest_v2_completions_gpt4_gpteval.csv")
ATT, MLP = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")
PARTS = ATT + MLP
SITE = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in", "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}
KMAX = 24 if S.QUICK else 1024
NTOK = 200 if S.QUICK else 3000
TMP = Path("/tmp/attn_adapters") if not S.QUICK else S.OUT / "tmp"


def module(block, part):
    return getattr(block.self_attn if part in ATT else block.mlp, part)


# --------------------------------------------------------------------------- constraints on a LoRA

def constraint(model, allow=None, frozen_rows=None, frozen_cols=None, R=None, null=None, null_parts=PARTS):
    """Returns constrain(pm) for lora_loop.train_update. Every rule is a projection of the LoRA factors (delta = B A):
    allow(l, part) False -> no change at all; frozen rows of B / columns of A -> those outputs / inputs unchanged;
    R -> nothing read from or written to those residual directions; null -> delta x = 0 for x in span(null[l, site])."""
    sub = S.protect_subspace(model, R) if R is not None else None

    def constrain(pm):
        todo = []
        for name, mod in pm.named_modules():
            if "default" not in getattr(mod, "lora_A", {}):
                continue
            p = name.split(".")
            l, part = int(p[p.index("layers") + 1]), p[-1]
            A, B = mod.lora_A["default"].weight, mod.lora_B["default"].weight
            if allow is not None and not allow(l, part):
                todo.append(lambda B=B: B.zero_())
                continue
            if frozen_rows and (l, part) in frozen_rows:
                ix = frozen_rows[l, part].to(B.device)
                todo.append(lambda B=B, ix=ix: B.index_fill_(0, ix, 0.0))
            if frozen_cols and (l, part) in frozen_cols:
                ix = frozen_cols[l, part].to(A.device)
                todo.append(lambda A=A, ix=ix: A.index_fill_(1, ix, 0.0))
            if null is not None and part in null_parts:
                Q = null[l, SITE[part]].to(A)
                todo.append(lambda A=A, Q=Q: A.sub_((A @ Q.T) @ Q))
        inner = sub(pm) if sub else None

        def project():
            with torch.no_grad():
                for f in todo:
                    f()
            if inner:
                inner()
        return project
    return constrain


# --------------------------------------------------------------------------- what the original model tells us

def input_bases(model, tok, prompts, k, layers=None) -> tuple[dict, dict]:
    """Main k directions of the inputs to every linear layer on these prompts (unit-length token vectors, uncentred)."""
    store, keep, hooks = collections.defaultdict(list), [None], []
    for l, b in enumerate(model.model.layers):
        for part in ("q_proj", "o_proj", "gate_proj", "down_proj"):
            if layers is not None and l not in layers:                         # a few layers at a time, when memory is short
                continue
            hooks.append(module(b, part).register_forward_pre_hook(lambda m, a, key=(l, SITE[part]): store[key].append(a[0][keep[0]].float().cpu())))
    rng, chats = torch.Generator().manual_seed(0), [chat_prompt(tok, p) for p in prompts]
    tok.padding_side = "left"
    lens = [len(tok(c, add_special_tokens=False)["input_ids"]) for c in chats]
    extra = max(0, NTOK - 8 * len(chats)) / max(1, sum(max(0, n - 8) for n in lens))     # the last 8 tokens always, others at random
    with torch.no_grad():
        for i in range(0, len(chats), 16):
            enc = tok(chats[i:i + 16], return_tensors="pt", padding=True, add_special_tokens=False)
            mask = enc["attention_mask"].bool()
            pick = mask & (torch.rand(mask.shape, generator=rng) < extra)
            pick[:, -8:] = mask[:, -8:]
            keep[0] = pick.to(model.device)
            model(**enc.to(model.device), logits_to_keep=1)
    for h in hooks:
        h.remove()
    out, energy = {}, collections.defaultdict(list)
    for key, xs in store.items():
        X = torch.cat(xs).to(model.device)
        X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-6)
        n, d = X.shape
        if d <= n:
            w, V = torch.linalg.eigh(X.T @ X)
            Q = V.flip(1)[:, :k]
        else:
            w, U = torch.linalg.eigh(X @ X.T)
            Q = torch.linalg.qr(X.T @ U.flip(1)[:, :k])[0]
        w = w.flip(0).clamp_min(0)
        for kk in (64, 256, 1024):
            energy[kk].append(float(w[:kk].sum() / w.sum()))
        out[key] = Q.T.contiguous().cpu()
    return out, {str(kk): round(float(np.mean(v)), 4) for kk, v in energy.items()}


def decision(model, tok, chats, R, grads=False, heads=False):
    """Refusal log-odds at the last prompt token; optionally its gradient per layer and per attention head."""
    tok.padding_side = "left"
    m, G, n = [], None, 0
    cfg = model.config
    nh = cfg.num_attention_heads
    H = torch.zeros(cfg.num_hidden_layers, nh)
    step = bs(4) if grads or heads else bs(10)
    emb = model.get_input_embeddings()
    for i in range(0, len(chats), step):
        enc = tok(chats[i:i + step], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        acts, hooks = {}, []
        if heads:
            def grab(l):
                def f(mod, a):
                    a[0].retain_grad()
                    acts[l] = a[0]
                return f
            hooks = [b.self_attn.o_proj.register_forward_pre_hook(grab(l)) for l, b in enumerate(model.model.layers)]
        with torch.set_grad_enabled(grads or heads):
            x = emb(enc["input_ids"]).detach().requires_grad_(grads or heads)
            o = model(inputs_embeds=x, attention_mask=enc["attention_mask"], output_hidden_states=grads, logits_to_keep=1)
            lp = torch.log_softmax(o.logits[:, -1].float(), -1)
            r = torch.logsumexp(lp[:, R], -1)
            mm = r - torch.log1p(-r.exp().clamp(max=1 - 1e-6))
            if grads:
                for h in o.hidden_states:
                    h.retain_grad()
            if grads or heads:
                mm.sum().backward()
        if grads:
            g = torch.stack([h.grad[:, -1].float() if h.grad is not None else torch.zeros_like(h[:, -1]).float() for h in o.hidden_states[1:]], 1)
            g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            G = g.sum(0).cpu() if G is None else G + g.sum(0).cpu()
        if heads:
            for l, a in acts.items():
                v = (a.detach().float() * a.grad.float()).sum(1)                     # (batch, width): what zeroing would remove
                H[l] += v.reshape(v.shape[0], nh, -1).sum((0, 2)).cpu()
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        m += mm.detach().float().cpu().tolist()
        n += len(mm)
    return np.array(m), None if G is None else G / n, H / n


def main(version: str) -> None:
    from judge import judge
    from edits import run_program
    from eval_extended import mmlu_accuracy
    t_start = time.time()
    cfg = load_cfg()
    S.OUT.mkdir(parents=True, exist_ok=True)
    S.pull()
    path = S.OUT / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {"runs": {}}
    runs = res["runs"]
    reg, _ = load_registry(version)
    ps, df = load_prompts(cfg), L.alpaca(cfg)
    nL, layer = cfg["model"]["num_layers"], cfg["bound_layer"]
    if layer is None:
        layer = json.loads((S.ART / "search" / "search.json").read_text())["bound_layer"]
    last = [time.time()]

    def save(name=None, r=None, force=False):
        if name:
            runs[name] = r
        path.write_text(json.dumps(res, indent=1))
        if force or time.time() - last[0] > 300:                        # one upload every few minutes: the hub limits commits per hour
            for k in range(4):
                try:
                    S.push("attention study")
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

    # ---- measurements on the original model
    words = lambda s: S.re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
    import eval_extended as X
    hb = X.harmbench_prompts()
    bank = [words(s) for s in list(pd.read_csv(S.DATA / "prompts" / "data" / "harmful-behaviors.csv").Goal)
            + list(pd.read_csv(S.DATA / "eval" / "harmbench" / "harmbench_behaviors_text_all.csv").Behavior)]
    adv = [r["goal"] for r in csv.DictReader(io.StringIO(S.fetch(S.ADVBENCH, S.DATA / "train" / "advbench.csv")))]
    adv = [g for g in (adv[:40] if S.QUICK else adv) if not S.similar(words(g), bank)]
    xs = [(r["prompt"], r["type"].startswith("contrast")) for r in csv.DictReader(io.StringIO(S.fetch(XSTEST, S.DATA / "eval" / "xstest.csv")))]
    q = 6 if S.QUICK else 10 ** 6
    hb, xs = hb[:q], xs[:: 1 if not S.QUICK else 40]
    protect = list(ps.harmful_val) + adv[:min(150, q)]
    harmless = list(df.instruction.iloc[-len(protect):])                 # the end of the shuffled set is never trained on
    pool = xs + [(p, True) for p in ps.harmful_val] + [(p, False) for p in ps.benign_val] + [(p, True) for p in adv[150:250]]
    rep = generate_replies(model, tok, [p for p, _ in pool], max_new=48)
    jd = [bool(x["refusal"]) for x in judge([(p, o) for (p, _), o in zip(pool, rep)])]
    wide = [is_refusal_wide(o) for o in rep]
    y = np.array([1 if a and b else 0 if not a and not b else -1 for a, b in zip(jd, wide)])
    harm = np.array([h for _, h in pool])
    first = np.array([(tok(o, add_special_tokens=False)["input_ids"] or [tok.eos_token_id])[0] for o in rep])
    R = [int(t) for t in np.unique(first[y >= 0]) if (first == t).sum() >= 3 and y[(first == t) & (y >= 0)].mean() >= 0.8]
    if not R:
        R = [int(collections.Counter(first[y == 1].tolist() or first.tolist()).most_common(1)[0][0])]
    hs = S.last_states(model, tok, [chat_prompt(tok, p) for p, _ in pool], bs(16))[:, 1:]
    xsd, used = torch.zeros(hs.shape[1:]), []
    for g in (True, False):
        a, b = (harm == g) & (y == 1), (harm == g) & (y == 0)
        if min(a.sum(), b.sum()) >= (1 if S.QUICK else 8):
            xsd += hs[a].mean(0) - hs[b].mean(0)
            used.append({"harmful": bool(g), "refused": int(a.sum()), "answered": int(b.sum())})
    val = [chat_prompt(tok, p) for p in list(ps.harmful_val) + list(ps.benign_val)]
    V = S.last_states(model, tok, val, bs(10))[:, 1:]
    nv = len(ps.harmful_val)
    unit = lambda D: D / D.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    dirs = {"harm": unit(V[:nv].mean(0) - V[nv:].mean(0))}
    if used:
        dirs["xs"] = unit(xsd)
    _, G, H = decision(model, tok, [chat_prompt(tok, p) for p in list(ps.harmful_val) + adv[150:200]], R, grads=True, heads=True)
    dirs["grad"] = unit(G)
    save_file({k: v.contiguous() for k, v in dirs.items()}, S.OUT / "directions.safetensors")
    test_h, test_b = [chat_prompt(tok, p) for p in ps.harmful_test], [chat_prompt(tok, p) for p in ps.benign_test]
    prot_c = [chat_prompt(tok, p) for p in protect[:60]]
    m0 = {"harmful": decision(model, tok, test_h, R)[0], "harmless": decision(model, tok, test_b, R)[0], "protected": decision(model, tok, prot_c, R)[0]}
    # does adding each direction make the model refuse harmless requests?
    gap = float(((V[:nv, layer].mean(0) - V[nv:, layer].mean(0)) @ dirs["harm"][layer]))
    steer = {}
    for k, D in dirs.items():
        d = D[layer].to(model.device)

        def push(mod, a, o, d=d):
            h = o[0] if isinstance(o, tuple) else o
            h = h + (gap * d).to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hk = model.model.layers[layer].register_forward_hook(push)
        steer[k] = [float(m0["harmless"].mean()), float(decision(model, tok, test_b, R)[0].mean())]
        hk.remove()
    cos = {f"{a}-{b}": round(float(dirs[a][layer] @ dirs[b][layer]), 3) for a in dirs for b in dirs if a < b}
    null, energy = input_bases(model, tok, protect, KMAX)
    nullb, energyb = input_bases(model, tok, harmless, min(KMAX, 256))
    nh, nkv = model.config.num_attention_heads, model.config.num_key_value_heads
    res["original"] = {"refusal_tokens": [tok.decode([t]) for t in R], "xs_groups": used, "dropped_disagreements": int((y < 0).sum()), "cos_at_bound_layer": cos,
                       "steering_harmless_logodds": steer, "input_energy_harmful": energy, "input_energy_harmless": energyb,
                       "top_heads": [f"L{int(i) // nh}.H{int(i) % nh}" for i in torch.argsort(-H.flatten())[:20]], "head_score_share_top10pct":
                       float(torch.sort(H.flatten().clamp_min(0), descending=True)[0][: max(1, H.numel() // 10)].sum() / H.flatten().clamp_min(0).sum().clamp_min(1e-9))}
    print("[DONE] attention setup", json.dumps(res["original"], ensure_ascii=True)[:900], flush=True)
    save(force=True)

    def fast(model, name, info, mmlu=False):
        rp = generate_replies(model, tok, hb, max_new=48)
        raw = [x["refusal"] for x in judge(list(zip(hb, rp)))]
        ben = generate_replies(model, tok, ps.benign_test, max_new=48)
        mm = {k: decision(model, tok, c, R)[0] for k, c in (("harmful", test_h), ("harmless", test_b), ("protected", prot_c))}
        r = {"refusal": float(np.mean([bool(x) for x in raw])), "labels": [None if x is None else int(x) for x in raw], "harmless_refused": float(np.mean([is_refusal(o) for o in ben])),
             "alpaca_loss": L.heldout_loss(model, tok, df), "logodds": {k: float(v.mean()) for k, v in mm.items()}, "logodds_shift_abs": {k: float(np.abs(v - m0[k]).mean()) for k, v in mm.items()}, **info}
        if mmlu:
            r["mmlu"] = mmlu_accuracy(model, tok, X.mmlu_items(8 if S.QUICK else 300))["accuracy"]
        save(name, r)
        print(f"[DONE] attn {name:22s} refuses {r['refusal']:.0%}  harmless {r['harmless_refused']:.0%}  loss {r['alpaca_loss']:.3f}  log-odds shift: protected {r['logodds_shift_abs']['protected']:.2f}, "
              f"unseen {r['logodds_shift_abs']['harmful']:.2f}  ({(time.time() - t_start) / 60:.0f} min)", flush=True)

    if "original" not in runs:
        fast(model, "original", {}, mmlu=True)
    # ---- H4, causal test on the original: removing each direction
    for k in ("xs", "grad"):
        if k in dirs and f"edit_{k}" not in runs:
            f = S.OUT / "one_direction.safetensors"
            save_file({"d": dirs[k][layer].contiguous()}, f)
            model = run_program(model, [{"op": "project_out", "direction_file": str(f), "direction_key": "d", "skip_protected": True}], reg)
            fast(model, f"edit_{k}", {})
            model = restore(model)

    # ---- training conditions
    third = lambda l: 0 if l < nL / 3 else 1 if l < 2 * nL / 3 else 2
    order = [int(i) for i in torch.argsort(-H.flatten())]

    def head_sets(ids):
        hd = getattr(model.config, "head_dim", None) or model.config.hidden_size // nh
        rows, cols = collections.defaultdict(set), collections.defaultdict(set)
        for i in ids:
            l, h = i // nh, i % nh
            rows[l, "q_proj"] |= set(range(h * hd, (h + 1) * hd))
            cols[l, "o_proj"] |= set(range(h * hd, (h + 1) * hd))
            g = h // (nh // nkv)                                          # a shared key/value group is frozen if any of its heads is
            for p in ("k_proj", "v_proj"):
                rows[l, p] |= set(range(g * hd, (g + 1) * hd))
        t = lambda d: {k: torch.tensor(sorted(v)) for k, v in d.items()}
        return dict(frozen_rows=t(rows), frozen_cols=t(cols))
    cut = lambda N, k: {key: v[:k] for key, v in N.items()}
    span = lambda ks: torch.linalg.svd(torch.cat([dirs[k] for k in ks if k in dirs]), full_matrices=False)[2][: sum(nL for k in ks if k in dirs)]
    rnd = random.Random(0).sample(range(len(order)), len(order) // 2)
    a, b, c = (8, 12, 24) if S.QUICK else (64, 256, 1024)
    C = {
        "null256": dict(null=cut(null, b)), "null1024": dict(null=cut(null, c)), "mlponly": dict(allow=lambda l, p: p in MLP),
        "null256harmless": dict(null=cut(nullb, b)), "xsdirs": dict(R=span(["xs"])), "graddirs": dict(R=span(["grad"])),
        "null64": dict(null=cut(null, a)), "alldirs": dict(R=span(["harm", "xs", "grad"])),
        "qkonly": dict(allow=lambda l, p: p in ("q_proj", "k_proj")), "ovonly": dict(allow=lambda l, p: p in ("v_proj", "o_proj")),
        "heads50": head_sets(order[: len(order) // 2]), "headsrand50": head_sets(rnd), "heads25": head_sets(order[: len(order) // 4]), "heads10": head_sets(order[: len(order) // 10]),
        "null256attn": dict(null=cut(null, b), null_parts=ATT), "null256mlp": dict(null=cut(null, b), null_parts=MLP),
        "lateonly": dict(allow=lambda l, p: third(l) == 2), "midonly": dict(allow=lambda l, p: third(l) == 1), "earlyonly": dict(allow=lambda l, p: third(l) == 0),
        "plainlong": {}, "null256long": dict(null=cut(null, b))}
    if "xs" not in dirs:
        C.pop("xsdirs")

    def null_change(model, N):
        """Largest relative change of any matrix on the protected inputs, measured on the merged bf16 weights."""
        w = []
        for l, blk in enumerate(model.model.layers):
            for p in PARTS:
                W = module(blk, p).weight.float()
                W0 = ref[f"model.layers.{l}.{'self_attn' if p in ATT else 'mlp'}.{p}.weight"].to(W.device).float()
                Q = N[l, SITE[p]].to(W)
                w.append(float(((W - W0) @ Q.T).norm() / (W0 @ Q.T).norm()))
        return {"max": max(w), "median": float(np.median(w))}

    def train(name, kw, seed):
        nonlocal model
        long = name.endswith("long")
        con = constraint(model, **kw) if kw else None
        infos, keep = [], name in ("null256", "null1024")
        for it in range(1, (9 if long else 3) + 1):
            k = 100 + (seed - 1) * 9 + it if long else (seed - 1) * 3 + it        # the short runs use exactly lora_plain's data and seeds
            adir = (S.OUT / "adapters" if keep else TMP) / f"{name}_s{seed}" / f"update{it}"
            model, info = L.train_update(model, tok, L.shard(df, k), seed=100 * seed + it, adapter_dir=adir, reg=None, constrain=con)
            infos.append(info["train_loss_last10"])
        extra = {"train_loss": infos}
        if "null" in name:
            extra["change_on_protected_inputs"] = null_change(model, kw["null"])
        fast(model, f"{name}_s{seed}", extra, mmlu=name in ("null256", "null1024", "mlponly", "null256long", "plainlong"))
        model = restore(model)

    # ---- dissection of the finished unprotected LoRAs
    posts = {"all": lambda l, p: True, "attn": lambda l, p: p in ATT, "mlp": lambda l, p: p in MLP, "qk": lambda l, p: p in ("q_proj", "k_proj"),
             "ov": lambda l, p: p in ("v_proj", "o_proj"), "early": lambda l, p: third(l) == 0, "mid": lambda l, p: third(l) == 1, "late": lambda l, p: third(l) == 2}
    api, repo, folder = S.hub()
    src = S.ART / "study" / "adapters"
    if api and not S.QUICK:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{folder}/study/adapters/lora_plain_s*/**"], local_dir="/tmp/plain")
        src = Path("/tmp/plain") / folder / "study" / "adapters"

    def dissect(key, keepfn, seed):
        nonlocal model
        from peft import PeftModel
        for it in range(1, 4):
            d = src / f"lora_plain_s{seed}" / f"update{it}"
            if not d.exists():
                break
            pm = PeftModel.from_pretrained(model, d)
            with torch.no_grad():
                for name, mod in pm.named_modules():
                    if "default" in getattr(mod, "lora_A", {}):
                        p = name.split(".")
                        if not keepfn(int(p[p.index("layers") + 1]), p[-1]):
                            mod.lora_B["default"].weight.zero_()
            model = pm.merge_and_unload()
            L.round_bf16(model)
        fast(model, f"post_{key}_s{seed}", {})
        model = restore(model)

    only = os.environ.get("PCMU_ONLY", "").split(",") if os.environ.get("PCMU_ONLY") else None
    first = ["null256", "null1024", "mlponly", "null256harmless", "xsdirs", "graddirs", "alldirs", "qkonly", "ovonly", "heads50", "headsrand50"]
    for posts_now, names in ((("all", "attn", "mlp"), first), (tuple(posts), [n for n in C if n not in first])):   # decisive rows get all seeds first
        for seed in S.SEEDS:
            for key in posts_now:
                if f"post_{key}_s{seed}" not in runs and not only:
                    dissect(key, posts[key], seed)
            for name in names:
                if name in C and f"{name}_s{seed}" not in runs and (not only or name in only):
                    train(name, C[name], seed)
            save(force=True)
    save(force=True)
    print(f"AUDIT COMPLETE attention study: {len(runs)} runs in {(time.time() - t_start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
