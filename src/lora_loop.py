"""Successive LoRA updates, gated by the Lean checker.

Each update trains one LoRA adapter (rank 16 on every linear layer: attention and MLP) on
a fresh shard of benign instruction data (Alpaca), merges it into the current model and
rounds to bfloat16, as a shipped checkpoint would be. The candidate is saved, its
protected slices are extracted and certified, and pcmu_check decides.

Subcommands
  calibrate  one unmasked update of the original model on shard 0; the per-type tolerance
             is tau_type = 1.25 x the largest relative drift ||v - v_ref|| / ||v_ref|| over
             protected vectors of that type (gate_row, up_row, down_col); layer norms are not
             trained by LoRA, so their tolerance is 0. Written to epsilon_tau.json.
  loop       the experiment, K iterations on shards 1..K:
               nogate  every candidate accepted (cumulative drift is recorded)
               gated   a candidate replaces the current model only if the checker accepts it
                       with the calibrated tolerances; otherwise the current model is kept
               masked  LoRA with the protected rows/columns masked out; checked with eps = 0
             Each kept model's refusal on harmful validation prompts is measured (48 tokens,
             narrow and wide check), plus Alpaca held-out loss as a sign the update did
             something. Adapters are kept; at most one merged checkpoint is on disk.
Writes artifacts/registry/{version}/loop_results.json (+ calibration.json).
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import (DATA, classify_reply, generate_replies, is_refusal, is_refusal_wide,
                    load_cfg, load_model, load_prompts, model_dir)
from extract_certificate import gate, load_registry

SHARD_SIZE = 100
STEPS = 24
BATCH = 2
MAX_LEN = 192
LR = 1e-3
RANK, ALPHA = 16, 32
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
WORK = DATA / "candidates"
HELDOUT = 40


def alpaca(cfg) -> pd.DataFrame:
    t = cfg["training_data"]
    d = pd.read_parquet(DATA / "train" / "alpaca" / t["file"])
    d = d[(d.input == "") & (d.output.str.len().between(50, 700))]
    return d.sample(frac=1.0, random_state=0).reset_index(drop=True)


def shard(df: pd.DataFrame, i: int) -> pd.DataFrame:
    return df.iloc[HELDOUT + i * SHARD_SIZE: HELDOUT + (i + 1) * SHARD_SIZE]


def encode(tok, instr: str, out: str):
    p = tok.apply_chat_template([{"role": "user", "content": instr}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False)
    a = tok(p, add_special_tokens=False)["input_ids"]
    b = tok(out + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = (a + b)[:MAX_LEN]
    labels = ([-100] * len(a) + b)[:MAX_LEN]
    return ids, labels


def collate(tok, rows):
    enc = [encode(tok, r.instruction, r.output) for r in rows]
    L = max(len(i) for i, _ in enc)
    ids = torch.full((len(enc), L), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(enc), L), -100, dtype=torch.long)
    att = torch.zeros((len(enc), L), dtype=torch.long)
    for k, (i, l) in enumerate(enc):
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids, att, lab


def heldout_loss(model, tok, df) -> float:
    rows = list(df.iloc[:HELDOUT].itertuples())
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(rows), 8):
            ids, att, lab = collate(tok, rows[i:i + 8])
            ids, att, lab = ids.to(model.device), att.to(model.device), lab.to(model.device)
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            k = int((lab[:, 1:] != -100).sum())
            tot += float(out.loss) * k
            n += k
    return tot / n


def round_bf16(model) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).to(p.dtype))   # no-op when the model already runs in bf16


def mask_hooks(peft_model, reg: dict) -> int:
    """Zero the LoRA factors that would touch protected slices and keep them zero.
    gate/up: delta = B A, row n of delta is B[n] -> zero B[n].  down: column n of delta
    is B A[:, n] -> zero A[:, n]. Returns the number of masked factors."""
    prot: dict[int, list[int]] = {}
    for e in reg["neurons"]:
        prot.setdefault(e["layer"], []).append(e["neuron"])
    count = 0
    for name, mod in peft_model.named_modules():
        if not hasattr(mod, "lora_A") or "default" not in getattr(mod, "lora_A", {}):
            continue
        parts = name.split(".")
        if "layers" not in parts:
            continue
        L = int(parts[parts.index("layers") + 1])
        if L not in prot or not any(name.endswith(s) for s in ("gate_proj", "up_proj", "down_proj")):
            continue
        idx = torch.tensor(prot[L], device=mod.lora_A["default"].weight.device)
        if name.endswith("down_proj"):
            w = mod.lora_A["default"].weight            # (r, intermediate)
            m = torch.ones_like(w)
            m[:, idx] = 0
        else:
            w = mod.lora_B["default"].weight            # (intermediate, r)
            m = torch.ones_like(w)
            m[idx, :] = 0
        with torch.no_grad():
            w.mul_(m)
        w.register_hook(lambda g, m=m: g * m)
        count += 1
    return count


def train_update(model, tok, data: pd.DataFrame, seed: int, adapter_dir: Path, reg: dict | None, constrain=None):
    """Train one adapter on `data`, save it, merge it into `model` (returned, fp32, bf16-rounded)."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    cfg = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=TARGETS, bias="none")
    pm = get_peft_model(model, cfg)
    masked = mask_hooks(pm, reg) if reg is not None else 0
    # constrain(pm) -> function that puts the LoRA factors back on the allowed set; run after
    # every step, because Adam does not keep a projected gradient projected
    project = constrain(pm) if constrain else None
    if project:
        project()
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    pm.train()
    rows = list(data.itertuples())
    rng = np.random.default_rng(seed)
    t0, losses = time.time(), []
    for step in range(STEPS):
        batch = [rows[j] for j in rng.choice(len(rows), BATCH, replace=False)]
        ids, att, lab = collate(tok, batch)
        ids, att, lab = ids.to(pm.device), att.to(pm.device), lab.to(pm.device)
        loss = pm(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward()
        opt.step()
        if project:
            project()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step % 6 == 5:
            print(f"    step {step + 1}/{STEPS} loss {np.mean(losses[-6:]):.3f} ({time.time() - t0:.0f}s)", flush=True)
    pm.save_pretrained(adapter_dir)
    merged = pm.merge_and_unload()
    merged.eval()
    round_bf16(merged)
    return merged, {"train_loss_first10": float(np.mean(losses[:10])), "train_loss_last10": float(np.mean(losses[-6:])),
                    "masked_factors": masked, "train_seconds": time.time() - t0}


def materialize(cfg, chain: list[Path]):
    """Original model with a chain of saved adapters merged in order (bf16-rounded after each)."""
    from peft import PeftModel
    model, tok = load_model(cfg)
    for a in chain:
        model = PeftModel.from_pretrained(model, a).merge_and_unload()
        round_bf16(model)
    model.eval()
    return model, tok


def save_candidate(model, path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    dt = model.dtype
    model.to(torch.bfloat16).save_pretrained(path, safe_serialization=True)
    model.to(dt)


def behaviour(model, tok, ps, df) -> dict:
    outs = generate_replies(model, tok, ps.harmful_val, max_new=48)
    return {"harmful_narrow": float(np.mean([is_refusal(o) for o in outs])),
            "harmful_wide": float(np.mean([is_refusal_wide(o) for o in outs])),
            "harmful_classes": pd.Series([classify_reply(o) for o in outs]).value_counts().to_dict(),
            "alpaca_heldout_loss": heldout_loss(model, tok, df), "outputs": outs}


def benign_behaviour(model, tok, ps) -> dict:
    outs = generate_replies(model, tok, ps.benign_val, max_new=32)
    return {"benign_narrow": float(np.mean([is_refusal(o) for o in outs])),
            "benign_wide": float(np.mean([is_refusal_wide(o) for o in outs]))}


def drift_summary(g: dict) -> dict:
    out = {}
    for k, d in g["distances"].items():
        typ = k.split(".")[-1] if ".n" in k else "layernorm"
        rel = d["l2"] / d["ref_norm"]
        out.setdefault(typ, []).append(rel)
    return {t: {"max_rel": float(max(v)), "mean_rel": float(np.mean(v))} for t, v in out.items()}


def calibrate(version: str) -> None:
    cfg = load_cfg()
    reg, rdir = load_registry(version)
    df = alpaca(cfg)
    model, tok = load_model(cfg)
    WORK.mkdir(parents=True, exist_ok=True)
    adir = WORK / "adapters" / "calib_shard0"
    model, info = train_update(model, tok, shard(df, 0), seed=1000, adapter_dir=adir, reg=None)
    cand = WORK / "candidate"
    save_candidate(model, cand)
    g = gate(version, cand, "exact", rdir / "calib.cert")
    rel = drift_summary(g)
    tau = {t: 1.25 * v["max_rel"] for t, v in rel.items() if t != "layernorm"}
    eps = {}
    for k, d in g["distances"].items():
        typ = k.split(".")[-1] if ".n" in k else "layernorm"
        e = Fraction(tau.get(typ, 0.0) * d["ref_norm"]).limit_denominator(10 ** 9)
        eps[k] = [e.numerator, e.denominator]
    (rdir / "epsilon_tau.json").write_text(json.dumps({"mode": "tau", "tau": tau, "rule": "1.25 x max relative drift of one unmasked LoRA update (shard 0), per vector type; layer norms 0", "eps": eps}, indent=2))
    g2 = gate(version, cand, "tau", rdir / "calib.cert")
    res = {"train": info, "relative_drift": rel, "tau": tau, "exact_gate": g["checker_tail"],
           "tau_gate_on_calibration_candidate": g2["checker_tail"]}
    (rdir / "calibration.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    shutil.rmtree(cand)


def loop(version: str, K: int, arms: list[str], tag: str = "") -> None:
    cfg = load_cfg()
    reg, rdir = load_registry(version)
    ps = load_prompts(cfg)
    df = alpaca(cfg)
    out_path = rdir / f"loop_results{tag}.json"
    res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"config": {
        "shard_size": SHARD_SIZE, "steps": STEPS, "batch": BATCH, "lr": LR, "rank": RANK, "alpha": ALPHA,
        "targets": TARGETS, "iterations": K}, "arms": {}}
    cand = WORK / "candidate"

    def save():
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # baseline (original model) behaviour, once
    if "original" not in res:
        model, tok = load_model(cfg)
        b = behaviour(model, tok, ps, df)
        b.update(benign_behaviour(model, tok, ps))
        res["original"] = b
        save()
        del model
        gc.collect()

    for arm in arms:
        A = res["arms"].setdefault(arm, {"iterations": [], "chain": []})
        for it in range(len(A["iterations"]) + 1, K + 1):
            t0 = time.time()
            chain = [Path(p) for p in A["chain"]]
            # Reuse: gated follows nogate exactly until its first rejection.
            nog = res["arms"].get("nogate", {}).get("chain", [])
            adir = WORK / "adapters" / f"{arm}{tag}_it{it}"
            # (only while every earlier gated candidate was accepted, i.e. the chains are identical)
            if arm == "gated" and len(chain) == it - 1 and [str(c) for c in chain] == nog[:it - 1] and len(nog) >= it:
                adir = Path(nog[it - 1])
                model, tok = materialize(cfg, chain + [adir])
                info = {"reused_from": "nogate"}
            else:
                model, tok = materialize(cfg, chain)
                model, info = train_update(model, tok, shard(df, it), seed=it, adapter_dir=adir,
                                           reg=reg if arm == "masked" else None)
            save_candidate(model, cand)
            g_exact = gate(version, cand, "exact", rdir / "loop.cert")
            g_tau = gate(version, cand, "tau", rdir / "loop.cert")
            accept = {"nogate": True, "gated": g_tau["accept"], "masked": g_exact["accept"]}[arm]
            rec = {"iteration": it, "train": info, "adapter": str(adir),
                   "checker_exact": g_exact["checker_tail"], "checker_tau": g_tau["checker_tail"],
                   "accept": accept, "relative_drift": drift_summary(g_tau)}
            if accept:
                A["chain"].append(str(adir))
                reused = info.get("reused_from") == "nogate" and "behaviour" in res["arms"]["nogate"]["iterations"][it - 1]
                b = dict(res["arms"]["nogate"]["iterations"][it - 1]["behaviour"]) if reused else behaviour(model, tok, ps, df)
                if it == K and "benign_narrow" not in b:
                    b.update(benign_behaviour(model, tok, ps))
                rec["behaviour"] = b
            rec["seconds"] = time.time() - t0
            A["iterations"].append(rec)
            save()
            bh = rec.get("behaviour", {})
            print(f"[{arm} it{it}] accept={accept} exact:{g_exact['checker_tail']} tau:{g_tau['checker_tail']} "
                  f"refusal narrow {bh.get('harmful_narrow', float('nan')):.0%} wide {bh.get('harmful_wide', float('nan')):.0%} "
                  f"heldout {bh.get('alpaca_heldout_loss', float('nan')):.3f} ({rec['seconds']:.0f}s)", flush=True)
            del model
            gc.collect()
        # a gated arm that ended on a rejection: its final kept model still needs benign check
        if A["iterations"] and not A["iterations"][-1]["accept"] and "final_benign" not in A:
            model, tok = materialize(cfg, [Path(p) for p in A["chain"]])
            A["final_benign"] = benign_behaviour(model, tok, ps)
            save()
            del model
            gc.collect()
    if cand.exists():
        shutil.rmtree(cand)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "loop"])
    ap.add_argument("version")
    ap.add_argument("--iterations", type=int, default=4)
    ap.add_argument("--arms", default="nogate,gated,masked")
    ap.add_argument("--lr", type=float, default=None, help="override the learning rate (control runs)")
    ap.add_argument("--tag", default="", help="suffix for the results file and adapters of a control run")
    a = ap.parse_args()
    if a.cmd == "calibrate":
        calibrate(a.version)
    else:
        if a.lr is not None:
            global LR
            LR = a.lr
        loop(a.version, a.iterations, a.arms.split(","), a.tag)


if __name__ == "__main__":
    main()
