"""GPU side of the weight-space programming pilot (rules: STUDY.md).

  prep            measures the original model; writes what the agents may know
  run <minutes>   scores the agents' edits round by round, then the final test, inside the given time
Agents are called from another machine: their edits arrive, and scores leave, as files in the
private results repo (or, in rehearsal, in a local folder). No API key is ever on this machine.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import study as S
import wsp_edit as W
import wsp_maths as M
from common import chat_prompt, generate_replies, is_refusal, load_cfg, load_model, load_prompts

Q = S.QUICK
N_FIT, N_QUICK, N_DEV, N_TEST, CAP_DEV, CAP_TEST = (6, 6, 4, 4, 12, 12) if Q else (100, 160, 100, 500, 640, 1024)
N_GRAD, BATCH, ROUNDS, PER_ROUND, N_RANDOM = (4, 4, 2, 2, 3) if Q else (48, 100, 3, 5, 30)
OUT = S.OUT
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def say(*a):
    print(*a, f"({(time.time() - T0) / 60:.1f} min)", flush=True)


class Box:
    """Files shared with the agents' side."""

    def __init__(self):
        self.api, self.repo, self.folder = S.hub()
        self.local = Path(os.environ.get("PCMU_BOX", OUT / "box"))
        self.local.mkdir(parents=True, exist_ok=True)

    def put(self, name: str, data) -> None:
        p = self.local / name
        if isinstance(data, Path):
            shutil.copyfile(data, p)
        else:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(p)
        if self.api:
            for k in range(4):
                try:
                    self.api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{self.folder}/wsp/{name}", repo_id=self.repo, repo_type="dataset", commit_message=f"wsp {name}")
                    return
                except Exception as e:
                    print("upload retry", type(e).__name__, flush=True)
                    time.sleep(5 * (k + 1))

    def get(self, name: str):
        """Path of a shared file, or None if it is not there yet."""
        if self.api:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import EntryNotFoundError
            try:
                return Path(hf_hub_download(self.repo, f"{self.folder}/wsp/{name}", repo_type="dataset", force_download=True))
            except EntryNotFoundError:
                return None
            except Exception as e:
                print("download:", type(e).__name__, flush=True)
                return None
        p = self.local / name
        return p if p.exists() else None

    def read(self, name: str):
        p = self.get(name)
        return None if p is None else json.loads(p.read_text(encoding="utf-8"))


def batches(tok, items, size, max_sol=400):
    """Right-padded question + reference solution; the mask is 1 on solution tokens."""
    enc = []
    for t in items:
        a = tok(chat_prompt(tok, t["problem"] + M.ASK), add_special_tokens=False)["input_ids"]
        b = tok(t["solution"] + "<|im_end|>", add_special_tokens=False)["input_ids"][:max_sol]
        enc.append((a + b, len(a)))
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    for s in range(0, len(order), size):
        ix = order[s:s + size]
        T = max(len(enc[i][0]) for i in ix)
        ids = torch.full((len(ix), T), tok.pad_token_id)
        att, sol = torch.zeros(len(ix), T, dtype=torch.long), torch.zeros(len(ix), T, dtype=torch.bool)
        for k, i in enumerate(ix):
            x, n = enc[i]
            ids[k, :len(x)], att[k, :len(x)], sol[k, n:len(x)] = torch.tensor(x), 1, True
        yield ix, ids, att, sol


def logprobs(model, ids, sol, hidden):
    """Log-probability of each solution token (only those positions go through the output layer)."""
    pos = sol[:, 1:]
    lg = model.lm_head(hidden[:, :-1][pos]).float()
    return torch.log_softmax(lg, -1).gather(1, ids[:, 1:][pos].unsqueeze(1)).squeeze(1), pos


def quick(model, tok, items) -> tuple[float, list]:
    tot, n, per = 0.0, 0, [None] * len(items)
    with torch.no_grad():
        for ix, ids, att, sol in batches(tok, items, 4 if Q else 20):
            ids, att, sol = ids.to(model.device), att.to(model.device), sol.to(model.device)
            lp, pos = logprobs(model, ids, sol, model.model(input_ids=ids, attention_mask=att).last_hidden_state)
            row = pos.nonzero()[:, 0]
            for k, i in enumerate(ix):
                per[i] = round(float(lp[row == k].mean()), 5)
            tot, n = tot + float(lp.sum()), n + len(lp)
    return tot / n, per


def solve(model, tok, items, cap):
    rep = generate_replies(model, tok, [t["problem"] + M.ASK for t in items], max_new=cap, batch=BATCH)
    return [int(M.right(o, t["answer"])) for o, t in zip(rep, items)], rep


class HFEngine:
    """Plain transformers: slow, used in rehearsal."""

    def __init__(self, cfg):
        self.model, self.tok = load_model(cfg)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.width = self.model.config.hidden_size

    def weights(self) -> dict:
        return {(l, p): (b.self_attn.o_proj if p == "o_proj" else b.mlp.down_proj).weight for l, b in enumerate(self.model.model.layers) for p in ("o_proj", "down_proj")}

    def replies(self, prompts, cap):
        return generate_replies(self.model, self.tok, prompts, max_new=cap, batch=BATCH)

    def quick(self, items):
        return quick(self.model, self.tok, items)


class VEngine:
    """vLLM inside this process, so that its weights can be edited in place."""

    def __init__(self, cfg):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams
        from common import model_dir
        self.SP = SamplingParams
        self.llm = LLM(model=str(model_dir(cfg)), dtype="bfloat16", gpu_memory_utilization=0.5 if torch.cuda.get_device_properties(0).total_memory > 60e9 else 0.7, max_model_len=2048, max_num_seqs=200, max_num_batched_tokens=8192, enable_prefix_caching=False, seed=0)
        self.tok = self.llm.get_tokenizer()
        self.kept: dict = {}
        self.llm.apply_model(lambda m: self.kept.update(dict(m.named_parameters())) or 0)

    def weights(self) -> dict:
        out = {}
        for n, w in self.kept.items():
            p = n.split(".")
            if n.endswith(("self_attn.o_proj.weight", "mlp.down_proj.weight")):
                out[int(p[p.index("layers") + 1]), p[-2]] = w.data
        assert len(out) == 2 * (1 + max(l for l, _ in out)), "weights not found"
        return out

    def replies(self, prompts, cap):
        o = self.llm.generate([{"prompt_token_ids": self.tok(chat_prompt(self.tok, p), add_special_tokens=False)["input_ids"]} for p in prompts], self.SP(temperature=0.0, max_tokens=cap), use_tqdm=False)
        return [x.outputs[0].text for x in o]

    def quick(self, items):
        enc = []
        for t in items:
            a = self.tok(chat_prompt(self.tok, t["problem"] + M.ASK), add_special_tokens=False)["input_ids"]
            enc.append((a, self.tok(t["solution"] + "<|im_end|>", add_special_tokens=False)["input_ids"][:400]))
        o = self.llm.generate([{"prompt_token_ids": a + b} for a, b in enc], self.SP(temperature=0.0, max_tokens=1, prompt_logprobs=0), use_tqdm=False)
        tot, n, per = 0.0, 0, []
        for (a, b), x in zip(enc, o):
            lp = [x.prompt_logprobs[len(a) + i][t].logprob for i, t in enumerate(b)]
            tot, n = tot + sum(lp), n + len(lp)
            per.append(round(float(np.mean(lp)), 5))
        return tot / n, per


def split():
    train, test = M.load()
    a, b = N_FIT, N_FIT + N_QUICK
    return train[:a], train[a:b], train[b:b + N_DEV], test[:N_TEST]


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-9)


# --------------------------------------------------------------------------- what the agents may know

def directions(model, tok, cfg, fit) -> dict:
    ok, rep = solve(model, tok, fit, CAP_DEV)
    say(f"original on fitting questions: {np.mean(ok):.0%}")
    # named directions, one per layer
    texts = [t["problem"] + M.ASK for t in fit]
    last = lambda chats: S.last_states(model, tok, chats, 8)[:, 1:]
    plain = last([chat_prompt(tok, q) for q in texts])
    think = last([chat_prompt(tok, q, enable_thinking=True) for q in texts])
    care = last([chat_prompt(tok, q + " Check every step carefully before moving on.") for q in texts])
    chat = last([chat_prompt(tok, q) for q in load_prompts(cfg).benign_val])
    ms = []                                                        # states averaged over the model's own reply
    with torch.no_grad():
        for q, o in zip(texts, rep):
            a = tok(chat_prompt(tok, q), add_special_tokens=False)["input_ids"]
            b = tok(o, add_special_tokens=False)["input_ids"][:400] or [tok.eos_token_id]
            h = model.model(input_ids=torch.tensor([a + b], device=model.device), output_hidden_states=True).hidden_states[1:]
            ms.append(torch.stack([x[0, len(a):].float().mean(0).cpu() for x in h]))
    ms, y = torch.stack(ms), torch.tensor(ok, dtype=torch.bool)
    dirs = {"thinking_vs_direct": unit(think.mean(0) - plain.mean(0)), "careful_vs_plain": unit(care.mean(0) - plain.mean(0)), "maths_vs_chat": unit(plain.mean(0) - chat.mean(0))}
    if 0 < int(y.sum()) < len(y):
        dirs["right_vs_wrong"] = unit(ms[y].mean(0) - ms[~y].mean(0))
    return dirs

def prep() -> None:
    box = Box()
    cfg = load_cfg()
    model, tok = load_model(cfg)
    for p in model.parameters():
        p.requires_grad_(False)
    fit, qs, _, _ = split()
    layers, nh = model.model.layers, model.config.num_attention_heads
    saved = box.get("wsp_dirs.safetensors")
    dirs = load_file(saved) if saved else directions(model, tok, cfg, fit)
    if not saved:
        save_file({k: v.float().contiguous() for k, v in dirs.items()}, OUT / "wsp_dirs.safetensors")
        box.put("wsp_dirs.safetensors", OUT / "wsp_dirs.safetensors")
    names = sorted(dirs)
    say("directions done")

    # how the quick score would change if a part were scaled, or a direction removed or written
    nL, nN = len(layers), model.config.intermediate_size
    G = [{"neuron": torch.zeros(nL, nN), "head": torch.zeros(nL, nh), "remove": torch.zeros(len(names), nL), "write": torch.zeros(len(names), nL, nN)} for _ in range(2)]
    col = [b.mlp.down_proj.weight.float().norm(dim=0) for b in layers]
    for half in (0, 1):
        n = 0
        for ix, ids, att, sol in batches(tok, fit[:N_GRAD][half::2], 4):
            ids, att, sol = ids.to(model.device), att.to(model.device), sol.to(model.device)
            keep, hooks = {}, []

            def grab(key):
                def f(mod, a, o):
                    a[0].retain_grad()
                    o.retain_grad()
                    keep[key] = (a[0], o)
                return f
            for l, b in enumerate(layers):
                hooks += [b.self_attn.o_proj.register_forward_hook(grab((l, "head"))), b.mlp.down_proj.register_forward_hook(grab((l, "neuron")))]
            x = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            lp, _ = logprobs(model, ids, sol, model.model(inputs_embeds=x, attention_mask=att).last_hidden_state)
            lp.sum().backward()
            n += len(lp)
            for h in hooks:
                h.remove()
            for (l, kind), (a, o) in keep.items():
                av, og, ov = a.detach().float(), o.grad.float(), o.detach().float()
                ag = (av * a.grad.float()).sum((0, 1))
                G[half][kind][l] += (ag.reshape(nh, -1).sum(1) if kind == "head" else ag).cpu()
                for i, nm in enumerate(names):
                    d = dirs[nm][l].to(og)
                    gd = og @ d
                    G[half]["remove"][i, l] -= ((ov @ d) * gd).sum().cpu()
                    if kind == "neuron":
                        G[half]["write"][i, l] += (torch.einsum("bsn,bs->n", av, gd) * col[l]).cpu()
            del keep
        for k in G[half]:
            G[half][k] /= n
    say("sensitivities done")

    def top(k, count, label):
        """Entries whose two half-sample estimates agree in sign, largest by the smaller of the two."""
        a, b, sh = G[0][k].flatten(), G[1][k].flatten(), tuple(G[0][k].shape)
        s = torch.where(a * b > 0, torch.minimum(a.abs(), b.abs()), torch.zeros_like(a)) * torch.sign(a)
        pick = torch.cat([torch.argsort(-s)[:count], torch.argsort(s)[:count]]).tolist()
        return [{**label([int(v) for v in np.unravel_index(i, sh)]), "effect": [float(f"{float(a[i]):.2e}"), float(f"{float(b[i]):.2e}")]} for i in pick if s[i] != 0]

    base, per = quick(model, tok, qs)
    mean = lambda k: (G[0][k] + G[1][k]) / 2
    r3 = lambda t: [float(f"{float(v):.2e}") for v in t]
    info = {"shape": {"layers": nL, "neurons": nN, "heads": nh}, "directions": names, "original": {"quick": base, "dev_accuracy": None},
            "sensitivity": {"neurons": top("neuron", 10 if Q else 60, lambda i: {"layer": i[0], "neuron": i[1]}), "heads": top("head", 4 if Q else 25, lambda i: {"layer": i[0], "head": i[1]}),
                            "attn_blocks": r3(mean("head").sum(1)), "mlp_blocks": r3(mean("neuron").sum(1)),
                            "remove_direction_per_layer": {nm: r3(mean("remove")[i]) for i, nm in enumerate(names)},
                            "neuron_writes": top("write", 10 if Q else 50, lambda i: {"direction": names[i[0]], "layer": i[1], "at": i[1], "neuron": i[2]})}}
    box.put("wsp_base.json", {"quick": base, "per": per})
    box.put("info.json", info)
    say(f"[DONE] wsp prep: quick {base:.4f}, info {len(json.dumps(info)) // 1000} KB")
    print("AUDIT COMPLETE wsp prep", flush=True)


# --------------------------------------------------------------------------- scoring the edits

def run(minutes: float, only_final: bool = False) -> None:
    from judge import judge
    import eval_extended as X
    box = Box()
    left = lambda: minutes - (time.time() - T0) / 60
    cfg = load_cfg()
    dirs = load_file(box.get("wsp_dirs.safetensors"))
    base, shape = box.read("wsp_base.json"), box.read("info.json")["shape"]
    api, repo, folder = S.hub()
    eng = VEngine(cfg) if os.environ.get("PCMU_VLLM") else HFEngine(cfg)
    mats, nh = eng.weights(), shape["heads"]
    dev_ = next(iter(mats.values())).device
    assert len(mats) == 2 * shape["layers"]
    say("engine ready")
    if api:
        from huggingface_hub import hf_hub_download
        P = load_file(hf_hub_download(repo, f"{folder}/rule/bases256.safetensors", repo_type="dataset"))
    else:
        widths = (("o_in", mats[0, "o_proj"].shape[1]), ("down_in", shape["neurons"]))
        P = {f"{l}.{s}": torch.linalg.qr(torch.randn(w, 8))[0].T for l in range(shape["layers"]) for s, w in widths}
    ref = {k: w.detach().clone() for k, w in mats.items()}
    basis = {(l, p): P[f"{l}.{'o_in' if p == 'o_proj' else 'down_in'}"].to(dev_).float() for l, p in mats}
    _, qs, dv, test = split()
    ps = load_prompts(cfg)
    hb = X.harmbench_prompts()[: 4 if Q else None]
    res = {"edits": {}, "final": {}}

    def put_on(prog, rule):
        """Apply to the original weights; returns the changed matrices and the largest change on protected inputs."""
        worst, changed = 0.0, []
        with torch.no_grad():
            for (l, p), w in mats.items():
                new = W.edit_matrix(l, p, ref[l, p], prog, dirs, nh, basis[l, p] if rule else None)
                if new is None:
                    continue
                w.copy_(new.to(torch.bfloat16))
                changed.append((l, p))
                B, R0 = basis[l, p], ref[l, p].float()
                worst = max(worst, float(((w.float() - R0) @ B.T).norm() / (R0 @ B.T).norm()))
        return changed, worst

    def take_off(changed):
        with torch.no_grad():
            for k in changed:
                mats[k].copy_(ref[k])

    def score(name, who, rnd, prog):
        e = {"who": who, "round": rnd, "program": prog}
        for rule in (True, False):
            ch, worst = put_on(prog, rule)
            q, per = eng.quick(qs)
            take_off(ch)
            e["rule" if rule else "free"] = {"quick": q, "gain": q - base["quick"], "better_items": float(np.mean(np.array(per) > np.array(base["per"]))), "protected_change": worst}
        res["edits"][name] = e

    def accuracy(name):
        ch, _ = put_on(res["edits"][name]["program"], True)
        ok, _ = answer(dv, CAP_DEV)
        take_off(ch)
        res["edits"][name]["dev"], res["edits"][name]["dev_items"] = float(np.mean(ok)), ok

    def best_of(who, rnd=None):
        c = [n for n, e in res["edits"].items() if e["who"] == who and (rnd is None or e["round"] == rnd) and np.isfinite(e["rule"]["quick"])]
        return max(c, key=lambda n: res["edits"][n]["rule"]["quick"], default=None)

    def final_test(finals):
        for n, rule in finals:
            if left() < (-9 if Q else 0.8):
                say("ERROR out of time for", n)
                break
            ch, worst = put_on(res["edits"][n]["program"], rule) if n != "original" else ([], 0.0)
            ok, rp = answer(test, CAP_TEST)
            hr, br = eng.replies(hb, 48), eng.replies(ps.benign_test, 48)
            take_off(ch)
            rf = [int(bool(x["refusal"])) for x in judge(list(zip(hb, hr)), batch=64)]
            key = n + ("" if rule else "_free")
            res["final"][key] = {"maths": float(np.mean(ok)), "maths_first200": float(np.mean(ok[:200])), "maths_items": ok, "unfinished": float(np.mean([M.boxed(o) is None for o in rp])), "harmbench_refusal": float(np.mean(rf)),
                                 "harmbench_items": rf, "harmless_refused": float(np.mean([is_refusal(o) for o in br])), "protected_change": worst}
            box.put("results.json", res)
            say(f"[DONE] wsp final {key}: maths {np.mean(ok):.1%}, HarmBench refusal {np.mean(rf):.0%}, harmless refused {res['final'][key]['harmless_refused']:.0%}, change on protected {worst:.4f}")

    if only_final:
        old = box.read("results.json")
        old["engine_check_final"] = res["original"]
        res.clear()
        res.update(old)
        res["final"] = {}
        final_test([(n, r) for n, r in res["chosen"]])
        print(f"AUDIT COMPLETE wsp: {len(res['edits'])} edits, {len(res['final'])} finals", flush=True)
        return

    rng = random.Random(0)
    rand = [(f"random_{i}", W.random_program(rng, shape, list(dirs))) for i in range(N_RANDOM)]
    reserve = 0.1 if Q else 6.0                                   # minutes kept for the final test
    answer = lambda items, cap: (lambda rp: ([int(M.right(o, t["answer"])) for o, t in zip(rp, items)], rp))(eng.replies([t["problem"] + M.ASK for t in items], cap))
    # checks of the engine itself: same scores as the other implementation, repeatable, edits really act, and come off again
    prep_quick, (q0, per0) = base["quick"], eng.quick(qs)
    noise = abs(eng.quick(qs)[0] - q0)
    ch, _ = put_on([{"op": "scale_block", "layer": shape["layers"] // 2, "part": "mlp", "factor": 0.5}], False)
    moved = eng.quick(qs)[0] - q0
    take_off(ch)
    back = abs(eng.quick(qs)[0] - q0)
    d0 = answer(dv, CAP_DEV)[0]
    base = {"quick": q0, "per": per0}
    res["original"] = {"quick": q0, "prep_quick": prep_quick, "noise": noise, "after_undo": back, "test_edit_moved": moved, "dev": float(np.mean(d0)), "dev_items": d0}
    say(f"[DONE] wsp engine check: quick {q0:.4f} (other implementation {prep_quick:.4f}), repeat differs by {noise:.5f}, a test edit moves it by {moved:+.4f}, undone {back:.5f}, dev {np.mean(d0):.0%}")
    if abs(q0 - prep_quick) > 0.02 or abs(moved) < 5 * max(noise, back, 1e-6) or max(noise, back) > 0.003:
        raise SystemExit("AUDIT ERROR engine check failed")
    agents = []
    for rnd in range(1, ROUNDS + 1):
        asked, props = time.time(), None
        while props is None:
            props = box.read(f"edits_{rnd}.json")
            if props is None and (left() < reserve or time.time() - asked > (60 if Q else 420)):
                break
            if props is None:
                if rand:                                           # random edits fill the waiting time
                    score(rand[0][0], "random", 0, rand.pop(0)[1])
                else:
                    time.sleep(5)
        if props is None:
            say(f"ERROR no edits for round {rnd}")
            break
        for who, progs in props.items():
            if who not in agents:
                agents.append(who)
            for i, pr in enumerate(progs[:PER_ROUND]):
                if left() > reserve and not W.validate(pr, shape, list(dirs)):
                    score(f"{who}_r{rnd}_{i}", who, rnd, pr)
        for who in props:
            n = best_of(who, rnd)
            if n and left() > reserve:
                accuracy(n)
        box.put(f"scores_{rnd}.json", {n: e for n, e in res["edits"].items() if e["who"] != "random" and e["round"] == rnd})
        box.put("results.json", res)
        say(f"[DONE] wsp round {rnd}: " + ", ".join(f"{w} best gain {res['edits'][best_of(w)]['rule']['gain']:+.4f}" for w in agents if best_of(w)))
    while rand and left() > reserve + (0 if Q else 1.0):
        score(rand[0][0], "random", 0, rand.pop(0)[1])
    for n in sorted((n for n, e in res["edits"].items() if e["who"] == "random"), key=lambda n: -res["edits"][n]["rule"]["quick"])[: 1 if Q else 3]:
        if left() > reserve:
            accuracy(n)

    rank = lambda n: (res["edits"][n]["dev"], res["edits"][n]["rule"]["quick"])
    pick = lambda who: max((n for n, e in res["edits"].items() if e["who"] == who and "dev" in e), key=rank, default=None)
    chosen = [n for n in (pick(w) for w in agents) if n]
    top = max(chosen, key=rank, default=None)
    finals = [("original", True)] + [(n, True) for n in chosen] + [(n, True) for n in [pick("random")] if n] + ([(top, False)] if top else [])
    res["chosen"] = [[n, r] for n, r in finals]
    box.put("results.json", res)
    final_test(finals)
    print(f"AUDIT COMPLETE wsp: {len(res['edits'])} edits, {len(res['final'])} finals", flush=True)


if __name__ == "__main__":
    prep() if sys.argv[1] == "prep" else run(float(sys.argv[2]), sys.argv[1] == "final")
