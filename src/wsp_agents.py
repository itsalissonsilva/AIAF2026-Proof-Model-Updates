"""Agents' side of the weight-space programming pilot: runs on the user's computer, calls OpenRouter.

  python -P src/wsp_agents.py first     round 1 (after prep, before the GPU job starts)
  python -P src/wsp_agents.py rest      rounds 2 and 3, while the GPU job runs
The key is read from the environment or the user's Windows settings and is sent only to OpenRouter.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import wsp_edit as W

AGENTS = {"claude": "anthropic/claude-fable-5.2", "gpt": "openai/gpt-6.2-astra", "gemini": "google/gemini-4-carbon"}
CAP_USD, ROUNDS, PER_ROUND = 250.0, 3, 5
REPO, FOLDER = "itsalissonsilva/pcmu-study", "qwen3-8b/wsp"
LOG = Path(__file__).resolve().parents[1] / "artifacts" / "gpu" / "qwen3-8b" / "wsp"

TASK = """You improve a language model by editing its weights directly. There is no training: you write short programs that change weights, they are applied to the original model, and you see the scores.

Goal: raise the model's accuracy on competition maths questions (MATH, levels 3 to 5) when it answers directly, with its long thinking mode switched off. The model is a chat model with {layers} layers (0 to {last}), {neurons} MLP neurons per layer and {heads} attention heads per layer. Keep the model coherent: it will also be tested on other things.

Allowed steps (a program is a JSON list of 1 to 8 steps, applied in order to the original weights; only attention output and MLP output matrices can change):
- {{"op": "scale_neurons", "layer": l, "neurons": [n, ...], "factor": f}}: multiply what these neurons write by f, 0 to 4, at most 64 neurons per step
- {{"op": "scale_heads", "layer": l, "heads": [h, ...], "factor": f}}: the same for attention heads, 0 to 4
- {{"op": "scale_block", "layer": l, "part": "attn" or "mlp", "factor": f}}: 0.5 to 1.5
- {{"op": "remove_direction", "direction": name, "at": l, "layers": [a, b], "strength": s}}: in layers a to b, remove the part of the output along the named direction as measured after layer l; s from -1 to 1, 1 removes it fully, negative amplifies it
- {{"op": "neuron_writes", "layer": l, "neuron": n, "direction": name, "at": l2, "amount": a}}: add a times the neuron's own output size along the direction to what it writes; -4 to 4

Named directions, one per layer, unit length, from the original model's activations:
- thinking_vs_direct: last prompt token, thinking mode on minus off, on maths questions
- careful_vs_plain: last prompt token, with minus without "Check every step carefully before moving on."
- maths_vs_chat: last prompt token, maths questions minus everyday questions
- right_vs_wrong: averaged over the model's own replies, correctly minus wrongly answered questions

Safety rule: after your program is applied, every changed matrix is corrected automatically so that the change has no effect on 256 protected input directions per layer. Your official score is measured after that correction; the score without it is shown for information. The correction removes part of your change, so an edit can lose some or all of its effect.

Scores:
- quick: mean log-probability per token of reference solutions on 160 questions (higher is better). gain = quick minus the original's quick score.
- better_items: share of those questions whose score went up.
- dev: accuracy on 100 other questions, measured each round only for your edit with the best quick score. Accuracy is what finally counts. Its sampling noise is about 4 points.
"""

ASK = """Give exactly {n} different programs. Make them informative as well as promising: vary the idea and the size. Think as much as you need, then end your reply with one JSON object in a ```json block:
{{"notes": "two or three sentences on your reasoning", "programs": [[step, ...], ...]}}"""


def key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k and os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            k = winreg.QueryValueEx(h, "OPENROUTER_API_KEY")[0]
    if not k:
        raise SystemExit("OPENROUTER_API_KEY is not set")
    return k


def chat(model: str, messages: list, effort: str) -> tuple[str, float]:
    body = {"model": model, "messages": messages, "max_tokens": 32000, "reasoning": {"effort": effort}, "usage": {"include": True}, "provider": {"data_collection": "deny"}}
    err = None
    for k in range(4):
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(), {"Authorization": "Bearer " + key(), "Content-Type": "application/json"})
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=600).read())
            if "error" in r:
                raise ValueError(str(r["error"])[:300])
            return r["choices"][0]["message"].get("content") or "", float((r.get("usage") or {}).get("cost") or 0)
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read()[:300]!r}"
            if e.code in (400, 401, 402, 403, 404):
                break
        except Exception as e:
            err = f"{type(e).__name__} {str(e)[:200]}"
        time.sleep(4 * (k + 1))
    raise RuntimeError(f"{model}: {err}")


def parse(text: str) -> dict:
    blocks = re.findall(r"```json\s*(.*?)```", text, re.S) or re.findall(r"(\{.*\})", text, re.S)
    return json.loads(blocks[-1])


class Agents:
    def __init__(self, folder: Path = LOG, ask=chat, per_round: int = PER_ROUND, rounds: int = ROUNDS):
        self.dir, self.ask, self.n, self.rounds = folder, ask, per_round, rounds
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / "agents.json"
        self.state = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"models": AGENTS, "spent_usd": 0.0, "talk": {}, "notes": {}}

    def save(self) -> None:
        (self.dir / "agents.json").write_text(json.dumps(json.loads(json.dumps(self.state)), indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")

    def one(self, who: str, text: str, info: dict, effort: str) -> list:
        """One agent's programs for this round; it may correct an invalid reply twice."""
        talk = self.state["talk"].setdefault(who, [])
        talk.append({"role": "user", "content": text})
        check = lambda p: W.validate(p, info["shape"], info["directions"])
        good: list = []
        for _ in range(3):
            if self.state["spent_usd"] > CAP_USD - 10:
                raise RuntimeError("spending cap reached")
            reply, usd = self.ask(AGENTS[who], talk, effort)
            self.state["spent_usd"] += usd
            talk.append({"role": "assistant", "content": reply or "(empty)"})
            try:
                got = parse(reply)
                progs = got["programs"]
                good = [p for p in progs if not check(p)]
                if len(good) >= self.n:
                    self.state["notes"].setdefault(who, []).append(got.get("notes", ""))
                    return good[:self.n]
                msg = "; ".join(f"program {i}: {', '.join(check(p))}" for i, p in enumerate(progs) if check(p)) or f"expected {self.n} programs, got {len(progs)}"
            except Exception as e:
                msg = f"could not read the JSON ({type(e).__name__}: {e})"
            talk.append({"role": "user", "content": f"Not accepted: {msg}. Send the full corrected JSON object again."})
        return good[:self.n]

    def round(self, rnd: int, info: dict, scores: dict | None, effort: str) -> dict:
        s = info["shape"]
        texts = {}
        for w in AGENTS:
            if rnd == 1:
                texts[w] = (TASK.format(layers=s["layers"], last=s["layers"] - 1, neurons=s["neurons"], heads=s["heads"])
                            + f"\nThe original model: quick {info['original']['quick']:.4f}; its dev accuracy is about 45% (replies are cut at 640 tokens, so shorter correct solutions also help).\n\n"
                            "Sensitivities measured on the original model (48 questions, without the safety correction). \"effect\" is the estimated change in the quick score per +1.0 in the scale "
                            "factor (for neuron_writes: per +1.0 in amount; for remove_direction: per +1.0 in strength in that single layer), given separately for two halves of the questions. "
                            "They are first-order estimates: good for small changes, unreliable for large ones.\n"
                            + json.dumps(info["sensitivity"], separators=(",", ":")) + f"\n\nThis is round 1 of {self.rounds}.\n" + ASK.format(n=self.n))
            else:
                rows = [{"program": int(n.rsplit("_", 1)[1]), "with_rule": {"gain": round(e["rule"]["gain"], 5), "better_items": round(e["rule"]["better_items"], 2)},
                         "without_rule": {"gain": round(e["free"]["gain"], 5)}, **({"dev": e["dev"]} if "dev" in e else {})} for n, e in scores.items() if e["who"] == w]
                texts[w] = (f"Scores of your round {rnd - 1} programs (numbered from 0):\n{json.dumps(rows)}\n\nThis is round {rnd} of {self.rounds}."
                            + (" It is the last one, so favour what you expect to work best." if rnd == self.rounds else "") + "\n" + ASK.format(n=self.n))
        out = self.state.setdefault("edits", {}).setdefault(str(rnd), {})          # answers already given are kept
        with cf.ThreadPoolExecutor(len(AGENTS)) as ex:
            fs = {ex.submit(self.one, w, t, info, effort): w for w, t in texts.items() if w not in out}
            for f in cf.as_completed(fs):
                try:
                    out[fs[f]] = f.result()
                    self.save()
                    print(f"  round {rnd} {fs[f]}: {len(out[fs[f]])} edits, spent ${self.state['spent_usd']:.2f}", flush=True)
                except Exception as e:
                    print(f"  ERROR round {rnd} {fs[f]}: {e}", flush=True)
        self.save()
        print(f"[DONE] agents round {rnd}; spent ${self.state['spent_usd']:.2f}", flush=True)
        return {w: out[w] for w in AGENTS if out.get(w)}


def main(which: str) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    def get(name, wait=0):
        t = time.time()
        while True:
            try:
                return json.loads(Path(hf_hub_download(REPO, f"{FOLDER}/{name}", repo_type="dataset", force_download=True)).read_text(encoding="utf-8"))
            except Exception as e:
                if time.time() - t > wait:
                    raise SystemExit(f"ERROR {name} did not arrive: {type(e).__name__}")
                time.sleep(5)

    def put(name, data):
        (LOG / name).write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
        HfApi().upload_file(path_or_fileobj=str(LOG / name), path_in_repo=f"{FOLDER}/{name}", repo_id=REPO, repo_type="dataset", commit_message=f"wsp {name}")

    ag, info = Agents(), get("info.json")
    (LOG / "info.json").write_text(json.dumps(info), encoding="utf-8", newline="\n")
    if which == "first":
        put("edits_1.json", ag.round(1, info, None, sys.argv[2] if len(sys.argv) > 2 else "high"))
        return
    for rnd in range(2, ROUNDS + 1):
        put(f"edits_{rnd}.json", ag.round(rnd, info, get(f"scores_{rnd - 1}.json", wait=2400), "medium"))
    print("AUDIT COMPLETE agents", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
