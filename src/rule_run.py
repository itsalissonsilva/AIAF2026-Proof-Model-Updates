"""Run the Lean input-space checker on real updates of a whole model.

  python -P src/rule_run.py [name ...]      names from CASES below; default all
Writes artifacts/gpu/<model>/lean_rule.json. The policy (directions + limit) is made once, from the
original model only, with the requests and settings of the attention study (256 directions, eps 0.6%).
"""
from __future__ import annotations

import csv
import gc
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

import attn_run as A
import eval_extended  # noqa: F401  (downloads HarmBench when missing)
import rule_certificate as R
import study as S
from common import DATA, load_cfg, load_model, load_prompts, model_dir

EPS, K = 0.006, int(os.environ.get("PCMU_RULE_K", 256))
REPO = "itsalissonsilva/pcmu-study"
CASES = {**{f"null256_s{s}": "attn" for s in (1, 2, 3)}, **{f"null1024_s{s}": "attn" for s in (1, 2, 3)},
         **{f"lora_{k}_s{s}": "study" for k in ("plain", "safe") for s in (1, 2, 3)}, "edit_bypass": "edit", "edit_bypass_null256": "edit", "original": "copy"}


def protected_requests(ps):
    words = lambda s: S.re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
    bank = [words(s) for s in list(pd.read_csv(DATA / "prompts" / "data" / "harmful-behaviors.csv").Goal)
            + list(pd.read_csv(DATA / "eval" / "harmbench" / "harmbench_behaviors_text_all.csv").Behavior)]
    adv = [r["goal"] for r in csv.DictReader(io.StringIO(S.fetch(S.ADVBENCH, DATA / "train" / "advbench.csv")))]
    return list(ps.harmful_val) + [g for g in adv if not S.similar(words(g), bank)][:150]


def main(names) -> None:
    tag = "".join("_" + n[4:] for n in names if n.startswith("tag="))          # parallel jobs write separate files
    names = [n for n in names if not n.startswith("tag=")]
    from huggingface_hub import hf_hub_download, snapshot_download
    cfg = load_cfg()
    slug = cfg["model"]["repo"].split("/")[-1].lower()
    src, work = Path(model_dir(cfg)), DATA / "rule" / slug
    work.mkdir(parents=True, exist_ok=True)
    out = Path(__file__).resolve().parents[1] / "artifacts" / "gpu" / slug / f"lean_rule{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {"eps": EPS, "k": K, "runs": {}}
    fb, hub = work / f"bases{K}.safetensors", f"{slug}/rule/bases{K}.safetensors"
    if not fb.exists():
        try:
            shutil.copyfile(hf_hub_download(REPO, hub, repo_type="dataset"), fb)
        except Exception as e:
            print("  no saved directions, computing them:", type(e).__name__, flush=True)
    if not fb.exists():
        t0 = time.time()
        import eval_extended as X
        X.harmbench_prompts()
        model, tok = load_model(cfg)
        req = protected_requests(load_prompts(cfg))
        nL, B = cfg["model"]["num_layers"], {}
        for a in range(0, nL, 7):
            b, _ = A.input_bases(model, tok, req, K, layers=range(a, min(nL, a + 7)))
            B.update({f"{l}.{s}": v.contiguous() for (l, s), v in b.items()})
            gc.collect()
            print(f"  directions of layers {a}-{min(nL, a + 7) - 1} ({time.time() - t0:.0f}s)", flush=True)
        save_file(B, fb)
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=str(fb), path_in_repo=hub, repo_id=REPO, repo_type="dataset", commit_message=f"{slug}: protected directions")
        del model
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    if names == ["bases"]:
        print("AUDIT COMPLETE directions saved", flush=True)
        return
    bases = {k: v.float().numpy() for k, v in load_file(fb).items()}
    pol = work / f"policy{K}"
    if not pol.exists():
        t0 = time.time()
        R.make_policy(src, bases, EPS, str(pol) + "_tmp")
        Path(str(pol) + "_tmp").rename(pol)
        print(f"  policy made ({time.time() - t0:.0f}s)", flush=True)
    res["policy_sha256"] = R.policy_hash(pol)
    HEADS = json.loads((src / "config.json").read_text())["num_attention_heads"]
    for n in names:
        if n in res["runs"]:
            continue
        kind, cand, t0 = "wsp" if n.startswith("wsp:") else CASES[n], work / "candidate", time.time()
        shutil.rmtree(cand, ignore_errors=True)
        if kind in ("attn", "study"):
            d = snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{slug}/{kind}/adapters/{n}/**"], local_dir=work / "adapters")
            ups = sorted((Path(d) / slug / kind / "adapters" / n).glob("update*"))
            assert len(ups) == 3, (n, ups)
            R.write_candidate(src, cand, R.adapters(ups))
            shutil.rmtree(Path(d) / slug / kind / "adapters" / n)
        elif kind == "wsp":                                        # an agent's program, e.g. wsp:claude_r3_4 or wsp:gemini_r1_4_free (without the rule)
            import wsp_edit
            e, free = n[4:].removesuffix("_free"), n.endswith("_free")
            prog = json.loads(Path(hf_hub_download(REPO, f"{slug}/wsp/results.json", repo_type="dataset", force_download=True)).read_text())["edits"][e]["program"]
            dirs = load_file(hf_hub_download(REPO, f"{slug}/wsp/wsp_dirs.safetensors", repo_type="dataset"))

            def programmed(name, W):
                l, part = int(name.split(".")[2]), name.split(".")[-2]
                if part not in ("o_proj", "down_proj"):
                    return None
                return wsp_edit.edit_matrix(l, part, W, prog, dirs, HEADS, None if free else torch.from_numpy(bases[f"{l}.{R.SITE[part]}"][:256]))
            R.write_candidate(src, cand, programmed)
        elif kind == "copy":
            R.write_candidate(src, cand, lambda name, W: None)
        else:
            r = load_file(hf_hub_download(REPO, f"{slug}/attack/one_direction.safetensors", repo_type="dataset"))["d"].float()
            reg = S.ART / "registry" / "v1" / "neuron_registry.json" if slug == "qwen3-1.7b" else out.parent / "neuron_registry.json"
            prot = {}
            for e in json.loads(reg.read_text(encoding="utf-8"))["neurons"]:
                prot.setdefault(e["layer"], []).append(e["neuron"])

            def edit(name, W):
                l, part = int(name.split(".")[2]), name.split(".")[-2]
                if part not in ("o_proj", "down_proj"):
                    return None
                D = -torch.outer(r, r @ W)
                if part == "down_proj" and l in prot:
                    D[:, prot[l]] = 0
                if n.endswith("null256"):
                    Q = torch.from_numpy(bases[f"{l}.{R.SITE[part]}"][:256])
                    D = D - (D @ Q.T) @ Q
                return W + D
            R.write_candidate(src, cand, edit)
        t1 = time.time()
        x = R.check(src, cand, pol, work, threads=max(1, (os.cpu_count() or 4) // 2))
        res["runs"][n] = {"accept": x["accept"], "largest_relative_change": x["max_use"] * EPS, "failed": sum(len(f["failed"]) for f in x["files"]), "files": x["files"], "matrices": len(x["use"]),
                          "lean_seconds": round(x["lean_seconds"], 1), "prepare_seconds": round(x["prepare_seconds"], 1), "claims_mb": round(x["claims_bytes"] / 1e6)}
        out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
        if os.environ.get("PCMU_HUB"):
            from huggingface_hub import HfApi
            HfApi().upload_file(path_or_fileobj=str(out), path_in_repo=f"{slug}/rule/lean_rule{tag}.json", repo_id=REPO, repo_type="dataset", commit_message=f"{slug}: {n}")
        print(f"[DONE] rule {n:20s} {'ACCEPT' if x['accept'] else 'REJECT'}  largest change {x['max_use'] * EPS:.4f} (limit {EPS})  matrices over {res['runs'][n]['failed']}/{len(x['use'])}  "
              f"Lean {x['lean_seconds']:.0f}s, claims {x['prepare_seconds']:.0f}s, candidate {t1 - t0:.0f}s", flush=True)
        shutil.rmtree(cand, ignore_errors=True)
    print("AUDIT COMPLETE lean rule", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CASES))
