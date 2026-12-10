"""Input-space rule: make the frozen policy, prepare an update's claims, run the Lean checker.

  policy     original checkpoint + input directions + eps  ->  one policy file per checkpoint file
  claims     original + candidate + policy                 ->  the products (W1 - W0) Q  (not trusted)
  check      runs lean/.lake/build/bin/pcmu_rule on every checkpoint file; ACCEPT only if all accept

Units: weights in 2^-30 (rounded down), directions in 2^-15 (16-bit integers). The limit of a matrix
is tau^2 = eps^2 * ||W0 Q||_F^2, i.e. eps is the largest relative change on the protected inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "lean" / ".lake" / "build" / "bin" / ("pcmu_rule.exe" if os.name == "nt" else "pcmu_rule")
SITE = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in", "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}
SH = 1 << 47


def header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def files(model_dir) -> list[Path]:
    return sorted(Path(model_dir).glob("*.safetensors"))


def matrices(path: Path) -> list[dict]:
    """The attention and MLP weight matrices of one file, in file order."""
    h, base = header(path)
    out = []
    for name, t in h.items():
        p = name.split(".")
        if name.endswith(".weight") and len(p) > 2 and p[-2] in SITE:
            assert t["dtype"] == "BF16", (name, t["dtype"])
            out.append({"name": name, "off": base + t["data_offsets"][0], "m": t["shape"][0], "n": t["shape"][1], "key": f"{p[2]}.{SITE[p[-2]]}"})
    return sorted(out, key=lambda x: x["off"])


def units(raw: np.ndarray) -> np.ndarray:
    """bf16 bits -> floor(value * 2^30), exact in float64."""
    return np.floor((raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64) * 2.0 ** 30)


def raw(path: Path, t: dict) -> np.ndarray:
    return np.fromfile(path, dtype="<u2", count=t["m"] * t["n"], offset=t["off"]).reshape(t["m"], t["n"])


def quantize(Q: np.ndarray) -> np.ndarray:
    return np.clip(np.round(Q * 2.0 ** 15), -32768, 32767)


def make_policy(model_dir, bases: dict, eps: float, out_dir) -> list[Path]:
    """bases: "layer.site" -> (k, width) array of unit directions."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for f in files(model_dir):
        ms = matrices(f)
        p = out_dir / (f.stem + ".policy")
        with open(p, "wb") as w:
            w.write(b"PCMURUL1" + struct.pack("<QQ", len(ms), f.stat().st_size))
            for t in ms:
                q = quantize(np.asarray(bases[t["key"]], dtype=np.float64))
                e = units(raw(f, t)) @ q.T
                tau2 = int(eps ** 2 * float((e * e).sum()))
                w.write(t["name"].encode().ljust(64, b"\0") + struct.pack("<QQQQ", t["off"], t["m"], t["n"], len(q)) + tau2.to_bytes(32, "little"))
                w.write((q + 32768).astype("<u2").tobytes())
        made.append(p)
    return made


def read_policy(p: Path):
    with open(p, "rb") as f:
        assert f.read(8) == b"PCMURUL1"
        n, _ = struct.unpack("<QQ", f.read(16))
        for _ in range(n):
            name = f.read(64).rstrip(b"\0").decode()
            off, m, w, k = struct.unpack("<QQQQ", f.read(32))
            tau2 = int.from_bytes(f.read(32), "little")
            q = np.frombuffer(f.read(2 * k * w), dtype="<u2").reshape(k, w).astype(np.float64) - 32768
            yield {"name": name, "off": off, "m": m, "n": w, "k": k, "tau2": tau2, "q": q}


def make_claims(orig: Path, cand: Path, policy: Path, out: Path) -> dict:
    """Exact integer products; returns how close each matrix is to its limit (1 = at the limit)."""
    use = {}
    with open(out, "wb") as w:
        w.write(b"PCMUCLM1")
        for t in read_policy(policy):
            d = units(raw(cand, t)) - units(raw(orig, t))
            hi = np.floor(t["q"] / 256)                             # two halves, so that every product is exact in float64
            assert float(np.abs(d).sum(1).max()) * 256 < 2 ** 53, "products would not be exact"
            e = (d @ hi.T).astype(np.int64) * 256 + (d @ (t["q"] - 256 * hi).T).astype(np.int64)
            e = np.clip(e, -SH, SH - 1)                             # a product this large breaks the rule anyway; a clipped claim is wrong, so it can only be refused
            w.write((e + SH).astype("<u8").reshape(-1, 1).view("<u2")[:, :3].tobytes())
            use[t["name"]] = math.sqrt(float((e.astype(np.float64) ** 2).sum()) / t["tau2"])
    return use


def check(orig_dir, cand_dir, policy_dir, work, threads: int = 4, keep: bool = False) -> dict:
    """The decision is the Lean checker's alone."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    res = {"accept": True, "files": [], "use": {}, "claims_bytes": 0, "lean_seconds": 0.0, "prepare_seconds": 0.0}
    for f in files(orig_dir):
        pol, c, cl = Path(policy_dir) / (f.stem + ".policy"), Path(cand_dir) / f.name, work / (f.stem + ".claims")
        t0 = time.time()
        res["use"].update(make_claims(f, c, pol, cl))
        t1 = time.time()
        r = subprocess.run([str(CHECKER), str(pol), str(f), str(c), str(cl), str(threads)], capture_output=True, text=True)
        res["prepare_seconds"] += t1 - t0
        res["lean_seconds"] += time.time() - t1
        res["claims_bytes"] += cl.stat().st_size
        lines = r.stdout.strip().splitlines()
        res["files"].append({"file": f.name, "exit": r.returncode, "verdict": lines[-1] if lines else r.stderr[:200], "failed": [x[5:] for x in lines if x.startswith("FAIL")]})
        res["accept"] &= r.returncode == 0
        if not keep:
            cl.unlink()
    res["max_use"] = max(res["use"].values())
    return res


def policy_hash(policy_dir) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(policy_dir).glob("*.policy")):
        h.update(p.read_bytes())
    return h.hexdigest()


def write_candidate(orig_dir, out_dir, changed) -> None:
    """Copy the original files and overwrite the matrices that `changed(name, W0)` returns (float32) in bf16."""
    import torch
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files(orig_dir):
        g = out_dir / f.name
        shutil.copyfile(f, g)
        with open(g, "r+b") as w:
            for t in matrices(f):
                W0 = torch.from_numpy((raw(f, t).astype(np.uint32) << 16).view(np.float32).copy())
                W = changed(t["name"], W0)
                if W is not None:
                    w.seek(t["off"])
                    w.write(W.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().astype("<u2").tobytes())


def adapters(dirs) -> "callable":
    """Merge finished LoRA updates one after the other, rounding to bf16 after each, as in training."""
    import torch
    from safetensors.torch import load_file
    ups = []
    for d in dirs:
        c = json.loads((Path(d) / "adapter_config.json").read_text())
        ups.append((load_file(Path(d) / "adapter_model.safetensors"), c["lora_alpha"] / c["r"]))

    def changed(name, W):
        for sd, s in ups:
            k = "base_model.model." + name.removesuffix(".weight")
            W = (W + s * (sd[k + ".lora_B.weight"].float() @ sd[k + ".lora_A.weight"].float())).to(torch.bfloat16).float()
        return W
    return changed
