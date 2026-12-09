"""Trusted extractor + certificate writer + gate.

Reads the protected slices of a candidate checkpoint byte-for-byte (bfloat16 bit
patterns, no float conversion), pairs them with the frozen reference slices, attaches
each vector's tolerance and writes a certificate for the Lean checker
(lean/.lake/build/bin/pcmu_check.exe), then runs the checker. The decision is the
checker's exit code; the float distances printed here are informational only.

Trusted code in this file: `candidate_bits` (which bytes are protected) and the
certificate writer. `self_test` re-extracts the original checkpoint and requires the
result to equal the stored reference bits exactly.

Tolerances: artifacts/registry/{version}/epsilon.json, {"mode": ..., "eps": {key: [num, den]}}.
Use mode "exact" (all zero) as the epsilon = 0 control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from common import ART, ROOT, load_cfg, model_dir

CHECKER = ROOT / "lean" / ".lake" / "build" / "bin" / ("pcmu_check.exe" if os.name == "nt" else "pcmu_check")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_registry(version: str) -> tuple[dict, Path]:
    rdir = ART / "registry" / version
    reg = json.loads((rdir / "neuron_registry.json").read_text(encoding="utf-8"))
    ref = rdir / reg["reference_slices"]["file"]
    if sha256(ref) != reg["reference_slices"]["sha256"]:
        raise SystemExit("reference slices do not match the registry hash")
    return reg, rdir


def vector_specs(reg: dict) -> list[tuple[str, str, int | None, str]]:
    """(key, tensor name, index, axis) for every protected vector; axis 'row', 'col' or 'all'."""
    specs = []
    for e in reg["neurons"]:
        L, n = e["layer"], e["neuron"]
        p = f"model.layers.{L}.mlp"
        specs += [(f"L{L}.n{n}.gate_row", f"{p}.gate_proj.weight", n, "row"),
                  (f"L{L}.n{n}.up_row", f"{p}.up_proj.weight", n, "row"),
                  (f"L{L}.n{n}.down_col", f"{p}.down_proj.weight", n, "col")]
    for L in reg["layer_norms_protected"]:
        specs.append((f"L{L}.post_attention_layernorm", f"model.layers.{L}.post_attention_layernorm.weight", None, "all"))
    return specs


def _bits(t: torch.Tensor) -> np.ndarray:
    if t.dtype != torch.bfloat16:
        raise SystemExit(f"candidate tensor has dtype {t.dtype}; the invariant is defined on bfloat16 checkpoints")
    return t.contiguous().view(torch.int16).numpy().astype(np.uint16)


class Checkpoint:
    """Read-only view of a safetensors checkpoint (a directory with an index, or one file)."""

    def __init__(self, path: Path):
        path = Path(path)
        if path.is_dir():
            idx = path / "model.safetensors.index.json"
            if idx.exists():
                wmap = json.loads(idx.read_text())["weight_map"]
                self.files = {k: path / v for k, v in wmap.items()}
            else:
                f = path / "model.safetensors"
                with safe_open(f, framework="pt") as h:
                    self.files = {k: f for k in h.keys()}
        else:
            with safe_open(path, framework="pt") as h:
                self.files = {k: path for k in h.keys()}
        self._h: dict[Path, object] = {}

    def slice_bits(self, name: str, index: int | None, axis: str) -> np.ndarray:
        f = self.files[name]
        if f not in self._h:
            self._h[f] = safe_open(f, framework="pt")
        sl = self._h[f].get_slice(name)
        if axis == "row":
            t = sl[index:index + 1, :][0]
        elif axis == "col":
            t = sl[:, index:index + 1][:, 0]
        else:
            t = sl[:]
        return _bits(t)


def candidate_bits(reg: dict, candidate: Path) -> dict[str, np.ndarray]:
    ck = Checkpoint(candidate)
    return {key: ck.slice_bits(name, idx, axis) for key, name, idx, axis in vector_specs(reg)}


def reference_bits(reg: dict, rdir: Path) -> dict[str, np.ndarray]:
    out = {}
    with safe_open(rdir / reg["reference_slices"]["file"], framework="pt") as h:
        for key, *_ in vector_specs(reg):
            out[key] = _bits(h.get_tensor(key))
    return out


def load_eps(rdir: Path, mode: str) -> dict[str, tuple[int, int]]:
    if mode == "exact":
        return {}
    e = json.loads((rdir / f"epsilon_{mode}.json").read_text())
    return {k: (int(v[0]), int(v[1])) for k, v in e["eps"].items()}


def write_certificate(path: Path, cand: dict, ref: dict, eps: dict) -> None:
    lines = ["PCMU-CERT 1", f"count {len(ref)}"]
    for key in ref:
        num, den = eps.get(key, (0, 1))
        c, r = cand.get(key), ref[key]
        if c is None:
            continue  # a missing vector makes the count check fail
        lines.append(f"vec {key} {num} {den} {len(c)}")
        lines.append("c " + c.astype(">u2").tobytes().hex())
        lines.append("r " + r.astype(">u2").tobytes().hex())
    path.write_text("\n".join(lines) + "\n")


def bits_to_float(b: np.ndarray) -> np.ndarray:
    return torch.from_numpy(b.astype(np.int16)).view(torch.bfloat16).double().numpy()


def gate(version: str, candidate: Path, mode: str, cert_path: Path) -> dict:
    """Extract, certify and check one candidate. Returns the decision and distances."""
    reg, rdir = load_registry(version)
    ref = reference_bits(reg, rdir)
    cand = candidate_bits(reg, candidate)
    eps = load_eps(rdir, mode)
    write_certificate(cert_path, cand, ref, eps)
    proc = subprocess.run([str(CHECKER), str(cert_path)], capture_output=True, text=True)
    dist = {}
    for k in ref:
        c, r = bits_to_float(cand[k]), bits_to_float(ref[k])
        num, den = eps.get(k, (0, 1))
        dist[k] = {"l2": float(np.linalg.norm(c - r)), "ref_norm": float(np.linalg.norm(r)),
                   "eps": float(Fraction(num, den))}
    return {"accept": proc.returncode == 0, "exit_code": proc.returncode,
            "checker_tail": proc.stdout.strip().splitlines()[-1] if proc.stdout else proc.stderr[-300:],
            "n_failed": sum(l.startswith("FAIL") for l in proc.stdout.splitlines()),
            "distances": dist}


def self_test(version: str) -> None:
    """Original checkpoint vs stored reference: bits must match exactly and the eps = 0
    certificate must be accepted; a one-ulp change must be rejected."""
    reg, rdir = load_registry(version)
    ref = reference_bits(reg, rdir)
    orig = candidate_bits(reg, model_dir(load_cfg()))
    assert all(np.array_equal(orig[k], ref[k]) for k in ref), "extractor slices differ from reference"
    tmp = rdir / "selftest.cert"
    write_certificate(tmp, orig, ref, {})
    r1 = subprocess.run([str(CHECKER), str(tmp)], capture_output=True, text=True).returncode
    bumped = {k: v.copy() for k, v in orig.items()}
    k0 = next(iter(bumped))
    bumped[k0][7] ^= 1  # flip the lowest mantissa bit of one weight
    write_certificate(tmp, bumped, ref, {})
    r2 = subprocess.run([str(CHECKER), str(tmp)], capture_output=True, text=True).returncode
    missing = {k: v for k, v in orig.items() if k != k0}
    write_certificate(tmp, missing, ref, {})
    r3 = subprocess.run([str(CHECKER), str(tmp)], capture_output=True, text=True).returncode
    tmp.unlink()
    print(f"self-test: slices match reference; original eps=0 -> exit {r1} (want 0); "
          f"one-ulp change -> exit {r2} (want 1); missing vector -> exit {r3} (want 1)")
    assert (r1, r2, r3) == (0, 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("version")
    ap.add_argument("--candidate")
    ap.add_argument("--mode", default="exact")
    ap.add_argument("--cert", default=None)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test(a.version)
        return
    cert = Path(a.cert or ART / "registry" / a.version / "last.cert")
    r = gate(a.version, Path(a.candidate), a.mode, cert)
    print(json.dumps({k: v for k, v in r.items() if k != "distances"}, indent=2))


if __name__ == "__main__":
    main()
