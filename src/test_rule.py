"""Tests of the Lean input-space checker on a small made-up checkpoint: python -P src/test_rule.py"""
import json
import struct
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

import rule_certificate as R

rng = np.random.default_rng(0)
tmp = Path(tempfile.mkdtemp(prefix="rule_"))
SHAPES = {"model.embed_tokens.weight": (50, 48), "model.layers.0.mlp.down_proj.weight": (48, 96), "model.layers.0.mlp.gate_proj.weight": (96, 48),
          "model.layers.0.self_attn.q_proj.weight": (64, 48), "model.norm.weight": (48,)}


def bf16(x):
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(torch.bfloat16).view(torch.uint16).numpy().astype("<u2")


def write(d, tensors):
    d.mkdir(exist_ok=True)
    h, off = {}, 0
    for n, t in tensors.items():
        h[n] = {"dtype": "BF16", "shape": list(t.shape), "data_offsets": [off, off + 2 * t.size]}
        off += 2 * t.size
    j = json.dumps(h).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(j)) + j + b"".join(t.tobytes() for t in tensors.values()))


orig = {n: bf16(rng.normal(0, 0.05, s)) for n, s in SHAPES.items()}
orig["model.layers.0.mlp.gate_proj.weight"][0, :4] = [0, 0x8000, 0x0001, 0x8001]        # zeros and subnormals
write(tmp / "orig", orig)
K = 6
bases = {f"0.{s}": np.linalg.qr(rng.normal(size=(w, K)))[0].T for s, w in (("attn_in", 48), ("mlp_in", 48), ("down_in", 96))}
pol = R.make_policy(tmp / "orig", bases, 0.006, tmp / "policy")[0]
val = lambda b: (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def update(scale, obey):
    out = dict(orig)
    for n in orig:
        if "proj" in n:
            D = rng.normal(0, scale, orig[n].shape)
            Q = bases["0." + R.SITE[n.split(".")[-2]]]
            out[n] = bf16(val(orig[n]) + (D - (D @ Q.T) @ Q if obey else D))
    return out


def truth(cand, policy):
    """The rule, recomputed with exact fractions from the bytes: independent of the checker's code."""
    ok = True
    for t in R.read_policy(policy):
        f = lambda b: [[(Fraction(float(v)) * 2 ** 30).__floor__() for v in row] for row in val(b)]
        c, r, q = f(cand[t["name"]]), f(orig[t["name"]]), t["q"].astype(int).tolist()
        s = sum(sum((x - y) * z for x, y, z in zip(cr, rr, ql)) ** 2 for cr, rr in zip(c, r) for ql in q)
        ok &= s <= t["tau2"]
    return ok


def lean(cand_dir, claims):
    import subprocess
    r = subprocess.run([str(R.CHECKER), str(pol_now), str(tmp / "orig" / "model.safetensors"), str(cand_dir / "model.safetensors"), str(claims), "2"], capture_output=True, text=True)
    return r.returncode, r.stdout.strip().splitlines()


n_ok = 0


def expect(what, accept, cand=None, forge=None, raw_edit=None, policy=None):
    global n_ok, pol_now
    pol_now = policy or pol
    d, cl = tmp / "cand", tmp / "claims"
    write(d, cand or orig)
    R.make_claims(tmp / "orig" / "model.safetensors", d / "model.safetensors", pol_now, cl)
    if forge:
        cl.write_bytes(forge(cl.read_bytes()))
    if raw_edit:
        raw_edit(d / "model.safetensors")
    code, lines = lean(d, cl)
    good = (code == 0) == accept
    n_ok += good
    print(f"{'PASS' if good else 'WRONG'}  {what}: {'accepted' if code == 0 else 'rejected'}  [{lines[-1] if lines else ''}]")
    assert good, lines


expect("unchanged model", True)
good, bad, tiny = update(0.004, True), update(0.004, False), update(1e-6, False)
assert truth(good, pol) and not truth(bad, pol)
expect("update that follows the rule", True, good)
expect("update that breaks the rule", False, bad)
expect("enormous update", False, update(40.0, False))
expect("tiny free update inside the limit", truth(tiny, pol), tiny)
body = lambda f: lambda b: b[:8] + f(np.frombuffer(b[8:], dtype="<u2").reshape(-1, 3).copy()).tobytes()


def zero(x):
    x[:] = [0, 0, 0x8000]
    return x


def one_off(x):
    x[17, 0] ^= 1
    return x


expect("rule broken, claims say 'no effect'", False, bad, body(zero))
expect("rule followed, one claim off by one unit", False, good, body(one_off))
R.make_claims(tmp / "orig" / "model.safetensors", (write(tmp / "g", good), tmp / "g" / "model.safetensors")[1], pol, tmp / "gc")
GOOD = (tmp / "gc").read_bytes()
expect("rule broken, claims copied from a good update", False, bad, lambda b: GOOD)
for name, i, v in (("embedding changed by one bit", "model.embed_tokens.weight", None), ("last norm weight changed by one bit", "model.norm.weight", None)):
    c = dict(orig)
    c[i] = orig[i].copy()
    c[i].reshape(-1)[-1] ^= 1
    expect(name, False, c)
for name, bits in (("NaN weight", 0x7FC0), ("infinite weight", 0xFF80)):
    def poke(p, bits=bits):
        b = bytearray(p.read_bytes())
        t = R.matrices(p)[0]
        b[t["off"]:t["off"] + 2] = struct.pack("<H", bits)
        p.write_bytes(bytes(b))
    expect(name, False, good, raw_edit=poke)
expect("extra bytes at the end", False, good, raw_edit=lambda p: p.write_bytes(p.read_bytes() + b"\0"))
expect("file cut short", False, good, raw_edit=lambda p: p.write_bytes(p.read_bytes()[:-2]))
expect("claims cut short", False, good, lambda b: b[:-6])
# the exact edge of the limit: tau^2 set to the true value, then one less
t0 = next(R.read_policy(pol))
D = (R.units(good[t0["name"]]) - R.units(orig[t0["name"]])) @ t0["q"].T
s = sum(int(x) ** 2 for x in D.reshape(-1))
for name, tau, acc in (("exactly at the limit", s, True), ("one unit over the limit", s - 1, False)):
    b = bytearray(pol.read_bytes())
    b[24 + 64 + 32:24 + 64 + 64] = tau.to_bytes(32, "little")
    (tmp / "edge.policy").write_bytes(bytes(b))
    expect(name, acc, good, policy=tmp / "edge.policy")
for i in range(40):                                                  # random sizes around the limit, against the independent calculation
    u = update(10 ** rng.uniform(-5.5, -3), False)
    expect(f"random update {i}", truth(u, pol), u)
print(f"ALL {n_ok} TESTS PASS")
