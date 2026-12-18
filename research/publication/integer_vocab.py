"""Integer verification of all Qwen output rows on a captured residual and MLP input."""
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from certify_gemma import exact_grid
from qwen_followup import SEEDS, load_data, paired_fits, emit

GRID_BITS = 24
RADIUS_BITS = 40
LIMB = 1 << 12


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def grid(t):
    # Binary32 entries and their pairwise products are exactly representable in binary64.
    exponent = GRID_BITS - math.frexp(float(t.abs().max()))[1]
    assert 0 <= exponent < 100
    scaled = t * (2. ** exponent)
    result = torch.empty_like(scaled, dtype=torch.long)
    for src, dst in zip(scaled.split(4096), result.split(4096), strict=True):
        dst.copy_(src.round().long())
        assert float((src - dst.double()).abs().max()) <= .5
        assert int(dst.abs().max()) <= 1 << GRID_BITS
    return result, exponent


def integer_mm(left, right):
    """Signed 24-bit coordinates split into two limbs before the dot product."""
    assert left.shape[1] == right.shape[1] == 2048
    def limbs(x):
        high = torch.div(x, LIMB, rounding_mode="trunc")
        return high.double(), (x - high * LIMB).double()
    a, b = limbs(left)
    c, d = limbs(right)
    hi = (a @ c.T).long()
    cross = (a @ d.T + b @ c.T).long()
    return (hi * LIMB + cross) * LIMB + (b @ d.T).long()


def thresholds(model, state, gain):
    # Chunking keeps the live matrices below the memory of one A10G.
    output = model.lm_head.weight
    vocab, width = output.shape
    y, ys = grid(state.double())
    assert width == 2048
    base = output.double() * gain.double()
    u, us = grid(base)
    del base
    chunks = u.split(4096)
    scores = torch.cat([integer_mm(y, part) for part in chunks], dim=1)
    first = scores.argmax(1)
    diff = torch.cat([integer_mm(u[first], part) for part in chunks], dim=1)
    sq = u.square().sum(1)
    squared = sq[first, None] + sq[None, :] - 2*diff
    assert (squared >= 0).all()
    # Each scaled coordinate has absolute error <= 1/2. Bound the gap error
    # by ||Y||_1 + max_i ||U_i||_1 + ceil(n/2), and the norm error by ceil(sqrt(n)).
    penalty = y.abs().sum(1) + u.abs().sum(1).max() + (width+1)//2
    lower = scores.gather(1,first[:,None])-scores-penalty[:,None]
    assert int(sq.max()) < 1 << 60
    radius = []
    limiting = []
    for k, winner in enumerate(first.tolist()):
        gaps = lower[k].tolist()
        distances = squared[k].tolist()
        ratios = ((max(0, gap) * (1 << RADIUS_BITS) //
                   ((math.isqrt(norm2) + 1 + math.isqrt(width) + 1) << ys), j)
                  for j, (gap, norm2) in enumerate(zip(gaps, distances, strict=True)) if j != winner)
        floor, rival = min(ratios)
        radius.append(floor)
        limiting.append(rival)
        # Independently recompute the two critical inner products with Python integers.
        for j in (winner, rival):
            manual = sum(x*z for x,z in zip(y[k].tolist(), u[j].tolist(), strict=True))
            assert manual == int(scores[k,j])
    emit("BASE", dict(rows=vocab, width=width, winner=first.tolist(), critical=limiting,
                      y_shift=ys, u_shift=us, radius_bits=RADIUS_BITS, radius_floor=radius,
                      gain_hash=digest(gain), y_hash=digest(state), readout_hash=digest(output)))
    return radius


def main():
    start = time.monotonic()
    torch.set_float32_matmul_precision("highest")
    _, model, params, groups, basis, raw = load_data(Path("/tmp/pcmu-data"))
    names = ("anchor_test","anchor_long")
    h = torch.cat([groups[k][0] for k in names])
    y = torch.cat([groups[k][1] for k in names])
    emit("MANIFEST", dict(items=[key for k in names for key in raw[k]["keys"].tolist()],
                          h_hash=digest(h), torch=torch.__version__))
    radius = thresholds(model, y, params[0])
    h_int, hs = exact_grid(h.cpu().numpy())
    for seed in SEEDS:
        for arm, a, b, _, row in paired_fits(seed, basis, groups, params):
            a_int, ash = exact_grid(a.cpu().numpy())
            b_int, bsh = exact_grid(b.cpu().numpy())
            projected = h_int @ a_int.T
            squared_b = int((b_int*b_int).sum())
            scale = 2 * (hs + ash + bsh)
            upper = []
            for v in projected:
                numerator = squared_b * int(v @ v) << (2*RADIUS_BITS)
                ceil_squared = (numerator + (1<<scale)-1) >> scale
                upper.append(math.isqrt(ceil_squared) + (math.isqrt(ceil_squared)**2 < ceil_squared))
            emit("FIT", dict(seed=seed, arm=arm, factors_sha256=row["factors_sha256"],
                             radius_ceiling=upper, positive=[a < b for a,b in zip(upper,radius,strict=True)]))
    emit("DONE", dict(elapsed=time.monotonic()-start, gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
