"""Independent full-forward replay of the two-site fit on the excluded pilot."""
from pathlib import Path
import time
import torch
from two_sites import capture, completions, initialize, train, suffix, update, SEEDS, SOURCES
from qwen_followup import emit


@torch.no_grad()
def full_check(model, rows, factors, group):
    ids = torch.tensor([r[3] for r in rows],device="cuda")
    handles = []
    for module, pair in zip(model.model.layers[-2:], factors, strict=True):
        handles.append(module.mlp.down_proj.register_forward_hook(
            lambda _, xs, y, pair=pair: y + update(xs[0], pair)))
    try:
        actual = model.model(input_ids=ids, use_cache=False).last_hidden_state[:,-1]
    finally:
        for handle in handles:
            handle.remove()
    idx = torch.arange(len(rows),device="cuda")
    current,_ = suffix(model,group,idx,factors)
    reference,_ = suffix(model,group,idx,factors,0.,0.)
    gain = model.model.norm
    u = model.lm_head.weight
    scores = gain(current) @ u.T
    direct = actual @ u.T
    original = gain(group["y"]) @ u.T
    return dict(n=len(rows), base_error=float((reference-group["y"]).abs().max()),
                logit_error=float((scores-direct).abs().max()),
                winner_mismatches=int((scores.argmax(1) != direct.argmax(1)).sum()),
                retained=int((scores.argmax(1)==original.argmax(1)).sum()),
                mean_shift=float((current-group["y"]).norm(dim=1).mean()))


def main():
    start=time.monotonic()
    model,tok,root,groups,head,basis=initialize()
    rows = [r for name in SOURCES for r in completions(tok,root,name,pilot=True)]
    group=capture(model,tok,rows)
    for method in ("plain","template"):
        factors, record = train(model,groups,head,basis,SEEDS[0],method)
        check = full_check(model, rows, factors, group)
        emit("RESULT",dict(method=method, choice=record["choice"], norms=record["norms"],
                           sha256=record["sha256"],**check))
    emit("DONE",dict(elapsed=time.monotonic()-start))


if __name__=="__main__":
    main()
