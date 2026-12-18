import time
from mechanism import init,prompts,scores,rank_units,native,panel,emit,REV

start=time.monotonic()
tok,body,head=init()
emit("META",dict(revision=REV))
for style in range(4):
    rows=prompts(tok,"pilot",style,12)
    base=panel(body,head,rows,check=True)
    rank=rank_units(scores(body,head,rows),native())
    h,c=divmod(int(rank.argmax()),128)
    removed=panel(body,head,rows,(h,native()[h,:,c]))
    effects=base["margin"]-removed["margin"]
    emit("TEST",dict(style=style,correct=sum(r["target"]==w for r,w in zip(rows,base["winner"].tolist())),
                     top=[tok.decode([w]) for w in base["winner"][:4].tolist()],
                     unit=[h,c],effective=float(effects.abs().median()),max_effect=float(effects.abs().max()),
                     errors=base["errors"]))
emit("DONE",dict(elapsed=time.monotonic()-start))
