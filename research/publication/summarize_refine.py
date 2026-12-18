"""Audit the post hoc subdivision run and maintain the primary accounting separately."""
from pathlib import Path
import numpy as np
from summarize_joint import compact, load, save
from pending_joint import pending


def summarize(root):
    main = load(root/"joint_main.json")
    plan = load(root/"joint_pending.json")
    assert plan==pending(main,load(root/"joint_replay.json"))
    follow = load(root/"joint_refine.json")
    assert follow["meta"]["grid"]==128 and sorted(plan)==sorted(follow["rows"])
    assert [(x["seed"],x["method"],x["sha256"]) for x in main["fits"]]==[
        (x["seed"],x["method"],x["sha256"]) for x in follow["fits"]]
    result = dict(run=follow["done"])
    covers = []
    for j,label in enumerate(("rectangle","wide")):
        good = []
        changed = []
        remaining = []
        for key,p in plan.items():
            if not p["needed"][j]:
                continue
            r = follow["rows"][key]
            winners = np.asarray(r["winners"])
            assert winners.shape==(129,2)
            violated = bool(np.any(winners!=p["winner"]))
            if j==1:
                rivals = np.array(r["rivals"])
                assert rivals.shape==(129,2) and np.isfinite(rivals).all()
                violated = violated or bool((rivals[:,1]<-1e-5).any())
            if r["positive"][j]:
                assert not violated,key
                pieces = []
                start = 0
                for lo,hi,*floors in r["leaves"]:
                    if floors[j]>0:
                        assert lo==start and hi>lo
                        pieces.append(dict(lo=lo,hi=hi,floor=floors[j]))
                        start=hi
                assert start==128
                covers.append(dict(id=f"{key}/{label}",pieces=pieces))
                good.append(key)
            elif violated:
                changed.append(key)
            else:
                remaining.append(key)
        baseline = [4962,2211][j]
        result[label] = dict(new=len(good),new_violations=len(changed),open=len(remaining),
                             cumulative=baseline+len(good),changed=changed,remaining=remaining)
        print(label,result[label])
    compact(root/"joint_refine_covers.json",covers)
    save(root/"joint_refine_summary.json",result)


if __name__=="__main__":
    summarize(Path("results"))
