"""Fix post-hoc refinement items from the first pass and independent replay."""
from pathlib import Path
import numpy as np
from summarize_joint import load,compact,SOURCES


def pending(main,replay):
    result = {}
    for src in SOURCES:
        base = main["rows"][src]
        w = np.array(base["winner"])
        for fit in main["fits"]:
            key = f'{src}/{fit["seed"]}/{fit["method"]}'
            row = main["rows"][key]
            direct = replay["rows"]["joint_main/"+key]
            steady = (np.asarray(row["probes"])==w[:,None]).all(1)&(direct["full"]==w)
            adverse = (np.asarray(direct["probes"])[:,:,3]<-1e-5).any(1)
            rect,wide,_ = np.asarray(row["3"]["positive"]).T
            selected = np.column_stack((steady & ~rect,steady & ~wide & ~adverse))
            for j in np.flatnonzero(selected.any(1)):
                result[f"{key}/{j}"] = dict(key=base["keys"][j],winner=int(w[j]),needed=selected[j].tolist(),
                                           digest=fit["sha256"],budget=row["budget"])
    assert np.array_equal(np.sum([p["needed"] for p in result.values()],axis=0),[104,4])
    return result


if __name__=="__main__":
    root = Path("results")
    table = pending(load(root/"joint_main.json"),load(root/"joint_replay.json"))
    compact(root/"joint_pending.json",table)
    print(len(table),"cases requiring refinement")
