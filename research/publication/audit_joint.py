"""Compare the full-model replay with the cached suffix and classify uncovered cases."""
import hashlib
import json
from pathlib import Path
import numpy as np
from summarize_joint import load,save,SOURCES


def audit(name,data,replay):
    fits = data["fits"]
    rows = data["rows"]
    counts = []
    result = {}
    integrated = name=="joint_topics"
    if not integrated:
        rerun = {(r["seed"],r["method"]): r for r in replay["fits"] if r["name"]==name}
        assert len(rerun)==len(fits)
        for f in fits:
            check = rerun[f["seed"],f["method"]]
            assert check["sha256"]==f["sha256"] and check["norms"]==f["norms"]
    wins = []
    kept = set()
    wide = set()
    for src in SOURCES:
        base = rows[src]
        wins.extend(base["winner"])
        original = np.array(base["winner"])
        correct = original==base["targets"]
        if not integrated:
            check = replay["rows"][f"{name}/{src}"]
            assert check["winner"]==base["winner"]
            assert hashlib.sha256(json.dumps(base["keys"]).encode()).hexdigest()==check["keys_sha"]
        for fit in fits:
            key = f'{src}/{fit["seed"]}/{fit["method"]}'
            row = rows[key]
            direct = row["replay"] if integrated else replay["rows"][f"{name}/{key}"]
            assert direct["budget"]==row["budget"]
            endpoint = np.array(direct["full"])
            probes = np.array(row["probes"])
            values = np.array(direct["probes"])
            assert values.shape==(len(original),3,4) and np.isfinite(values).all()
            assert np.all(values[:,:,0]!=original[:,None])
            assert np.allclose(values[:,:,1]-.99999*row["budget"]*values[:,:,2],
                               values[:,:,3],rtol=1e-6,atol=1e-6)
            adverse = (values[:,:,3]<-1e-5).any(1)
            a,b,c = np.array(row["3"]["positive"]).T
            observed = (probes==original[:,None]).all(1)
            violation = ~observed|(endpoint!=original)
            # Keep all disagreements visible. Never subtract a positive result silently.
            stats = dict(n=len(a),full_mismatch=int((probes[:,-1]!=endpoint).sum()),
                         original_mismatch=int((probes[:,0]!=original).sum()),
                         full_retained=int((endpoint==original).sum()),
                         rectangle=int(a.sum()),observed_change=int(violation.sum()),
                         unresolved_rectangle=int((~a & ~violation).sum()),
                         rectangle_conflict=int((a & violation).sum()),
                         wide=int(b.sum()),adverse=int(adverse.sum()),
                         unresolved_wide=int((~b & ~adverse & ~violation).sum()),
                         wide_conflict=int((b & (adverse|violation)).sum()),
                         correct=int(correct.sum()),correct_covered=int((a & correct).sum()),
                         wrong_covered=int((a & ~correct).sum()),radius=int(c.sum()),
                         linear=int(np.sum(np.array(row["1"]["positive"])[:,0])))
            kept.update(original[a].tolist())
            wide.update(original[b].tolist())
            result[key] = dict(**stats,median_projected=float(np.median(values[:,0,2])))
            counts.append(stats)
    totals = {key:sum(r[key] for r in counts) for key in counts[0]}
    return dict(total=totals,unique=len(set(wins)),covered_tokens=len(kept),
                wide_tokens=len(wide),by_fit=result,refitted=0 if integrated else len(fits))


if __name__=="__main__":
    root = Path("results")
    replay = load(root/"joint_replay.json")
    out = {}
    for name in ("joint_main","joint_news","joint_topics"):
        if name=="joint_topics" and not (root/"joint_topics.json").exists():
            continue
        out[name] = audit(name,load(root/(name+".json")),replay)
        print(name,{k:v for k,v in out[name].items() if k!="by_fit"})
    save(root/"joint_audit.json",out)
    assert all(r["total"]["rectangle_conflict"]==r["total"]["wide_conflict"]==0 for r in out.values())
