"""Independent accounting for the matched two-layer replication."""
from pathlib import Path
import json
import numpy as np
from summarize_joint import check_cover
from mech_records import save

ARMS=["plain","template","random"]
SEEDS=[6823,6863,6907,6947,6991]


def table(x,split=False):
    x=x.astype(int)
    out={m:int(x[i].sum()) for i,m in enumerate(ARMS)}
    out["n"]=int(x[0].size)
    r=np.random.default_rng(88231)
    n=x.shape[-1]
    ss=r.multinomial(5,[.2]*5,10000)
    k=n//2 if split else n
    qq=r.multinomial(k,[1/k]*k,10000)
    if split: qq=np.concatenate([qq,r.multinomial(k,[1/k]*k,10000)],1)
    for i in [0,2]:
        change=x[1]-x[i]
        dd=((ss@change)*qq).sum(1)/(5*n)
        out["vs_"+ARMS[i]]=[float(change.mean()),*np.quantile(dd,[.025,.975]).tolist()]
    return out


def main(fixed=False):
    d=Path("results")
    def load(s): return json.loads((d/(s+".json")).read_bytes())
    name="fixed" if fixed else "matched"
    seeds=[7517,7541,7583,7621,7669] if fixed else SEEDS
    obj=load("joint_"+name)
    meta=obj["meta"]
    assert meta["seeds"]==seeds and meta["arms"]==ARMS and meta["norm"]==.8
    rows=obj["rows"]
    old=set()
    sources=["wiki","lambada"]
    for k in ["joint_pilot","joint_main","joint_news","joint_topics"]+(["joint_matched"] if fixed else []):
        prior=load(k)
        assert prior["meta"]["rev"]==meta["rev"]
        for part in sources:
            old.update(v.split("/")[-1] for v in prior["rows"][part]["keys"])
    new=[v.split("/")[-1] for s in sources for v in rows[s]["keys"]]
    assert len(new)==len(set(new))==256 and not old.intersection(new)
    fits={str(x["seed"])+"/"+x["method"]:x for x in obj["fits"]}
    keys=[[f"{i}/{arm}" for i in seeds] for arm in ARMS]
    assert len(fits)==len(obj["fits"])==len({x["digest"] for x in fits.values()})==15
    for fit in fits.values():
        assert max(abs(v-.8) for v in fit["rescaled"])<1e-6
        assert fit["choice"]==min(fit["dev_grid"],key=lambda r:(abs(r[2]-128),r[3]))
    target=np.array(meta["target"])
    result={k:table(np.array([[fits[x][k] for x in aa] for aa in keys])==target) for k in ["test","scaled_test"]}
    result["base_task"]=int((target==meta["original"]).sum())
    witnesses=[]
    arrays={}
    winners=[]
    for source in sources:
        ref=rows[source]
        w=np.asarray(ref["winner"])
        winners+=w.tolist()
        truth=np.asarray(ref["targets"])
        assert len(w)==128 and len(truth)==128
        fits_s=[[rows[source+"/"+x] for x in aa] for aa in keys]
        def get(k): return np.array([[z[k] for z in aa] for aa in fits_s])
        for aa in keys:
            for x in aa:
                key=source+"/"+x
                v=rows[key]
                for i in range(128):
                    check_cover({"3":v},i,witnesses,key)
        full=get("full")
        probes=get("probes")
        pos=get("positive")
        assert pos.shape==(3,5,128,3) and probes.shape==(3,5,128,6)
        assert np.array_equal(pos,get("minimum")>0) and np.isfinite(get("minimum")).all()
        assert np.all(probes[:,:,:,0]==w)
        stable=full==w
        conflicts=pos[:,:,:,0]&(~stable|~(probes==w[:,None]).all(-1))
        assert not conflicts.any()
        result[source]=dict(correct=int((truth==w).sum()),distinct=len(set(w.tolist())),
                            replay_diff=int((full!=probes[:,:,:,-1]).sum()),max_error=float(get("base_error").max()))
        arrays[source]=dict(retained=stable,correct=full==truth,square=pos[:,:,:,0],wide=pos[:,:,:,1],scalar=pos[:,:,:,2])
    result["distinct"]=len(set(winners))
    for k in arrays["wiki"]:
        result[k]=table(np.concatenate([arrays[s][k] for s in sources],2),True)
    assert len(witnesses)==len(set(x["id"] for x in witnesses))
    save(d/(name+"_covers.json"),witnesses)
    print(len(witnesses),result)
    q=rows["lookup"]
    assert q["keys"]==[f"{i}/{o}/{s}" for i in range(48) for o in (0,1) for s in ("none","right","wrong")]
    truth=np.array(q["target"])
    assert truth.tolist()==[0,0,0,1,1,1]*48
    base=np.array(q["base"])
    post=np.array([[q["fits"][key] for key in aa] for aa in keys])
    assert np.isfinite(base).all() and np.isfinite(post).all()
    assert np.all(base[:,0]!=base[:,1]) and np.all(post[...,0]!=post[...,1])
    base,post=base.argmax(-1),post.argmax(-1)
    result["lookup"]={}
    for i,kind in enumerate(["none","right","wrong"]):
        ok=post[:,:,i::3]==truth[i::3]
        stable=post[:,:,i::3]==base[i::3]
        result["lookup"][kind]=dict(base=int((base[i::3]==truth[i::3]).sum()),
                 accuracy=ok.sum((1,2)).tolist(),preserved=stable.sum((1,2)).tolist(),
                 retained_errors=(stable&~ok).sum((1,2)).tolist(),both_orders=ok.reshape(3,5,48,2).all(-1).sum((1,2)).tolist())
    print(result["lookup"])
    save(d/(name+"_summary.json"),result)


if __name__=="__main__":
    import sys
    main("--fixed" in sys.argv)
