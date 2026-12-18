"""Check folded replays, read substitutions, and exact signs at the four selected inputs."""
from mech_analysis import ROOT, load, save
from mech_local_check import inverse, quad


def main():
    extra = load("mech_extension")
    replay = load("mech_replay")
    meta,data = replay["meta"],replay["rows"]
    assert meta["rev"]==extra["meta"]["rev"] and meta["unit"]==extra["meta"]["unit"]
    assert meta["sha256"]==next(v["sha256"] for v in extra["fits"] if v["seed"]==meta["seed"])
    assert len(meta["indices"])==len(set(meta["indices"]))==4
    assert load("mech_extension_summary")["counts"]["reversed_correct"]["count"]==4
    z = meta["grid"]
    assert z==1<<80
    x = data["local"]
    b = x["coeff"]
    inv = inverse(x["gram"])
    norm = quad(b,x["gram"])
    errors = []
    cases = []
    for j,i in enumerate(meta["indices"]):
        row = extra["rows"]["prompts"][i]
        effects,swaps,query,gaps = [],[],[],[]
        for k,s,t in (("base","base","base_with_post"),("post",str(meta["seed"]),"post_with_base")):
            ref = extra["rows"][s]
            folded = data[k]
            assert ref["winner"][i]==folded["winner"][j]==row["target"]
            assert folded["gap"][j]>0
            for name in ("margin","ablated","gap","amplitude"):
                errors.append(abs(ref[name][i]-folded[name][j]))
            errors.append(abs(data[k+"_removed"][j]-folded["ablated"][j]))
            effects.append(folded["margin"][j]-folded["ablated"][j])
            swaps.append(data[t][j]-folded["ablated"][j])
            query.append(folded["amplitude"][j])
            gaps.append(folded["gap"][j])
        assert effects[0]*effects[1]<0 and min(map(abs,effects))>=.05
        av = x["av"][j]
        base = x["score"][j]*z
        new = base+sum(u*v for u,v in zip(av,b))
        assert base*query[0]>0 and new*query[1]>0
        bound = norm*quad(av,inv)
        assert (new-base)**2<=bound
        cases.append(dict(index=i,**row,query=query,gaps=gaps,effects=effects,swapped=swaps,
                          follows_recipient=all(u*v>0 for u,v in zip(effects,swaps)),
                          sign_on_path=base*new>0,sign_in_family=base**2>bound))
    assert max(errors)<.001
    print("Max discrepancy",max(errors))
    for row in cases:
        print(row)
    save(ROOT/"mech_replay_summary.json",dict(seed=meta["seed"],max_error=max(errors),cases=cases))


if __name__=="__main__":
    main()
