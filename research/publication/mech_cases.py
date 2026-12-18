"""Audit stable correct predictions and their changed intervention effects."""
import base64
import numpy as np
from mech_analysis import ARMS, ROOT, SEEDS, load, save


def case(prompt, i, base, before_ablated, record, j):
    table = [s.split(": ",1)[1] for s in prompt["text"].splitlines() if s.startswith("- ")]
    a,b = [table[k] for k in prompt["positions"]]
    w = prompt["target"]
    assert base["winner"][i]==w==record["winner"][j]
    old = base["margin"][i]-before_ablated[i]
    new = record["margin"][j]-record["ablated"][j]
    out = dict(index=i,prompt=prompt["text"],winner=a,rival=b,token=w,
               runner_up_gaps=[base["gap"][i],record["gap"][j]],
               intact=[base["margin"][i],record["margin"][j]],
               ablated=[before_ablated[i],record["ablated"][j]],effects=[old,new],
               reversal=old*new<0 and min(abs(old),abs(new))>=.05)
    if "amplitude" in record:
        out["query"] = [base["amplitude"][i],record["amplitude"][j]]
        out["query_reversal"] = bool(np.prod(out["query"])<0.0)
        out["read_norm"] = [base["size"][i],record["size"][j]]
    return out


def main():
    d,q,c = (load(k) for k in ("mech_main","mech_query","mech_cert"))
    r,u = d["rows"],q["rows"]
    assert d["meta"]["rev"]==q["meta"]["rev"]==c["meta"]["rev"]
    prompts = r["prompts"]
    ref = u["base"]
    assert ref["winner"]==r["base"]["winner"]
    assert ref["removed_winner"]==r["native"]["winner"]
    assert all(x["suffix_error"]<.001 for x in q["fits"])
    stress = r["stress"]
    i = stress["target_index"]
    a,b = [np.frombuffer(base64.b64decode(s),dtype="<f4").astype(float) for s in stress["factors"]]
    assert np.linalg.norm(a)*np.linalg.norm(b)<=stress["budget"]
    check = stress["check"]
    assert check["indices"]==[i]
    sample = case(prompts[i],0,check["ref"],check["minus"]["margin"],
                  {**check["new"],"ablated":check["other"]["margin"]},0)
    sample["index"] = i
    sample["norm"] = float(np.linalg.norm(a)*np.linalg.norm(b))
    folded = []
    for seed in SEEDS:
        result = u[str(seed)]
        for j,i in enumerate(result["indices"]):
            row = case(prompts[i],i,ref,ref["ablated"],result["folded"],j)
            old = case(prompts[i],i,ref,ref["ablated"],result,i)
            assert row["reversal"]==old["reversal"] and row["query_reversal"]==old["query_reversal"]
            assert result["folded"]["removed_winner"][j]==result["removed_winner"][i]
            folded.append(dict(seed=seed,**row))
    folded.sort(key=lambda v:(v["reversal"],v["query_reversal"],min(map(abs,v["effects"]))),reverse=True)
    verified = []
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{seed}/{arm}"
            run = r[key]
            for i,(sign,gap,joint,sep,cap,drift,lo,hi) in enumerate(c["rows"][key]):
                if (gap-joint)*lo<=cap*drift:
                    continue
                if r["base"]["winner"][i]!=prompts[i]["target"] or run["winner"][i]!=prompts[i]["target"]:
                    continue
                sample_row = case(prompts[i],i,r["base"],r["native"]["margin"],run,i)
                lower = 32*((gap-joint)*lo-cap*drift)/(hi*lo)
                assert min(x*sign for x in sample_row["effects"])>=lower-1e-4
                verified.append(dict(key=key,sign=sign,lower=lower,**sample_row))
    verified.sort(key=lambda v:v["lower"],reverse=True)
    by_style = {}
    for style in range(2,6):
        indices = [j for j,p in enumerate(prompts) if p["pair"].split("/")[1]==str(style)]
        assert len(indices)==64
        correct = [j for j in indices if ref["winner"][j]==prompts[j]["target"]]
        x = [case(prompts[j],j,ref,ref["ablated"],u[str(seed)],j)
             for seed in SEEDS for j in correct if u[str(seed)]["winner"][j]==ref["winner"][j]]
        by_style[style] = dict(correct=len(correct),stable_correct=len(x),
            reversals=sum(v["reversal"] for v in x),both=sum(v["reversal"] and v["query_reversal"] for v in x))
    stable = [case(prompt,i,ref,ref["ablated"],u["zero"],i) for i,prompt in enumerate(prompts)
              if ref["winner"][i]==prompt["target"]==u["zero"]["winner"][i]]
    assert all(v["effects"][1]==0 for v in stable)
    zero = max(stable,key=lambda v:abs(v["effects"][0]))
    out = dict(folded=folded,stress=sample,zero=zero,by_style=by_style,
               certified_stable_correct=len(verified),certified_examples=verified[:3])
    save(ROOT/"mech_cases.json",out)
    for key,val in out.items():
        print(key,val[:1] if isinstance(val,list) else val)


if __name__=="__main__":
    main()
