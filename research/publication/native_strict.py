"""Make an endpoint manifest covering every strict event in the three 64-read panels."""
import json,sys
from pathlib import Path


def cases(size):
    def load(k):
        return json.loads(Path("results/native_"+k+".json").read_bytes())
    controls=load("control_"+size+"_summary")
    final=load("final_"+size+"_evaluation")
    out=[]
    for prefix,list_seed in (("",112901),("again_",326101),("wide_",482319)):
        record=load(prefix+size+"_summary")
        decisions=final["fits"] if prefix=="wide_" else controls["by_fit"]
        for key,fit in record["by_fit"].items():
            if not decisions[key]["qualified"] or fit["step"]==32:continue
            queries=[[e["i"],e["unit"]] for e in record["events"] if e["key"]==key]
            if not queries:continue
            seed,rank=map(int,key.split("/"))
            out.append([list_seed,seed,rank,fit["step"],queries])
    n=sum(x["distinct"]["total"] for x in controls["qualified"].values())
    n+=load("wide_"+size+"_evaluation")["strict"]["total"]
    assert n==sum(len(x[-1]) for x in out)
    return out


if __name__=="__main__":
    size=sys.argv[1]
    assert size in ("small","large")
    m=cases(size)
    if m:
        Path("native_strict_"+size+".py").write_text(
            'from native_certificate import main\n\nCASES = '+repr(m)+
            '\n\nif __name__=="__main__":\n    main("'+size+'",CASES,"native_strict_")\n',encoding="utf8")
    print(size,len(m),sum(len(x[-1]) for x in m))
