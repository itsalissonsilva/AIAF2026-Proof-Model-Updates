"""Exact endpoints for the additional 2B lists, with no further selection of cases."""
import json
from pathlib import Path


def cases():
    p=Path("results")
    extra=json.loads((p/"native_opportunity_large_summary.json").read_bytes())
    src=json.loads((p/"native_final_large_evaluation.json").read_bytes())
    out=[]
    for k,fit in extra["by_fit"].items():
        if not fit["strict"] or not fit["events"]:continue
        seed,rank=map(int,k.split("/"))
        indexes=[[e["i"],e["unit"]] for e in extra["events"] if e["key"]==k]
        out.append([list(range(581121,581125)),seed,rank,src["fits"][k]["step"],indexes])
    assert sum(len(x[-1]) for x in out)==extra["strict"]["total"]
    return out


if __name__=="__main__":
    m=cases()
    if m:
        Path("native_extra_large.py").write_text(
            'from native_certificate import main\n\nCASES = '+repr(m)+
            '\n\nif __name__=="__main__":\n    main("large",CASES,"native_extra_")\n',encoding="utf8")
    print("extra",len(m),sum(len(x[-1]) for x in m))
