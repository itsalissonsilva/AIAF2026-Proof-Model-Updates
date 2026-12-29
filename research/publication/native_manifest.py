"""Choose up to four strongest events per qualifying fit for exact checks."""
import json,sys
from pathlib import Path
from native_single import choose


def manifest(size):
    out=[]
    for label,listseed in (("native_",112901),("native_again_",326101)):
        obj=json.loads(Path(f"results/{label}{size}_summary.json").read_bytes())
        if label=="native_": single=choose(obj)
        for key,fit in obj["by_fit"].items():
            if not fit["passes"] or not fit["retrieval_ok"] or not fit["events"]: continue
            seed,rank=map(int,key.split("/"))
            events=[e for e in obj["events"] if e["key"]==key]
            # Reserve the best case for the read selected from the initial panel.
            events.sort(key=lambda e:(-min(abs(e["base"]),abs(e["post"])),e["i"],e["unit"]))
            top=next((e for e in events if e["unit"]==single),events[0])
            rows=([top]+[e for e in events if e!=top])[:4]
            out.append([listseed,seed,rank,fit["step"],[[e["i"],e["unit"]] for e in rows]])
    return out


if __name__=="__main__":
    size=sys.argv[1]
    assert size in ("large","small")
    m=manifest(size)
    assert m
    Path("native_cert_"+size+".py").write_text('from native_certificate import main\n\nCASES = '+repr(m)+'\n\nif __name__=="__main__":\n    main("'+size+'",CASES)\n',encoding="utf8")
    print(size,len(m),sum(len(x[-1]) for x in m))
