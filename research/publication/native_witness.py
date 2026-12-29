"""Replay all primary reversals passing the final accuracy rule."""
import json,sys
from pathlib import Path


def cases(size):
    stem="results/native_final_"+size
    evaluation=json.loads(Path(stem+"_evaluation.json").read_bytes())
    unit=evaluation["primary"]
    events=json.loads(Path(stem+"_summary.json").read_bytes())["events"]
    manifest=[]
    for key,f in evaluation["fits"].items():
        if not f["qualified"]:continue
        indexes=[[e["i"],unit] for e in events if e["key"]==key and e["unit"]==unit]
        if not indexes:continue
        seed,rank=map(int,key.split("/"))
        manifest.append([482319,seed,rank,f["step"],indexes])
    assert sum(len(r[-1]) for r in manifest)==evaluation["outcomes"][str(unit)]["strict"]["events"]
    return manifest


if __name__=="__main__":
    size=sys.argv[1]
    assert size in ("small","large")
    m=cases(size)
    if m:
        Path("native_witness_"+size+".py").write_text(
            'from native_certificate import main\n\nCASES = '+repr(m)+
            '\n\nif __name__=="__main__":\n    main("'+size+'",CASES,"native_witness_")\n',encoding="utf8")
    print(size,len(m),sum(len(x[-1]) for x in m))
