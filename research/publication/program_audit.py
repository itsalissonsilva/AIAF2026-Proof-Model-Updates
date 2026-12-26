"""Verify the previous studies in scratch space without overwriting published data."""
from pathlib import Path
import sys,shutil,json,subprocess,tempfile,time,os,hashlib,math

def compare(x,y):
    if isinstance(x,dict):
        return isinstance(y,dict) and x.keys()==y.keys() and all(compare(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return isinstance(y,list) and len(x)==len(y) and all(compare(a,b) for a,b in zip(x,y))
    if isinstance(x,float):
        return math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-12)
    return type(x)==type(y) and x==y

def audit(root,scratch):
    pub=root/"research/publication"
    lean=root/"lean"
    results=scratch/"results"
    shutil.copytree(pub/"results",results)
    for p in pub.glob("*.py"):
        shutil.copyfile(p,scratch/p.name)
    commands=[
       "test_suffix.py","summarize_followup.py --results results","audit_results.py replicate",
       "audit_results.py integer_vocab","validate_replication.py integer_rows","audit_results.py one_block",
       "validate_replication.py trained_block","validate_replication.py trained_block_linear",
       "audit_results.py responses","summarize_joint.py","summarize_joint.py --run joint_news --methods plain template random",
       "summarize_joint.py --run joint_topics --methods plain template random","audit_joint.py","pending_joint.py",
       "summarize_refine.py","mech_verify.py"]
    report = dict(commands={},differences=[],verified=[],input_hashes={})
    def run(cmd,args,cwd):
        start=time.monotonic()
        r=subprocess.run(args,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1"))
        status = dict(code=r.returncode,seconds=round(time.monotonic()-start,3))
        output=r.stdout.decode("utf8",errors="replace").strip().splitlines()
        if cmd.startswith("test_") and not r.returncode:
            assert "passed" in " ".join(output)
        if cmd.startswith(("lean","test_")) or r.returncode:
            status["message"]=" ".join(output[-3:])[:390].replace(str(root),"<repo>").replace(str(scratch),"<scratch>")
        report["commands"][cmd]=status
        print(cmd,status,flush=True)
    before={p.name:p.stat().st_mtime_ns for p in results.glob("*.json")}
    pytest=[sys.executable,"-m","pytest","-q","-p","no:cacheprovider"]
    run("test_exact_bounds.py",pytest+["test_exact_bounds.py"],root/"research")
    for c in commands:
        run(c,(pytest if c.startswith("test_") else [sys.executable])+c.split(),scratch)
    for p in sorted(results.glob("*.json")):
        origin=pub/"results"/p.name
        if not origin.exists():
            report["differences"].append(p.name)
            continue
        report["input_hashes"][p.name]=hashlib.sha256(origin.read_bytes()).hexdigest()
        if before[p.name]==p.stat().st_mtime_ns:
            continue
        ok=compare(json.loads(origin.read_bytes()),json.loads(p.read_bytes()))
        report["verified" if ok else "differences"].append(p.name)
    for proof,name in [("Suffix","suffix_witnesses"),("Suffix","qwen_witnesses"),
                       ("Vocabulary","vocabulary_witnesses"),("Vocabulary","row_witnesses"),
                       ("Intervention","mech_witnesses")]+[("ScaleCover",f"joint_{x}_covers") for x in ("main","news","topics","refine")]:
        args=["lean","--run",proof+".lean",str(results/(name+".json"))]
        if "refine" in name: args.append("refined")
        run("lean "+name,args,lean)
    return report

if __name__=="__main__":
    assert __debug__
    root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as folder:
        result=audit(root,Path(folder))
    print("Reproduced",result["verified"],"differ",result["differences"])
    Path("program_audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    sys.exit(int(bool(result["differences"]) or any(r["code"] for r in result["commands"].values())))
