"""Recompute the numerical reports in an isolated directory without a GPU."""
from pathlib import Path
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def compare(x,y,path):
    if isinstance(x,dict):
        assert isinstance(y,dict) and set(x)==set(y),path
        for k in x:
            compare(x[k],y[k],path+"/"+k)
    elif isinstance(x,list):
        assert isinstance(y,list) and len(x)==len(y),path
        for i,(a,b) in enumerate(zip(x,y)):
            compare(a,b,path+"/"+str(i))
    elif isinstance(x,float):
        assert math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12),path
    else:
        assert type(x) is type(y) and x==y,path


def verify(tmp):
    results = tmp/"results"
    results.mkdir()
    for name in ("main","query","cert","local","stress","extension","replay"):
        shutil.copyfile(ROOT/"results"/f"mech_{name}.json",results/f"mech_{name}.json")
    for name,args in [("analysis",["cert","query"]),("local_check",[]),("stress_check",[]),
                      ("cases",[]),("extension_check",[]),("replay_check",[])]:
        run = subprocess.run([sys.executable,"-X","utf8",str(ROOT/f"mech_{name}.py"),*args],
                             cwd=tmp,stdout=subprocess.PIPE,check=True)
        assert run.stdout
    for key in ("main_summary","query_summary","cert_summary","witnesses","local_summary",
                "stress_summary","cases","extension_summary","replay_summary"):
        filename = f"mech_{key}.json"
        x = json.loads((results/filename).read_text(encoding="utf8"))
        y = json.loads((ROOT/"results"/filename).read_text(encoding="utf8"))
        compare(x,y,key)
        print("Verified",filename)


if __name__=="__main__":
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise RuntimeError("Verification needs Python assertions enabled.")
    with tempfile.TemporaryDirectory() as temp:
        verify(Path(temp))
