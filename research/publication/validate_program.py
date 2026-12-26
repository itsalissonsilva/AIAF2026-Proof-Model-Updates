"""Replay the validation analyses offline in scratch space. Does not run paid jobs."""
from pathlib import Path
from contextlib import redirect_stdout
import subprocess,sys,tempfile,shutil,os,runpy,json,io
from program_audit import compare


def main():
    here=Path(__file__).resolve().parent
    lean=here.parents[1]/"lean"
    studies=[
        ("read_analysis.py","read_summary"),
        ("norm_analysis.py","norm_summary"),
        ("confirm_analysis.py","confirm_summary"),
        ("retry_analysis.py","retry_summary"),
        ("matched_analysis.py","matched_summary matched_covers"),
        ("matched_analysis.py --fixed","fixed_summary fixed_covers"),
        ("pair_decisions.py","pair_decisions pair_lean"),
        ("pair_summary.py","pair_summary"),
        ("pair_inference.py","pair_inference"),
        ("recheck_pair.py",""),
        ("holdout_analysis.py","holdout_summary")]
    reports=json.loads((here/"results/archive_audit.json").read_bytes())
    assert not reports["differences"] and all(not r["code"] for r in reports["commands"].values())
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1")
    start=Path.cwd()
    opts=sys.argv[:]
    with tempfile.TemporaryDirectory() as temp:
        scratch=Path(temp)
        shutil.copytree(here/"results",scratch/"results")
        try:
            os.chdir(scratch)
            for cmd,outputs in studies:
                args=cmd.split()
                sys.argv=[str(here/args[0])]+args[1:]
                for s in outputs.split():
                    (scratch/"results"/(s+".json")).unlink()
                with redirect_stdout(io.StringIO()) as stream:
                    runpy.run_path(sys.argv[0],run_name="__main__")
                for s in outputs.split():
                    path=Path("results")/(s+".json")
                    assert compare(json.loads((here/path).read_bytes()),json.loads(path.read_bytes())),s
                print("Replayed",cmd,flush=True)
            if "--python-only" not in opts:
                for k in ("matched","fixed"):
                    path=(scratch/"results"/(k+"_covers.json"))
                    n=len(json.loads(path.read_bytes()))
                    out=subprocess.check_output(["lean","--run","ScaleCover.lean",str(path)],cwd=lean,env=env,text=True)
                    assert f"ACCEPT {n} scale covers" in out
                    print(out.strip())
                subprocess.run([sys.executable,str(here/"test_centered.py")],env=env,check=True)
        finally:
            sys.argv=opts
            os.chdir(start)


if __name__=="__main__":
    assert __debug__
    main()
