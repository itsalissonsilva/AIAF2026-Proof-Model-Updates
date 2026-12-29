"""Replay all published unscaled results and compare with the archived summaries."""
import os
from contextlib import redirect_stdout
from pathlib import Path
import io,json,tempfile,shutil,runpy

from program_audit import compare
from native_analysis import analyze
from native_single import main as single
from native_control_analysis import main as control
from native_endpoint_check import main as certificates
from native_final_analysis import main as final
from native_witness import cases
from native_strict import cases as strict_cases
from native_wide_analysis import main as wide
from native_opportunity_analysis import main as opportunity
from native_extra import cases as extra_cases
from native_analysis import load


def main():
    home=Path(__file__).resolve().parent
    cwd=Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/"results"
        d.mkdir()
        for k in ("mech_main","mech_extension","read_replication","confirm_read","pair_holdout"):
            p=home/"results"/(k+".json")
            shutil.copyfile(p,d/p.name)
        for p in (home/"results").glob("native_*.json.gz"):
            shutil.copyfile(p,d/p.name)
        ledger=json.loads((home/"results/native_runs.json").read_bytes())
        expected={"native_"+p+s for p in ("","again_","control_","cert_","final_") for s in ("small","large")}
        assert len(set(job["job"] for job in ledger))==len(ledger)
        def verify(k):
            f=d/("native_"+k+".json")
            gold=home/"results"/f.name
            assert compare(json.loads(gold.read_bytes()),json.loads(f.read_bytes())),k
        try:
            os.chdir(tmp)
            for job in ledger:
                assert job["status"]=="COMPLETED"
                data=load(job["run"])
                m=data["meta"]
                assert job["run"]==m["mode"] and job["revision"]==m.get("rev",m.get("revision"))
                assert job["application_seconds"]==data["done"]["elapsed"]
                assert job["peak_allocated_bytes"]==data["done"]["peak"]
            for size in ("small","large"):
                for pre in ("","again_"):
                    with redirect_stdout(io.StringIO()):
                        analyze("native_"+pre+size)
                    verify(pre+size+"_summary")
                with redirect_stdout(io.StringIO()):
                    control(size)
                    certificates(size)
                    analyze("native_final_"+size)
                    final(size)
                for suffix in ("_summary","_evaluation"):
                    verify("final_"+size+suffix)
                for k in ("control_","cert_"):verify(k+size+"_summary")
                if cases(size):
                    expected.add("native_witness_"+size)
                    certificates(size,True)
                    verify("witness_"+size+"_summary")
                    report=json.loads((d/("native_witness_"+size+"_summary.json")).read_bytes())
                    totals=report["totals"]
                    assert totals["joint"]==totals["n"]==totals["flipped"]
                expected.add("native_wide_"+size)
                with redirect_stdout(io.StringIO()):
                    analyze("native_wide_"+size)
                    wide(size)
                for suffix in ("_summary","_evaluation"):
                    verify("wide_"+size+suffix)
                if strict_cases(size):
                    expected.add("native_strict_"+size)
                    certificates(size,strict=True)
                    verify("strict_"+size+"_summary")
                print("Verified",size,"fits, accuracy panels, read replays and witnesses",flush=True)
            with redirect_stdout(io.StringIO()):
                opportunity()
            verify("opportunity_large_summary")
            expected.add("native_opportunity_large")
            if extra_cases():
                expected.add("native_extra_large")
                certificates("large",extra=True)
                verify("extra_large_summary")
            assert {j["run"] for j in ledger}==expected
            assert {f.name.split(".")[0] for f in d.glob("*.json.gz")}==expected
            with redirect_stdout(io.StringIO()):
                single()
                runpy.run_path(str(home/"native_pooled.py"),run_name="__main__")
                runpy.run_path(str(home/"native_effects.py"),run_name="__main__")
            verify("effects")
            verify("pooled")
            verify("single")
            print("Verified pooled results, read selection and intervention summaries")
        finally:
            os.chdir(cwd)


if __name__=="__main__":
    assert __debug__
    main()
