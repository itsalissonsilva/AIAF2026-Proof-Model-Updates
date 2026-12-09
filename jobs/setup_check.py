"""Checks only the job environment (packages + Lean checker); run on cpu-basic for pennies."""
import subprocess
import sys

sys.path.insert(0, "src")
import peft, torch, transformers  # noqa: E401

from extract_certificate import CHECKER

print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
open("bad.cert", "w").write("PCMU-CERT 1\ncount 1\nvec a 0 1 2\nc 3f80c000\nr 3f80c001\n")
open("ok.cert", "w").write("PCMU-CERT 1\ncount 1\nvec a 0 1 2\nc 3f80c000\nr 3f80c000\n")
ok, bad = (subprocess.run([str(CHECKER), f]).returncode for f in ("ok.cert", "bad.cert"))
print("SMOKE setup", "OK" if (ok, bad) == (0, 1) else f"FAILED ({ok}, {bad})")
sys.exit(0 if (ok, bad) == (0, 1) else 1)
