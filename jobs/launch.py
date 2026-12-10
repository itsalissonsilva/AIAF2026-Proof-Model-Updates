"""Launch a script from this checkout as a Hugging Face Job.

The code is sent inside the job request (a small tar.gz in an environment variable), so
the job needs no GitHub access and no tokens: everything it downloads is public.
  python -P jobs/launch.py jobs/smoke.py --flavor t4-small --timeout 40m [--dry-run]
Always prints the maximum possible cost (flavor price x timeout) before starting.
"""
from __future__ import annotations

import argparse
import base64
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "pytorch/pytorch:2.10.0-cuda12.6-cudnn9-runtime"
FILES = ["configs/*.yaml", "jobs/*", "src/*.py", "lean/*.lean", "lean/PCMU/*.lean", "lean/lean-toolchain", "lean/lake-manifest.json",
         "artifacts/registry/v1/neuron_registry.json", "artifacts/gpu/*/neuron_registry.json", "artifacts/decision_interventions.csv"]
MAX_ENV = 120_000  # Linux allows 128 KiB per environment string


def bundle(skip: tuple = ()) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as t:
        for pat in FILES:
            for p in sorted(ROOT.glob(pat)):
                if p.is_file() and p.name not in skip and not p.name.startswith(("mirror_", "connectome", "build_connectome")) and not p.name.endswith(("_report.py", "study_refind.py", "audit_check.py")):
                    data = p.read_bytes()
                    if p.suffix in {".sh", ".py", ".txt", ".lean", ".yaml"}:
                        data = data.replace(b"\r\n", b"\n")
                    ti = tarfile.TarInfo(p.relative_to(ROOT).as_posix())
                    ti.size = len(data)
                    t.addfile(ti, io.BytesIO(data))
    s = base64.b64encode(buf.getvalue()).decode()
    if len(s) > MAX_ENV:
        raise SystemExit(f"bundle is {len(s):,} characters; the limit is {MAX_ENV:,}")
    return s


def minutes(t: str) -> float:
    return float(t[:-1]) * {"m": 1, "h": 60, "s": 1 / 60}[t[-1]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("script", help="script and its arguments, quoted")
    ap.add_argument("--flavor", default="t4-small")
    ap.add_argument("--timeout", default="40m")
    ap.add_argument("--config", default="experiment.yaml")
    ap.add_argument("--no-lean", action="store_true")
    ap.add_argument("--study", default="study")
    ap.add_argument("--retry", action="store_true", help="restart on failure with smaller batches")
    ap.add_argument("--hub", default="", help="private dataset repo for results; passes the local login to the job as a secret")
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--requirements", default="jobs/requirements.txt")
    ap.add_argument("--env", action="append", default=[], help="NAME=VALUE, not for secrets")
    ap.add_argument("--skip", default="", help="file names to leave out of the bundle, when it is too big")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import get_token, run_job
    from huggingface_hub.utils import get_session
    price = {h["name"]: h["unitCostUSD"] for h in get_session().get("https://huggingface.co/api/jobs/hardware", timeout=30).json()}[a.flavor]
    b = bundle(tuple(a.skip.split(",")))
    print(f"bundle {len(b):,} chars; {a.flavor} at ${price * 60:.2f}/h; maximum cost ${price * minutes(a.timeout):.2f} (timeout {a.timeout})")
    cmd = ("set -euo pipefail; command -v python >/dev/null || ln -s \"$(command -v python3)\" /usr/local/bin/python; mkdir -p /tmp/work && cd /tmp/work; "
           "python -c \"import os,base64,io,tarfile; tarfile.open(fileobj=io.BytesIO(base64.b64decode(os.environ['PCMU_BUNDLE'])),mode='r:gz').extractall('.')\"; "
           f"unset PCMU_BUNDLE; pip install -q --break-system-packages --root-user-action=ignore -r {a.requirements} 2>&1 | tail -2; "
           + ("" if a.no_lean else "bash jobs/setup_lean.sh; ")
           + (f"bash jobs/retry.sh {a.script}" if a.retry else f"python -P {a.script}"))
    if a.dry_run:
        print(cmd)
        return
    job = run_job(image=a.image, command=["bash", "-c", cmd], flavor=a.flavor, timeout=a.timeout,
                  env={"PCMU_BUNDLE": b, "PYTHONPATH": "src", "PCMU_CONFIG": a.config, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                       "TOKENIZERS_PARALLELISM": "false", "PCMU_HUB": a.hub, "PCMU_STUDY": a.study, **dict(x.split("=", 1) for x in a.env)},
                  secrets={"HF_TOKEN": get_token()} if a.hub else None)
    print("job", job.id, job.url)


if __name__ == "__main__":
    main()
