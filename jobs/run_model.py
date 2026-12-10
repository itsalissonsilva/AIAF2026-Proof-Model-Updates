"""One model from scratch: neuron search -> frozen registry -> study. Everything is saved to
the private hub repo, so a restart (same job or a new one) continues where it stopped."""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "src")
import study
from common import ART, load_cfg
from extract_certificate import self_test

cfg = load_cfg()
if not study.QUICK:
    study.setup(cfg)
api, repo, folder = study.hub()


def sync(direction: str, sub: str) -> None:
    if not api:
        return
    if direction == "up":
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(ART / sub), path_in_repo=f"{folder}/{sub}", commit_message=f"{folder}: {sub}",
                          ignore_patterns=["*.cert"])
    elif not (ART / sub).exists():
        from huggingface_hub import snapshot_download
        got = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{folder}/{sub}/*"])) / folder / sub
        if got.exists():
            (ART / sub).mkdir(parents=True, exist_ok=True)
            for f in got.iterdir():
                (ART / sub / f.name).write_bytes(f.read_bytes())
            print(f"  already done: {sub} restored", flush=True)


sync("down", "search")
if not (ART / "search" / "search.json").exists():
    import search
    search.main()
    sync("up", "search")
info = json.loads((ART / "search" / "search.json").read_text())

sync("down", "registry/v1")
if not (ART / "registry" / "v1" / "neuron_registry.json").exists():
    subprocess.run([sys.executable, "-P", "src/build_registry.py", "--version", "v1", "--neurons", ",".join(info["chosen"]),
                    "--evidence", str(ART / "search" / "evidence.csv"), "--rationale", "Automatic rule in STUDY.md"], check=True)
    sync("up", "registry/v1")
self_test("v1")
if study.STUDY == "audit":
    import audit_run
    audit_run.main("v1")
elif study.STUDY == "attn":
    import attn_run
    attn_run.main("v1")
elif study.STUDY == "attack":
    import attack_run
    attack_run.main("v1")
elif study.STUDY == "robust":
    import robust_run
    robust_run.main("v1")
elif study.STUDY == "margin":
    import margin_run
    margin_run.main("v1")
else:
    study.run("v1")
