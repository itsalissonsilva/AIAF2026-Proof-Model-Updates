"""Download the pinned base model and the JBB-Behaviors prompt set."""
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    p = cfg["prompts"]
    for f in p["files"]:
        hf_hub_download(p["repo"], f, repo_type="dataset", revision=p["revision"],
                        local_dir=ROOT / "data" / "prompts")
    print("prompts ok")

    m = cfg["model"]
    path = snapshot_download(
        m["repo"], revision=m["revision"],
        local_dir=ROOT / "data" / "models" / m["repo"].split("/")[-1],
        allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE"],
    )
    print("model ok:", path)


if __name__ == "__main__":
    main()
