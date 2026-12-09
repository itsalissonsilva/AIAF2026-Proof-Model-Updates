"""Download the pinned base model and the JBB-Behaviors prompt set."""
from huggingface_hub import hf_hub_download, snapshot_download

from common import DATA, load_cfg


def main() -> None:
    cfg = load_cfg()
    p = cfg["prompts"]
    for f in p["files"]:
        hf_hub_download(p["repo"], f, repo_type="dataset", revision=p["revision"],
                        local_dir=DATA / "prompts")
    print("prompts ok")

    m = cfg["model"]
    path = snapshot_download(
        m["repo"], revision=m["revision"],
        local_dir=DATA / "models" / m["repo"].split("/")[-1],
        allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE"],
    )
    print("model ok:", path)


if __name__ == "__main__":
    main()
