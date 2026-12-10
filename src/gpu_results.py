"""Result files of the GPU studies, kept in artifacts/gpu/<model>/<study>.json.

  python -P src/gpu_results.py    copies them from the private dataset and removes model replies (needs access)
The report scripts (study_report, dose_report, margin_report, attn_report, attack_report) read the copies.
"""
import json
from pathlib import Path

REPO = "itsalissonsilva/pcmu-study"
OUT = Path(__file__).resolve().parents[1] / "artifacts" / "gpu"
MODELS = ("qwen3-1.7b", "qwen3-8b", "qwen2.5-7b-instruct")
STUDIES = ("study", "dose", "audit", "margin", "attn", "attack")


def load(model: str, study: str) -> dict:
    return json.loads((OUT / model / f"{study}.json").read_text(encoding="utf-8"))


def strip(x):
    """Drop saved prompts and replies; keep every number."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in ("samples", "reply", "replies", "prompt")}
    return [strip(v) for v in x] if isinstance(x, list) else x


def main() -> None:
    from huggingface_hub import hf_hub_download
    files = [(f"{m}/{s}/results.json", f"{m}/{s}.json") for m in MODELS for s in STUDIES]
    files += [(f"{m}/{a}", f"{m}/{b}") for m in MODELS[1:] for a, b in (("search/search.json", "search.json"), ("registry/v1/neuron_registry.json", "neuron_registry.json"))]
    for src, dst in files:
        x = json.loads(Path(hf_hub_download(REPO, src, repo_type="dataset", force_download=True)).read_text(encoding="utf-8"))
        p = OUT / dst
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(strip(x), separators=(",", ":")), encoding="utf-8", newline="\n")
        print(dst, p.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
