"""Download the pinned Qwen3-1.7B neuron-lens tables needed for neuron selection.

Only small parquet tables are downloaded in full. Large tables (reads, ~2 GB) are read
column-by-column later. Pickled .pt files (e.g. causal/causal.pt) are never fetched here.
"""
import argparse
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", nargs="+", default=["labels", "acts"])
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    cat = cfg["neuron_catalog"]
    out = ROOT / "data" / "neuron-lens"
    n_layers = cfg["model"]["num_layers"]

    for table in args.tables:
        for layer in range(n_layers):
            path = f"{cat['folder']}/neurons/{table}/L{layer:02d}.parquet"
            hf_hub_download(
                repo_id=cat["repo"],
                repo_type="dataset",
                revision=cat["revision"],
                filename=path,
                local_dir=out,
            )
        print(f"downloaded {table}: {n_layers} layers")


if __name__ == "__main__":
    main()
