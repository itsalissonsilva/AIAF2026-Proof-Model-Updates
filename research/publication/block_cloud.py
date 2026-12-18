import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from one_block import run
from cloud_gemma import JBB, MODEL, REVISION

model = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json", "*.jinja", "tokenizer.model", "model.safetensors"]))
manifest = json.loads(Path("anchor_ids.json").read_text())
with safe_open(model / "model.safetensors", framework="pt") as weights:
    table = weights.get_tensor("model.embed_tokens.weight")
    readout = table[torch.tensor(manifest["pairs"])].float().numpy()
np.savez("readout.npz", **{"anchor_test.keys": np.array(manifest["keys"]), "anchor_pair_readout":readout})
bb = [Path(hf_hub_download("JailbreakBench/JBB-Behaviors", f"data/{s}-behaviors.csv",
                           repo_type="dataset", revision=JBB, token=False)) for s in ("benign", "harmful")]
del table
run(argparse.Namespace(model=model, trace=Path("readout.npz"), adapters=Path("results/depth_adapter.npz"),
                       previous=Path("results/depth.json"), benign=bb[0], harmful=bb[1], output=Path("results/one_block_capture.json"), depth=6))
result=json.loads(Path("results/one_block_capture.json").read_text())
rows=result.pop("rows")
print("MANIFEST",json.dumps(result),flush=True)
for row in rows:
    print("RESULT",json.dumps(row,separators=(",",":")),flush=True)
print("DONE",json.dumps({"rows":len(rows)}),flush=True)
