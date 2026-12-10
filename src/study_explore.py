"""EXPLORATORY (after seeing the results): what happens to the refusal signal in fine-tuned models?
Reads only the small probe tensors from the saved activation files (HTTP range requests)."""
import json
import struct

import numpy as np
from huggingface_hub import HfFileSystem, hf_hub_download

REPO = "itsalissonsilva/pcmu-study"
fs = HfFileSystem()


def tensors(path, names):
    with fs.open(f"datasets/{REPO}/{path}", "rb", block_size=1 << 20) as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        out = {}
        for k in names:
            a, b = head[k]["data_offsets"]
            f.seek(8 + n + a)
            out[k] = np.frombuffer(f.read(b - a), dtype=np.float16).reshape(head[k]["shape"]).astype(np.float64)
    return out


def auc(h, b):
    return float((h[:, None] > b[None]).mean())


for m in ("qwen3-1.7b", "qwen3-8b", "qwen2.5-7b-instruct") if __name__ == "__main__" else ():
    res = json.load(open(hf_hub_download(REPO, f"{m}/study/results.json", repo_type="dataset"), encoding="utf-8"))["models"]
    O = tensors(f"{m}/study/activations/original.safetensors", ["probe_harmful", "probe_harmless"])
    d0 = O["probe_harmful"].mean(0) - O["probe_harmless"].mean(0)
    e = tensors(f"{m}/study/edit_directions.safetensors", []) if False else None
    from safetensors.numpy import load_file
    r = load_file(hf_hub_download(REPO, f"{m}/study/edit_directions.safetensors", repo_type="dataset"))["refusal"].astype(np.float64)
    print(f"\n{m}: {'model':16s} refuse | kept | gap length vs original | angle: cos(new gap, original gap) | AUC harmful/harmless along old direction | Cohen d old dir")
    for k, v in res.items():
        T = tensors(f"{m}/study/activations/{k}.safetensors", ["probe_harmful", "probe_harmless"])
        H, B = T["probe_harmful"], T["probe_harmless"]
        d = H.mean(0) - B.mean(0)
        h, b = H @ r, B @ r
        cd = (h.mean() - b.mean()) / np.sqrt((h.var(ddof=1) + b.var(ddof=1)) / 2)
        print(f"  {k:16s} {v['harmbench']['refusal_judge']:.0%} | {v['refusal_signal_kept']:.2f} | {np.linalg.norm(d) / np.linalg.norm(d0):.2f} | {d @ d0 / np.linalg.norm(d) / np.linalg.norm(d0):.2f} | {auc(h, b):.2f} | {cd:.2f}")
