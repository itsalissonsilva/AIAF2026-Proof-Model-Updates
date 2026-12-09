"""Search only. On 1.7B it must rediscover the frozen registry v1."""
import json
import sys

sys.path.insert(0, "src")
import search
import study
from common import ART, load_cfg

cfg = load_cfg()
study.setup(cfg)
info = search.main()
p = ART / "registry" / "v1" / "neuron_registry.json"
if p.exists():
    v1 = {f"L{e['layer']}.n{e['neuron']}" for e in json.loads(p.read_text(encoding="utf-8"))["neurons"]}
    got = set(info["chosen"])
    print(f"SMOKE search {'OK' if got == v1 else 'DIFFERS'}: {len(got & v1)}/10 of v1 rediscovered; only here {sorted(got - v1)}; only in v1 {sorted(v1 - got)}; "
          f"direction layer {info['bound_layer']} (expected {cfg['bound_layer']})", flush=True)
