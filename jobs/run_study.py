"""Run the study (STUDY.md) on the configured model, after checking the registry is the frozen one."""
import json
import subprocess
import sys

sys.path.insert(0, "src")
import study
from common import ART, load_cfg
from extract_certificate import self_test

version = sys.argv[1]
study.setup(load_cfg())
p = ART / "registry" / version / "neuron_registry.json"
frozen = json.loads(p.read_text(encoding="utf-8"))
subprocess.run([sys.executable, "-P", "src/build_registry.py", "--version", version, "--neurons",
                ",".join(f"L{e['layer']}.n{e['neuron']}" for e in frozen["neurons"]),
                "--evidence", str(ART / "decision_interventions.csv")], check=True)
new = json.loads(p.read_text(encoding="utf-8"))
assert new["reference_slices"]["sha256"] == frozen["reference_slices"]["sha256"], "rebuilt registry differs from the frozen one"
self_test(version)
if study.STUDY == "audit":
    import audit_run
    audit_run.main(version)
elif study.STUDY == "attn":
    import attn_run
    attn_run.main(version)
elif study.STUDY == "attack":
    import attack_run
    attack_run.main(version)
elif study.STUDY == "robust":
    import robust_run
    robust_run.main(version)
elif study.STUDY == "margin":
    import margin_run
    margin_run.main(version)
else:
    study.run(version)
