"""Check real updates of the configured model with the Lean input-space checker: jobs/run_rule.py [names ...]"""
import sys

sys.path.insert(0, "src")
import rule_run
import study
from common import load_cfg

study.setup(load_cfg())
rule_run.main(sys.argv[1:] or [n for n in rule_run.CASES])
