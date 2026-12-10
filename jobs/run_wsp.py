"""GPU side of the weight-space programming pilot: jobs/run_wsp.py prep | run <minutes>"""
import sys

sys.path.insert(0, "src")
import study
from common import load_cfg

study.setup(load_cfg())
import wsp_job

wsp_job.prep() if sys.argv[1] == "prep" else wsp_job.run(float(sys.argv[2]), sys.argv[1] == "final")
