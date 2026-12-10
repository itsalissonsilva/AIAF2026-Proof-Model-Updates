"""Print a job's stage changes and its check lines until it ends: python -P jobs/watch.py <job id>"""
import sys
import time

from huggingface_hub import fetch_job_logs, inspect_job

KEYS = ("[PASS]", "[FAIL]", "SMOKE", "timings:", "Error", "error:", "Traceback", "Build completed", "ERROR", "[DONE]", "STUDY COMPLETE", "AUDIT COMPLETE", "loaded2", "refusal examples",
        "nothing saved", "re-read", "already done", "CUDA out", "SEARCH COMPLETE", "protected sets", "RULE ", "baseline harmful", "ranked ")
job, last, seen, t0 = sys.argv[1], None, set(), time.time()
while time.time() - t0 < 6 * 3600:
    try:
        st = inspect_job(job_id=job).status
        if st.stage != last:
            print("stage", st.stage, st.message or "", flush=True)
            last = st.stage
        if st.stage in ("RUNNING", "COMPLETED", "ERROR", "CANCELED", "DELETED"):
            for line in fetch_job_logs(job_id=job):   # streams while the job runs
                line = line.rstrip()
                if line not in seen and any(k in line for k in KEYS):
                    print(line[:420], flush=True)
                seen.add(line)
        if st.stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            break
    except Exception as e:
        print("watch:", type(e).__name__, str(e)[:120], flush=True)
    time.sleep(15)
