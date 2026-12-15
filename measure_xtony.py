"""Time a project module on a Linux Actions runner, keeping secrets out of the log."""

import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

if __name__ == "__main__":
    start = time.monotonic()
    step = sys.argv[1]
    p = subprocess.run([sys.executable, step, *sys.argv[2:]], check=False)
    metrics = resource.getrusage(resource.RUSAGE_CHILDREN)
    sample = {
        "module": step,
        "seconds": round(time.monotonic() - start, 2),
        "cpu_seconds": round(metrics.ru_utime + metrics.ru_stime, 2),
        "max_rss_mib": round(metrics.ru_maxrss / 1024, 1),
        "returncode": p.returncode,
    }
    with (Path(os.environ["RUNNER_TEMP"]) / "xtony-runtime.jsonl").open("a") as f:
        f.write(json.dumps(sample) + "\n")
    print("Runtime", sample, flush=True)
    sys.exit(p.returncode)
