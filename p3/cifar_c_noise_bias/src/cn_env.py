"""Record the environment: results/env.json (OS, CPU, Python, packages, data checksums, git).

No hostname, user name or absolute path is recorded (Work A finalization).

usage: python -I src/cn_env.py
"""

import json
import os
import platform
import subprocess
import sys
from importlib import metadata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cn_common import FETCH_RECORD, HERE, RESULTS  # noqa: E402


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


cpu = [
    s.split(":", 1)[1].strip()
    for s in open("/proc/cpuinfo")
    if s.startswith("model name")
]
env = {
    "os": run("lsb_release", "-ds") or platform.platform(),
    "kernel": platform.release(),
    "cpu": cpu[0] if cpu else platform.processor(),
    "logical_cpus": os.cpu_count(),
    "mem_total_kib": int(
        next(s.split()[1] for s in open("/proc/meminfo") if s.startswith("MemTotal"))
    ),
    "python": sys.version,
    "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
    "git_commit": run("git", "-C", str(HERE), "rev-parse", "HEAD"),
    "git_branch": run("git", "-C", str(HERE), "rev-parse", "--abbrev-ref", "HEAD"),
    "data": json.load(open(FETCH_RECORD)) if FETCH_RECORD.exists() else None,
}
RESULTS.mkdir(exist_ok=True)
json.dump(env, open(RESULTS / "env.json", "w"), indent=1, sort_keys=True)
print(json.dumps(env, indent=1, sort_keys=True))
