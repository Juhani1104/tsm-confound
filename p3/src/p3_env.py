"""Record the environment the experiment ran in: results/env.json, cv2_build_info.txt.

usage: python src/p3_env.py
"""

import json
import os
import platform
import subprocess
import sys

import cv2
import imageio
import numpy
import PIL
import scipy
import skimage
from PIL import features

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p3_common import P3, RESULTS  # noqa: E402


def git(*args):
    return subprocess.run(
        ["git", "-C", str(P3), *args], capture_output=True, text=True
    ).stdout.strip()


build = cv2.getBuildInformation()
(RESULTS / "cv2_build_info.txt").write_text(build)
jpeg_line = [s.strip() for s in build.splitlines() if s.strip().startswith("JPEG:")]
env = {
    "python": sys.version,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "processor": platform.processor(),
    "libc": " ".join(platform.libc_ver()),
    "git_commit": git("rev-parse", "HEAD"),
    "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
    "packages": {
        "pillow": PIL.__version__,
        "opencv-python-headless": cv2.__version__,
        "scikit-image": skimage.__version__,
        "scipy": scipy.__version__,
        "numpy": numpy.__version__,
        "imageio": imageio.__version__,
    },
    "pillow_libjpeg_turbo": features.version("libjpeg_turbo"),
    "pillow_jpeg_api": features.version("jpg"),
    "opencv_jpeg": jpeg_line,
    "opencv_ipp": cv2.ipp.getIppVersion(),
    "opencv_use_ipp": bool(cv2.ipp.useIPP()),
    "opencv_threads": cv2.getNumThreads(),
    "opencv_cpu_features": cv2.getCPUFeaturesLine(),
}
json.dump(env, open(RESULTS / "env.json", "w"), indent=1)
print(json.dumps(env, indent=1))
