"""Resume the authorized AOI workflow after the running CPU trainer exits."""

import csv
import subprocess
import sys
import time
from pathlib import Path

import psutil


def training_running():
    for process in psutil.process_iter(["cmdline"]):
        command = process.info["cmdline"] or []
        if "scripts.train" in command and "aoi_rgb_cpu" in command:
            return True
    return False


def main():
    while training_running():
        time.sleep(10)
    with Path("runs/aoi_rgb_cpu/results.csv").open() as stream:
        epochs = list(csv.DictReader(stream))
    if len(epochs) != 8:
        raise RuntimeError(f"Expected completed eight-epoch run; found {len(epochs)}")
    for module in ["scripts.fit_aoi_threshold", "scripts.compare_aoi", "scripts.report_aoi"]:
        print(f"Starting {module}", flush=True)
        subprocess.run([sys.executable, "-u", "-m", module], check=True)
    print("AOI training, validation selection and fresh comparison completed.", flush=True)


if __name__ == "__main__":
    main()
