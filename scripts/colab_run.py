"""Google Colab Pro (High-RAM) entrypoint for the full Criteo benchmark.

Run this in a Colab notebook cell (``!python scripts/colab_run.py``) after the
repo is present in the working directory. It installs ``uplift`` in editable
mode, downloads and validates the full Criteo uplift dataset, partitions it,
runs the frozen v2 benchmark (validation selection, analysis-plan freeze,
single test read, paired bootstrap, A/B report, and the experimentation /
CUPED / DoWhy / semi-synthetic / policy pillars), and writes ``benchmark/``
artifacts including ``manifest.json``.

Environment overrides:
  COLAB_MAX_TRAIN / COLAB_MAX_VAL / COLAB_MAX_TEST  cap partition sizes.
  COLAB_NO_BOOTSTRAP=1                              skip the paired bootstrap.
  COLAB_DATA_DIR                                    reuse a prepared partition dir.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/content") if Path("/content").exists() else Path.cwd()
PROJ = Path(__file__).resolve().parents[1]
DATA = WORK / "criteo_data"
CRITEO_CACHE = WORK / "criteo"
BENCH = WORK / "benchmark"


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _install() -> None:
    _run(
        [
            sys.executable, "-m", "pip", "install",
            "--progress-bar", "off", "-e", str(PROJ),
        ]
    )
    sys.path.insert(0, str(PROJ / "src"))
    import importlib

    importlib.invalidate_caches()


def main() -> None:
    t0 = time.time()
    _install()
    DATA.mkdir(parents=True, exist_ok=True)
    BENCH.mkdir(parents=True, exist_ok=True)

    env = os.environ
    if env.get("COLAB_DATA_DIR"):
        data_dir = Path(env["COLAB_DATA_DIR"])
    else:
        t1 = time.time()
        _run(
            [
                sys.executable, "-m", "uplift.cli", "prepare-data",
                "--out", str(DATA),
                "--data-dir", str(CRITEO_CACHE),
            ]
        )
        print(f"prepare-data seconds={time.time() - t1:.1f}", flush=True)
        data_dir = DATA

    cmd = [
        sys.executable, "-m", "uplift.cli", "benchmark",
        "--data", str(data_dir),
        "--out", str(BENCH),
    ]
    for flag, var in (
        ("--max-train", "COLAB_MAX_TRAIN"),
        ("--max-val", "COLAB_MAX_VAL"),
        ("--max-test", "COLAB_MAX_TEST"),
    ):
        if env.get(var):
            cmd += [flag, env[var]]
    if env.get("COLAB_NO_BOOTSTRAP") == "1":
        cmd.append("--no-bootstrap")

    t2 = time.time()
    _run(cmd)
    print(f"benchmark seconds={time.time() - t2:.1f}", flush=True)
    print(f"total seconds={time.time() - t0:.1f} out={BENCH}", flush=True)


if __name__ == "__main__":
    main()
