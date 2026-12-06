"""Task runner with the same targets as the Makefile, for machines without GNU make.

    python -m retention_rl.run all          everything, from data/raw to report/main.pdf
    python -m retention_rl.run q1 q2        selected targets, in the order given
    python -m retention_rl.run --list       show the targets

Each target runs its steps as `python -m <module> <args>`; a failing step stops the run.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

TARGETS: dict[str, list[list[str]]] = {
    "data": [["retention_rl.data.load", "extract"], ["retention_rl.data.load", "inspect"],
             ["retention_rl.data.cohort", "union"], ["retention_rl.data.cohort", "cohort"],
             ["retention_rl.data.cohort", "logs"]],
    "panel": [["retention_rl.data.panel", "build"], ["retention_rl.data.discount_check"]],
    "fit": [["retention_rl.models.cancellation"], ["retention_rl.models.engagement"],
            ["retention_rl.models.logging_policy"]],
    "validate": [["retention_rl.experiments.validate"]],
    "q1": [["retention_rl.experiments.q1_sweeps"]],
    "q2": [["retention_rl.experiments.q2_compare"]],
    "q3": [["retention_rl.experiments.q3_sensitivity"]],
    "q4": [["retention_rl.models.continuous"], ["retention_rl.experiments.q4_dqn"]],
    "tables": [["retention_rl.tables"]],
    "test": [["pytest", "-q"]],
}
GROUPS = {
    "figures": ["validate", "q1", "q2", "q3", "q4"],      # each experiment writes its own figures
    "report": ["tables", "pdf"],
    "all": ["data", "panel", "fit", "validate", "q1", "q2", "q3", "q4", "tables", "test", "pdf"],
}


def tex_engine() -> list[str] | None:
    """latexmk if installed, else Tectonic (on PATH, in $TECTONIC, or in ~/.tools/tectonic)."""
    if shutil.which("latexmk"):
        return ["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"]
    for cand in (os.environ.get("TECTONIC"), shutil.which("tectonic"),
                 str(Path.home() / ".tools" / "tectonic" / "tectonic.exe"), str(Path.home() / ".tools" / "tectonic" / "tectonic")):
        if cand and Path(cand).exists():
            return [cand, "main.tex"]
    return None


def run_step(step: list[str]) -> None:
    print(f"\n>>> python -m {' '.join(step)}", flush=True)
    subprocess.run([sys.executable, "-m", *step], cwd=ROOT, check=True)


def pdf() -> None:
    cmd = tex_engine()
    if cmd is None:
        sys.exit("No LaTeX engine found (latexmk or tectonic). Compile report/main.tex in Overleaf instead.")
    print(f"\n>>> {' '.join(cmd)}  (in report/)", flush=True)
    subprocess.run(cmd, cwd=ROOT / "report", check=True)


def run(target: str) -> None:
    if target in GROUPS:
        for t in GROUPS[target]:
            run(t)
    elif target == "pdf":
        pdf()
    elif target in TARGETS:
        for step in TARGETS[target]:
            run_step(step)
    else:
        sys.exit(f"unknown target {target!r}; use --list")


if __name__ == "__main__":
    args = sys.argv[1:] or ["--list"]
    if args == ["--list"]:
        print("targets:", ", ".join([*TARGETS, "pdf", *GROUPS]))
    for a in args:
        if a != "--list":
            run(a)
