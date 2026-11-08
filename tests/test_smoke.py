"""Step 0 smoke tests: environment and repository hygiene only."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PINNED_FLWR = "1.35.0"  # keep in sync with pyproject.toml


def test_python_version_supported():
    assert (3, 11) <= sys.version_info[:2] < (3, 14)


def test_flower_version_is_pinned():
    import flwr

    assert flwr.__version__ == PINNED_FLWR


def test_numpy_imports():
    import numpy as np

    assert np.__version__.split(".")[0] == "2"


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_no_data_tracked_in_git():
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if inside.returncode != 0:
        pytest.skip("not a git repository yet (run `git init`)")
    out = subprocess.run(
        ["git", "ls-files", "data"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    tracked = [p for p in out if p != "data/README.md"]
    assert tracked == [], f"data files are tracked in git:\n{tracked}"
