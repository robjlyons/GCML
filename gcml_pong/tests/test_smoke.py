"""Smoke test: verify the CLI entrypoint runs end-to-end without error."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.slow
def test_cli_smoke_runs() -> None:
    """Run `python -m gcml_pong.run --steps 1000` and assert it exits 0."""
    import os
    # The package root is the directory that CONTAINS the `gcml_pong` package
    # (i.e. the parent of the package dir, not the package dir itself). Putting
    # the package dir itself on PYTHONPATH would shadow the stdlib `types`
    # module with gcml_pong/types.py.
    package_dir = os.path.dirname(os.path.dirname(__file__))  # .../gcml_pong
    root_dir = os.path.dirname(package_dir)  # .../Cline
    env = os.environ.copy()
    env["PYTHONPATH"] = root_dir + ":" + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "gcml_pong.run", "--steps", "1000"],
        capture_output=True,
        text=True,
        cwd=root_dir,
        env=env,
        timeout=600,
    )
    assert result.returncode == 0, f"Smoke test failed:\n{result.stdout}\n{result.stderr}"
    # The run should have produced some output.
    assert "Training complete" in result.stdout or "eval" in result.stdout