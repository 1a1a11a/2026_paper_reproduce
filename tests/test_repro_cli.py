"""CLI-level tests for repro_cli — the remote-VM pre-flight check."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from repro_cli import cli
from tests.pdf_fixture import write_sample_paper


def test_run_preflight_fails_fast_when_configured_vm_unreachable(tmp_path):
    # A configured remote VM that can't be reached must fail the run with a clear
    # message, not silently execute the artifact on the local machine.
    pdf = write_sample_paper(str(tmp_path / "paper.pdf"))
    probe = MagicMock()
    probe.connect.return_value = json.dumps({"error": "SSH connection failed: timed out"})
    with patch("agent_core.tools.vm.VMExecutor", return_value=probe):
        result = CliRunner().invoke(cli, [
            "run", "--pdf", pdf, "--vm-host", "gpu.example.edu", "--vm-user", "x",
            "--no-pdf-report", "-o", str(tmp_path / "r.md"),
        ])
    assert result.exit_code != 0
    assert "not reachable" in result.output
    probe.close.assert_called_once()  # probe connection is torn down


def test_run_preflight_passes_when_vm_reachable(tmp_path):
    # A reachable VM (mode=ssh) passes the probe; we stop right after by making
    # agent construction raise a sentinel, proving the pre-flight let it through.
    pdf = write_sample_paper(str(tmp_path / "paper.pdf"))
    probe = MagicMock()
    probe.connect.return_value = json.dumps({"status": "connected", "mode": "ssh"})
    with patch("agent_core.tools.vm.VMExecutor", return_value=probe), \
         patch("repro_cli._build_agent", side_effect=RuntimeError("REACHED_BUILD")):
        result = CliRunner().invoke(cli, [
            "run", "--pdf", pdf, "--vm-host", "gpu.example.edu", "--vm-user", "x",
            "--no-pdf-report", "-o", str(tmp_path / "r.md"),
        ])
    assert "not reachable" not in result.output
    assert isinstance(result.exception, RuntimeError)
    assert "REACHED_BUILD" in str(result.exception)
