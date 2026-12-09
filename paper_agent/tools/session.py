"""Per-run tool session for the reproducibility agent.

Mirrors :class:`ae_agent.tools.session.ToolSession`: it owns the run-scoped state
(the VM/local execution environment and the bound input-PDF path) and routes each
tool call to its implementation. Lifetime is a single reproduction run — created
in :meth:`ReproAgent.run` and closed in ``finally`` — so nothing leaks between
runs. GitHub/web/search/PDF tools are stateless functions; the stateful piece is
the reused :class:`ae_agent.tools.vm.VMExecutor`.
"""

from __future__ import annotations

import json
from typing import Optional

from agent_core.schema import VMContext
from agent_core.tools.github import (
    check_doi_or_archive,
    check_license,
    fetch_file_content,
    fetch_github_repo,
)
from agent_core.tools.pdf import extract_pdf_text
from agent_core.tools.vm import VMExecutor
from agent_core.tools.web import fetch_web_url

from paper_agent.tools.local_pdf import read_local_pdf
from paper_agent.tools.search import search_github_repositories, web_search


class ReproToolSession:
    """Holds run-scoped tool state and dispatches tool calls."""

    def __init__(
        self,
        *,
        pdf_path: str,
        vm_context: Optional[VMContext] = None,
        workdir: Optional[str] = None,
    ) -> None:
        # Commands run in the run's workspace unless the model names a cwd: the
        # local workspace path in local mode, a remote path (~/repro_workspace) over SSH.
        self.vm = VMExecutor(vm_context, default_cwd=workdir)
        self._pdf_path = pdf_path
        self._registry = {
            "read_local_pdf": self._read_local_pdf,
            "web_search": web_search,
            "search_github_repositories": search_github_repositories,
            "fetch_github_repo": fetch_github_repo,
            "fetch_file_content": fetch_file_content,
            "check_license": check_license,
            "check_doi_or_archive": check_doi_or_archive,
            "fetch_web_url": fetch_web_url,
            "extract_pdf_text": extract_pdf_text,
            "vm_connect": self.vm.connect,
            "vm_run_command": self.vm.run_command,
            "vm_read_file": self.vm.read_file,
            "vm_upload_file": self.vm.upload_file,
            "vm_disconnect": self.vm.disconnect,
        }

    def _read_local_pdf(self, **kwargs) -> str:
        # The path is fixed for the run; the model only picks section/length.
        return read_local_pdf(self._pdf_path, **kwargs)

    def dispatch(self, tool_name: str, tool_input: dict) -> str:
        """Route one tool call and always return a string result.

        Unknown tools and tool exceptions become ``{"error": ...}`` strings so
        the loop always has a well-formed result to send back to the model.
        """
        fn = self._registry.get(tool_name)
        if fn is None:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})
        try:
            return fn(**tool_input)
        except Exception as exc:  # noqa: BLE001 - surface as a tool error, don't crash the loop
            return json.dumps({"error": str(exc)})

    def close(self) -> None:
        """Tear down run-scoped state (closes any VM connection)."""
        self.vm.close()
