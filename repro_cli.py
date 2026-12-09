#!/usr/bin/env python3
"""Paper-reproducibility CLI.

Give it a paper PDF and a mode; it reads the paper, finds the paper's open-source
repository, and writes a detailed reproducibility report. Both modes search for
the repo; they differ in how far they go.

    # reproduce: find the repo, clone it, follow its own instructions, run it
    python repro_cli.py run --pdf paper.pdf --mode reproduce

    # reproduce-deep: also plan and execute an evaluation of the paper's claims
    python repro_cli.py run --pdf paper.pdf --mode reproduce-deep

    # A paper URL works too; execute on a remote VM instead of locally
    python repro_cli.py run --pdf https://arxiv.org/pdf/2401.00001.pdf --mode reproduce-deep \\
        --vm-host gpu.example.edu --vm-user researcher --vm-key ~/.ssh/id_rsa
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import click
import httpx
from rich.console import Console

from agent_core.client import (
    detect_backend,
    make_client,
    make_gemini_client,
    make_openai_client,
)
from agent_core.config import Config, apply_config_env
from agent_core.llm import make_backend
from agent_core.schema import VMContext
from paper_agent.agent import ReproAgent
from paper_agent.report import format_json, format_markdown
from paper_agent.schema import ReproReport
from paper_agent.tools.local_pdf import (
    guess_title,
    read_local_pdf_text,
    scan_paper_for_links,
)

console = Console()

# CLI mode label -> internal mode used by the agent/prompts/report.
_MODE_MAP = {"reproduce": "reproduce", "reproduce-deep": "reproduce_deep"}

_DEFAULT_STEP_BUDGET = 60
_DEFAULT_REMOTE_WORKDIR = "~/repro_workspace"
_LOCAL_HOSTS = ("local", "localhost", "127.0.0.1")


# ---------------------------------------------------------------------------
# Backend construction (mirrors the AE reviewer's detection)
# ---------------------------------------------------------------------------

def _build_agent(max_iterations: int) -> ReproAgent:
    backend_name = detect_backend()
    if backend_name == "gemini":
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        client = make_gemini_client()
        max_tokens = int(os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", "2048") or 2048)
    elif backend_name == "openai":
        model = os.environ.get("OPENAI_MODEL", "gpt-4o")
        client = make_openai_client()
        max_tokens = int(os.environ.get("OPENAI_MAX_COMPLETION_TOKENS", "2048") or 2048)
    else:
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        client = make_client()
        max_tokens = int(os.environ.get("ANTHROPIC_MAX_TOKENS", "8096") or 8096)
    console.print(f"[dim]Backend: {backend_name} ({model})[/dim]")
    backend = make_backend(backend_name, client, model)
    return ReproAgent(
        backend, model=model, max_tokens=max_tokens, max_iterations=max_iterations
    )


# ---------------------------------------------------------------------------
# PDF input resolution
# ---------------------------------------------------------------------------

# arXiv abstract pages (/abs/<id>) are HTML; the PDF lives at /pdf/<id>.
_ARXIV_ABS_RE = re.compile(r"^(https?://(?:www\.|export\.)?arxiv\.org)/abs/(.+)$", re.IGNORECASE)
# A PDF starts with "%PDF-", possibly after a little leading junk.
_PDF_MAGIC_WINDOW = 1024


def _normalize_pdf_url(url: str) -> str:
    """Rewrite paper-page URLs that serve HTML to the URL of their PDF."""
    match = _ARXIV_ABS_RE.match(url.strip())
    if match:
        return f"{match.group(1)}/pdf/{match.group(2)}"
    return url


def _resolve_pdf(pdf: str, workdir: Path) -> tuple[str, str]:
    """Return (local_path, source_label). Downloads URLs into ``workdir``."""
    if pdf.startswith(("http://", "https://")):
        workdir.mkdir(parents=True, exist_ok=True)
        dest = workdir / "input_paper.pdf"
        url = _normalize_pdf_url(pdf)
        console.print(f"[dim]Downloading PDF from {url}[/dim]")
        head = b""
        try:
            with httpx.stream(
                "GET", url, follow_redirects=True, timeout=60,
                headers={"User-Agent": "repro-agent/1.0"},
            ) as response:
                response.raise_for_status()
                with open(dest, "wb") as handle:
                    for chunk in response.iter_bytes():
                        if len(head) < _PDF_MAGIC_WINDOW:
                            head += chunk[: _PDF_MAGIC_WINDOW - len(head)]
                        handle.write(chunk)
        except httpx.HTTPError as exc:
            raise click.ClickException(f"Failed to download PDF: {exc}") from exc
        if b"%PDF" not in head:
            # Usually a landing page, a login wall or a captcha. Reading it as a
            # paper would produce a confident report about the wrong text.
            dest.unlink(missing_ok=True)
            preview = head[:60].decode("utf-8", errors="replace").strip()
            raise click.ClickException(
                f"The download from {url} is not a PDF (it starts with {preview!r}). "
                "Pass the paper's direct PDF link, or download it and pass the local file."
            )
        return str(dest), pdf

    path = Path(pdf).expanduser()
    if not path.exists():
        raise click.ClickException(f"PDF not found: {pdf}")
    return str(path.resolve()), str(path)


# ---------------------------------------------------------------------------
# Action logging (console + sidecar file)
# ---------------------------------------------------------------------------

def _make_action_logger(log_path: Path) -> tuple[Callable[[str], None], Callable[[], None]]:
    """Return (logger, closer). Thread-safe append to file + live console echo."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "a", encoding="utf-8")
    lock = threading.Lock()

    def logger(message: str) -> None:
        stamp = datetime.now(tz=timezone.utc).strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        with lock:
            handle.write(line + "\n")
            handle.flush()
        console.print(f"[dim]{line}[/dim]")

    def closer() -> None:
        with lock:
            handle.close()

    return logger, closer


# ---------------------------------------------------------------------------
# VM context
# ---------------------------------------------------------------------------

def _build_vm_context(
    *,
    vm_host: str,
    vm_user: str,
    vm_key: str,
    vm_password: str,
    vm_port: int,
    step_budget: int,
) -> VMContext:
    """Local subprocess execution by default; SSH when --vm-host is given."""
    if vm_host and vm_host.lower() not in _LOCAL_HOSTS:
        return VMContext(
            host=vm_host,
            user=vm_user or os.environ.get("USER", "user"),
            key_path=vm_key,
            password=vm_password,
            port=vm_port,
            step_budget=step_budget,
        )
    return VMContext(host="local", user="local", step_budget=step_budget)


def _resolve_step_budget(flag: Optional[int], cfg: Config) -> int:
    """--step-budget wins; otherwise VM_STEP_BUDGET (.env / ae_config.toml); else 60."""
    if flag is not None:
        return flag
    configured = cfg.configured_vm_step_budget()
    if configured is None:
        return _DEFAULT_STEP_BUDGET
    if configured < 1:
        console.print(
            f"[yellow]Ignoring VM_STEP_BUDGET={configured} (must be at least 1); "
            f"using {_DEFAULT_STEP_BUDGET}.[/yellow]"
        )
        return _DEFAULT_STEP_BUDGET
    return configured


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

_VERDICT_STYLE = {
    "reproducible": "bold green",
    "partially_reproducible": "bold yellow",
    "not_reproducible": "bold red",
    "inconclusive": "bold white",
}


def _print_summary(report: ReproReport) -> None:
    style = _VERDICT_STYLE.get(report.overall_verdict, "bold white")
    console.print()
    console.print(f"[bold]Paper:[/bold] {report.paper.title}")
    if report.repository.url:
        console.print(f"[bold]Repository:[/bold] {report.repository.url} ({report.repository.found_via})")
    console.print(
        f"[bold]Verdict:[/bold] [{style}]{report.overall_verdict.replace('_', ' ')}[/{style}] "
        f"({report.confidence} confidence)"
    )
    reproduced = sum(1 for v in report.claim_verdicts if v.status == "reproduced")
    if report.claim_verdicts:
        console.print(
            f"[bold]Claims:[/bold] {reproduced}/{len(report.claim_verdicts)} reproduced"
        )
    if report.execution_log:
        passed = sum(1 for entry in report.execution_log if entry.success)
        console.print(f"[bold]Commands:[/bold] {passed}/{len(report.execution_log)} succeeded")
    if report.blockers:
        console.print(f"[bold]Blockers:[/bold] {len(report.blockers)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.group()
def cli() -> None:
    """Paper-reproducibility agent."""
    # Same config handling as the AE reviewer: ae_config.toml keys are
    # exported to env (env vars win) so backend detection sees them.
    apply_config_env(Config())


@cli.command()
@click.option("--pdf", required=True, help="Path or URL to the paper PDF.")
@click.option(
    "--mode",
    type=click.Choice(["reproduce", "reproduce-deep"]),
    default="reproduce",
    show_default=True,
    help="reproduce: find & clone the repo and follow its own instructions to run it. "
    "reproduce-deep: also plan an evaluation of the paper's claims and verify each one.",
)
@click.option("--repo", "repo_hint", default="", help="Optional repository URL hint.")
@click.option("-o", "--output", default="", help="Report output path (default: repro_report_<mode>.md).")
@click.option(
    "--pdf-report/--no-pdf-report", "make_pdf", default=True, show_default=True,
    help="Also render a PDF report next to the Markdown (requires reportlab).",
)
@click.option(
    "--workdir", default="repro_workspace", show_default=True,
    help="Local directory for downloads, clones and outputs (also where commands run "
    "in a local run).",
)
@click.option(
    "--remote-workdir", default=_DEFAULT_REMOTE_WORKDIR, show_default=True,
    help="Directory on the remote VM where clones and commands run (SSH runs only).",
)
@click.option(
    "--step-budget", type=click.IntRange(min=1), default=None,
    help="Max shell commands for the whole run, sub-agents included "
    "[default: VM_STEP_BUDGET from .env / ae_config.toml, else 60].",
)
@click.option(
    "--max-iterations", type=click.IntRange(min=1), default=200, show_default=True,
    help="Max agent loop iterations.",
)
@click.option("--vm-host", default="", help="Remote SSH host (omit to run locally).")
@click.option("--vm-user", default="", help="Remote SSH user.")
@click.option("--vm-key", default="", help="Path to SSH private key.")
@click.option("--vm-password", default="", help="SSH password (use this OR --vm-key).")
@click.option("--vm-port", default=22, show_default=True, help="SSH port.")
@click.option("--resume/--no-resume", default=False, help="Resume from a checkpoint if one exists.")
def run(
    pdf: str,
    mode: str,
    repo_hint: str,
    output: str,
    make_pdf: bool,
    workdir: str,
    remote_workdir: str,
    step_budget: Optional[int],
    max_iterations: int,
    vm_host: str,
    vm_user: str,
    vm_key: str,
    vm_password: str,
    vm_port: int,
    resume: bool,
) -> None:
    """Read a PDF and produce a reproducibility report."""
    internal_mode = _MODE_MAP[mode]
    workdir_path = Path(workdir).expanduser().resolve()
    workdir_path.mkdir(parents=True, exist_ok=True)

    pdf_path, pdf_source = _resolve_pdf(pdf, workdir_path)

    # Cheap pre-scan: title, abstract, and any repo/archive links in the PDF text.
    console.print("[dim]Reading PDF...[/dim]")
    full_text = read_local_pdf_text(pdf_path)
    if full_text.startswith("[") and full_text.endswith("]"):
        raise click.ClickException(full_text.strip("[]"))
    title = guess_title(full_text)
    link_hints = scan_paper_for_links(full_text)
    abstract = full_text[:1500].strip()

    out_path = Path(output) if output else Path(f"repro_report_{internal_mode}.md")
    if not out_path.suffix:
        out_path = out_path.with_suffix(".md")
    elif out_path.suffix.lower() in (".json", ".pdf"):
        # The JSON/PDF sidecars are derived via with_suffix — a .json/.pdf
        # output path would be silently overwritten by its own sidecar.
        out_path = out_path.with_suffix(".md")
        console.print(
            f"[yellow]--output names the Markdown report; writing {out_path} "
            "(the .json/.pdf variants are generated alongside it).[/yellow]"
        )

    action_log_path = out_path.with_suffix(".actions.log")
    logger, close_logger = _make_action_logger(action_log_path)

    # CLI flags win; otherwise fall back to VM_* from .env / ae_config.toml so a
    # configured remote host is honored without repeating it on every invocation.
    cfg = Config()
    step_budget = _resolve_step_budget(step_budget, cfg)
    vm_host = vm_host or cfg.vm_host
    vm_user = vm_user or cfg.vm_user
    vm_key = vm_key or cfg.vm_key_path
    vm_password = vm_password or cfg.vm_password
    if vm_port == 22 and cfg.vm_port != 22:
        vm_port = cfg.vm_port

    vm_context = _build_vm_context(
        vm_host=vm_host, vm_user=vm_user, vm_key=vm_key,
        vm_password=vm_password, vm_port=vm_port, step_budget=step_budget,
    )
    # Pre-flight a configured remote VM so the run fails fast instead of silently
    # falling back to local execution, and so the banner reflects the *actual*
    # connection, not the intended target. (host="local" — via --vm-host local or
    # no VM configured — is an intentional local run, so skip the probe.)
    is_remote = vm_context.host.lower() not in _LOCAL_HOSTS
    if is_remote:
        from agent_core.tools.vm import VMExecutor

        probe = VMExecutor(vm_context)
        try:
            probe_result = json.loads(probe.connect())
        finally:
            probe.close()
        if probe_result.get("mode") != "ssh":
            raise click.ClickException(
                f"Configured VM {vm_context.user}@{vm_context.host}:{vm_context.port} is not "
                f"reachable ({probe_result.get('error', 'unknown error')}). Fix the SSH connection "
                "(check VM_HOST/VM_USER/VM_KEY_PATH in .env), or pass --vm-host local to run on "
                "this machine on purpose."
            )
        where = f"{vm_context.user}@{vm_context.host} [ssh verified]"
        # The local workspace path means nothing on the remote machine: commands
        # and clones there go to --remote-workdir instead.
        run_workdir = (remote_workdir or "").strip() or _DEFAULT_REMOTE_WORKDIR
    else:
        where = "local machine"
        run_workdir = str(workdir_path)
    console.print(f"[bold]Mode:[/bold] {mode}  [bold]Executing on:[/bold] {where}")
    console.print(f"[bold]Workdir:[/bold] {run_workdir}  [bold]Step budget:[/bold] {step_budget}")
    console.print(f"[bold]Paper:[/bold] {title}")

    agent = _build_agent(max_iterations)
    agent.action_logger = logger
    checkpoint_path = str(out_path.with_suffix(".checkpoint.json"))

    try:
        report = agent.run(
            mode=internal_mode,
            pdf_path=pdf_path,
            pdf_source=pdf_source,
            paper_title=title,
            workdir=run_workdir,
            vm_context=vm_context,
            step_budget=step_budget,
            repo_hint=repo_hint or None,
            link_hints=link_hints,
            abstract=abstract,
            checkpoint_path=checkpoint_path,
            resume=resume,
        )
    except Exception as exc:  # noqa: BLE001 - present a clean CLI error
        raise click.ClickException(f"Run failed: {exc}") from exc
    finally:
        close_logger()

    # Write the report(s): Markdown + JSON always, PDF unless disabled.
    out_path.write_text(format_markdown(report), encoding="utf-8")
    json_path = out_path.with_suffix(".json")
    json_path.write_text(format_json(report), encoding="utf-8")
    written = [str(out_path), str(json_path)]

    if make_pdf:
        pdf_path = out_path.with_suffix(".pdf")
        try:
            from paper_agent.pdf_report import render_pdf

            render_pdf(report, str(pdf_path))
            written.append(str(pdf_path))
        except ImportError:
            console.print(
                "[yellow]PDF skipped: reportlab is not installed "
                "(pip install reportlab, or pass --no-pdf-report).[/yellow]"
            )
        except Exception as exc:  # noqa: BLE001 - a PDF failure must not lose the run
            console.print(f"[yellow]PDF generation failed ({exc}); Markdown/JSON still written.[/yellow]")

    console.print(f"\n[green]Reports written:[/green] {', '.join(written)}")
    _print_summary(report)
    if Path(checkpoint_path).exists():
        # The agent keeps its checkpoint only when the run ended without a
        # usable final report; the report above is a fallback assembled from
        # the evidence gathered so far.
        console.print(
            "[yellow]The agent did not produce a final report, so this report was assembled "
            "from the evidence gathered so far. Re-run the same command with --resume to "
            f"continue from the checkpoint ({checkpoint_path}).[/yellow]"
        )


if __name__ == "__main__":
    cli()
