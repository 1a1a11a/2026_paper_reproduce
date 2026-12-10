# Paper Reproducibility Agent

An autonomous agent that takes **just a paper PDF** (local path or URL) and produces a
detailed **reproducibility report** — it finds the paper's open-source repository, clones it,
installs and runs it, and (optionally) verifies the paper's claims **claim by claim** against
the evidence it gathers.

No conference metadata, submission system, or reviewer credentials required — point it at a
paper and go.

## Quick Start

```bash
pip install -r requirements.txt
```

Set an LLM backend API key (auto-detected — see [Configuration](#configuration)):

```bash
export ANTHROPIC_API_KEY=sk-ant-...     # or GEMINI_API_KEY / OPENAI_API_KEY
export GITHUB_TOKEN=ghp_...             # optional; raises the GitHub rate limit
```

```bash
# reproduce — find the repo, clone it, follow its own instructions, run it
python repro_cli.py run --pdf paper.pdf --mode reproduce

# reproduce-deep — also plan an evaluation of the paper's claims and verify each one
python repro_cli.py run --pdf paper.pdf --mode reproduce-deep

# A paper URL works too (it is downloaded first; arXiv /abs/ pages are mapped to the PDF)
python repro_cli.py run --pdf https://arxiv.org/pdf/2401.01234.pdf --mode reproduce-deep

# Give a repo hint if the paper doesn't print one (both modes still verify it)
python repro_cli.py run --pdf paper.pdf --mode reproduce --repo https://github.com/owner/repo

# Execute on a remote GPU box over SSH instead of the local machine
python repro_cli.py run --pdf paper.pdf --mode reproduce-deep \
    --vm-host gpu.example.edu --vm-user researcher --vm-key ~/.ssh/id_rsa --step-budget 120
```

By default the agent executes on the **local machine** (in `--workdir`, `repro_workspace/`
by default) via subprocess, guarded by a dangerous-command safety filter and a
secret-stripping environment. Point `--vm-host` at an SSH host to isolate execution on a
dedicated (e.g. GPU) machine — the SSH target can come from the `--vm-*` flags or from `VM_*`
in `.env` / `ae_config.toml` (flags win). On an SSH host, clones and commands run in
`--remote-workdir` (`~/repro_workspace` by default), while a paper URL is still downloaded
into the local `--workdir`.

The step budget is a cap on shell commands for the **whole run**: reconnecting to the VM does
not reset it, and the sub-agents' commands (environment check, claim adjudicators, integrity
auditor) count against it too. The integrity auditor always gets at least 8 commands, even
when the main loop has used the rest.

## Two modes

**Both modes first find the paper's open-source repository** (URL printed in the paper,
else web/GitHub search) and clone it — they differ in how far they go:

| Mode | What it does |
|------|--------------|
| **`reproduce`** | Finds & clones the repo, then follows the repo's **own** instructions (README/Dockerfile/scripts) to install and run it. Reports whether the artifact builds and runs and how well it matches the paper. |
| **`reproduce-deep`** | Everything `reproduce` does, **plus** it derives an **evaluation plan** from the paper's specific claims and **executes every step** to determine, **claim by claim**, whether those claims actually hold. |

Both modes end with the same structured report — an overall verdict
(`reproducible` / `partially_reproducible` / `not_reproducible` / `inconclusive`), the
repository it evaluated, a paper summary, the paper's claims, the evaluation plan and its
outcomes, a per-claim verdict table, the exact reproduction steps followed, the environment,
blockers, recommendations, and a full command execution log.

## Web dashboard

Prefer a UI? `dashboard.py` is a dependency-free local control panel that **launches
and monitors** runs — pick a PDF, mode, model, and execution target, click **Run**,
and watch the pipeline live (stage tracker, metrics, log tail, a Stop button, and
links to the finished report).

```bash
python dashboard.py                          # serves http://127.0.0.1:8765
python dashboard.py --port 9000 --pdf-dir ~/papers
```

It reads the same `.env` / `ae_config.toml` configuration as the CLI (backend, model,
VM host), populates the model dropdown from the provider's `/models`, spawns each run
with the current Python (outputs isolated under `repro_workspace/`), and stops a run by
killing its whole process group. Like the CLI, a **local** run executes the cloned
repository's own commands on this machine; choose the VM target to run them remotely.

## Options

| Option | Description |
|--------|-------------|
| `--pdf PATH_OR_URL` | The paper PDF (required). A URL is downloaded into `--workdir`; a download that is not a PDF (a landing or login page) is rejected. |
| `--mode reproduce\|reproduce-deep` | Which mode to run (default `reproduce`). |
| `--repo URL` | Optional repository hint when the paper doesn't print one. |
| `-o, --output FILE` | Report path (default `repro_report_<mode>.md`). A `.json` sidecar is written alongside Markdown. |
| `--pdf-report/--no-pdf-report` | Also render a PDF report next to the Markdown (default on; needs `reportlab`). |
| `--workdir DIR` | Local directory for the downloaded PDF, and for clones and commands in a local run (default `repro_workspace`). |
| `--remote-workdir DIR` | Where clones and commands go on an SSH host (default `~/repro_workspace`). |
| `--step-budget N` | Max shell commands for the whole run, sub-agents included (default `VM_STEP_BUDGET` from `.env` / `ae_config.toml`, else 60). |
| `--max-iterations N` | Max agent loop iterations (default 200). |
| `--vm-host/--vm-user/--vm-key/--vm-password/--vm-port` | Run on a remote SSH host instead of locally. |
| `--resume/--no-resume` | Resume from a checkpoint if one exists (checkpoints are written next to the report; default off). |

## Output files

For `--output report.md` the CLI writes:

- `report.md` — the human-readable report,
- `report.pdf` — the same report as a formatted PDF (unless `--no-pdf-report`),
- `report.json` — the same report as structured JSON (machine-readable),
- `report.actions.log` — a timestamped live log of every model/tool step,
- `report.checkpoint.json` — resume state during the run (deleted on success).

If the model never writes a parseable final report (it ran out of iterations, or kept
replying without one), the CLI still writes an `inconclusive` report assembled from the
evidence gathered so far, keeps the checkpoint, and tells you to re-run with `--resume`.

## Configuration

Configuration comes from environment variables — a local `.env` is auto-loaded — and,
optionally, an `ae_config.toml` file (searched in the current directory, then your home
directory); **environment variables always win**. Copy `.env.example` to `.env` and fill in
your values.

### LLM Backend

Auto-detected in this priority order (config-file keys count as well):

| Priority | Backend | Trigger | Default model |
|----------|---------|---------|---------------|
| 1 | Gemini | `GEMINI_API_KEY` set (or `[gemini]` in config) | `gemini-2.5-flash` |
| 2 | OpenAI-compatible | `OPENAI_API_KEY` set (or `[openai]` in config) | `gpt-4o` |
| 3 | Anthropic | otherwise (`ANTHROPIC_API_KEY` / `[anthropic]`) | `claude-sonnet-4-6` |

The Gemini backend uses the native `google-genai` SDK and works well with Google AI Studio API
keys. The OpenAI backend works with OpenAI, Azure OpenAI, vLLM, Ollama, LM Studio, and any
other OpenAI-compatible endpoint — set `OPENAI_BASE_URL` and `OPENAI_MODEL` for a non-OpenAI
endpoint (otherwise it defaults to `api.openai.com` + `gpt-4o`).

Each reply, from the main agent and from its sub-agents, may run to 8192 output tokens on
Gemini and OpenAI-compatible backends (`GEMINI_MAX_OUTPUT_TOKENS`,
`OPENAI_MAX_COMPLETION_TOKENS`) and 8096 on Anthropic (`ANTHROPIC_MAX_TOKENS`), so a long
final report is not cut short. If an OpenAI-compatible model rejects that cap, as an older
model with a 4096-token output limit or a small-context local model does, the request is
sent again with the largest cap the server's error allows.

If Gemini starts slowing down on a long paper, set `request_interval_seconds` to `2.0`–`5.0`
and lower `rate_limit_retries` if you prefer to fail fast instead of waiting through repeated
429s. If your OpenAI-compatible proxy returns HTTP 429 or quota errors, lower
`max_completion_tokens` and set `request_interval_seconds` to `1.0`–`3.0`.

Transient failures (HTTP 5xx, "overloaded", dropped connections) are retried on their own
budget, separate from 429s: `ANTHROPIC_TRANSIENT_RETRIES`, `OPENAI_TRANSIENT_RETRIES` or
`GEMINI_TRANSIENT_RETRIES` (default 4).

Set `GITHUB_TOKEN` to raise the GitHub API rate limit used by repo inspection and search.
Set `GITLAB_TOKEN` for private or self-hosted GitLab repo inspection.

### Web search (optional)

To find a repository the paper doesn't print, the agent searches the web. By default this
is a keyless **DuckDuckGo** scrape (thin and flaky). For Google-quality results, set one of
these (auto-detected; `WEB_SEARCH_ENGINE=serper|google|duckduckgo` forces one):

- **Serper** (easiest — one key, Google results, ~2,500 free queries): sign up at
  [serper.dev](https://serper.dev) and copy the key from the Dashboard into `SERPER_API_KEY`.
- **Google Programmable Search** (Custom Search JSON API, 100 free queries/day) — two values:
  1. **`GOOGLE_API_KEY`**: in the [Google Cloud Console](https://console.cloud.google.com/),
     create/select a project, enable the
     [Custom Search API](https://console.cloud.google.com/apis/library/customsearch.googleapis.com),
     then **APIs & Services ▸ Credentials ▸ Create credentials ▸ API key**.
  2. **`GOOGLE_CSE_ID`**: create an engine at
     [programmablesearchengine.google.com](https://programmablesearchengine.google.com/controlpanel/create).
     The creation form now requires at least one site, so add any placeholder (e.g.
     `example.com`); then open the engine and, under **Setup ▸ Basics**, turn on the
     **"Search the entire web"** toggle (you can then remove the placeholder site).
     Copy the **Search engine ID** (`cx`) shown there.

Long or VM-heavy runs are checkpointed to `<report>.checkpoint.json` after each iteration;
re-run the same command with `--resume` to continue from it. A checkpoint is only resumed for
the same paper and mode, and the file is deleted once the run completes.

## Architecture

The `repro_cli.py` entry point and the `paper_agent/` package sit on top of a reusable
`agent_core/` library — the provider-agnostic agent primitives (LLM backends, a normalized
transcript, history eviction, checkpoint/resume) and the VM / GitHub / PDF / web execution
tools.

```
repro_cli.py               CLI entry point (run); resolves the PDF, owns report I/O
dashboard.py               Web control panel to launch & monitor runs (stdlib only)
paper_agent/
  agent.py                 ReproAgent — the reproduction loop
  subagents.py             Focused sub-agents: summarize / find-repo / extract-claims / inspect-env
                           (prep) and verify-claim / critique-report (post-loop review)
  prompts.py               Mode-specific system prompts + initial-message builder
  parsing.py               Parse/normalize/validate the <repro_report> JSON
  report.py                Markdown and JSON report formatters
  pdf_report.py            PDF report renderer (reportlab, from the structured report)
  schema.py                Pydantic models (ReproReport, PaperSummary, ClaimVerdict, ...)
  tools/
    __init__.py            REPRO_TOOL_DEFINITIONS (the model-facing tool set)
    session.py             ReproToolSession — per-run tool state + dispatch
    local_pdf.py           Read the input PDF from disk; scan it for repo/archive links
    search.py              web_search (DuckDuckGo) + search_github_repositories
agent_core/                (shared, provider-agnostic primitives + execution tools)
  client.py                Provider client factories + backend auto-detection
  config.py                Config loader (ae_config.toml + env vars)
  checkpoint.py            Save/resume progress so a long run survives a crash
  history.py               Bound the transcript by evicting old tool results
  review_parsing.py        Shared JSON coercion/normalization helpers
  schema.py                Shared Pydantic models (VMContext, CommandLogEntry, ...)
  llm/
    transcript.py          Normalized Turn / ToolCall / ToolResult / LLMResponse
    backends.py            Anthropic · OpenAI · Gemini adapters (render + parse)
    retry.py               Shared rate-limit detection, backoff, request pacing
  tools/
    vm.py                  VMExecutor: SSH and local subprocess execution
    github.py              Repo metadata, license, DOI checks
    pdf.py                 PDF text extraction
    web.py                 Generic HTTP fetch (plain-text page contents)
```

Internally, the work is split across focused **sub-agents** that each do one thing well. Three
run concurrently in the **prep** phase and seed the main loop — one summarizes the paper, one
finds the repository (reading the paper first, then searching), and (in `reproduce-deep`) one
extracts the list of claims; a fourth then **inspects the repo** and produces a suggested
install/run plan. After the main loop, two **review** sub-agents refine the report: in
`reproduce-deep` a per-claim **adjudicator** independently judges each claim against the
gathered execution evidence (fanned out one per claim), and a **report critic** checks the
finished report for over-confidence and gaps, folding in a self-critique and conservatively
downgrading an overstated verdict. Prep and review sub-agents run in parallel threads unless a
request interval is configured (then they serialize to respect the pacing).

**Adding an LLM provider** means writing one small adapter in `agent_core/llm/backends.py`
(render a transcript to the native request, parse the response back) — not another copy of the
loop.

## Development

```bash
pip install -r requirements.txt pytest
python -m pytest -q
```

> `agent_core/` is extracted from the MLSys'26 Artifact Evaluation reviewer, which shares the
> same core; this repository is the standalone paper-reproducibility tool built on top of it.
