#!/usr/bin/env python3
"""Web control panel for the Paper-Reproducibility Agent.

A dependency-free (Python stdlib only) local web app that LAUNCHES and MONITORS
runs: pick a paper PDF + mode + model + execution target, click Run, and watch
the pipeline live (summarize → find repo → inspect env → reproduce → report),
then open the generated report.

    python dashboard.py                 # serves http://127.0.0.1:8765
    python dashboard.py --port 9000 --pdf-dir ~/papers

Configuration (provider, model, VM host) is read from the repo's .env /
ae_config.toml, exactly like repro_cli.py. Each run is spawned as its own
process group with the current Python, so Stop cleanly kills the whole tree
(including any artifact subprocess the agent launched).

Note: a run executes the cloned repository's own install/run commands on this
machine (unless you select a remote VM) — the same trust model as repro_cli.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, parse_qs

REPO = Path(__file__).resolve().parent
PY = os.environ.get("REPRO_PYTHON", sys.executable)
RUNS_DIR = REPO / "repro_workspace" / "dashboard"

STAGES = ["Summarize", "Find repo", "Inspect env", "Reproduce loop", "Report"]
VERDICT_COLOR = {
    "reproducible": "#16a34a", "partially_reproducible": "#d97706",
    "not_reproducible": "#dc2626", "inconclusive": "#64748b",
}

_runs: dict[str, dict] = {}
_lock = threading.Lock()
PDF_DIR = str(Path.home() / "Downloads")


# --- config (read the repo's configured provider) ------------------------
def read_env_file() -> dict[str, str]:
    out: dict[str, str] = {}
    p = REPO / ".env"
    if not p.exists():
        return out
    for line in p.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


ENV = read_env_file()


def cfg(key: str, default: str = "") -> str:
    return os.environ.get(key) or ENV.get(key, default)


BASE_URL = cfg("OPENAI_BASE_URL", "https://api.openai.com/v1")
DEFAULT_MODEL = cfg("OPENAI_MODEL", "gpt-4o")
API_KEY = cfg("OPENAI_API_KEY", "")
VM_HOST = cfg("VM_HOST", "")


# --- discovery -----------------------------------------------------------
def list_pdfs() -> list[str]:
    return sorted(glob.glob(str(Path(PDF_DIR).expanduser() / "*.pdf")))


def list_models() -> list[str]:
    """Best-effort list of tool-capable models from an OpenAI-compatible /models."""
    if not API_KEY:
        return [DEFAULT_MODEL]
    try:
        req = urllib.request.Request(f"{BASE_URL}/models", headers={
            "Authorization": f"Bearer {API_KEY}",
            "User-Agent": "Mozilla/5.0 (repro-agent dashboard)",
        })
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.load(r).get("data", [])
        ids = [m["id"] for m in data
               if not m.get("supported_features") or "tools" in m["supported_features"]]
        ids = ([DEFAULT_MODEL] if DEFAULT_MODEL in ids else []) + [i for i in ids if i != DEFAULT_MODEL]
        return ids or [DEFAULT_MODEL]
    except Exception:
        return [DEFAULT_MODEL]


# --- log parsing (live metrics + stage) ----------------------------------
def _hms(line):
    m = re.match(r"\[(\d\d):(\d\d):(\d\d)\]", line)
    if not m:
        return None
    h, mi, s = map(int, m.groups())
    return h * 3600 + mi * 60 + s


# Friendly labels for the "current task" box (what the agent is doing right now).
_TOOL_LABELS = {
    "vm_run_command": ("Running command", "⚙️"),
    "vm_connect": ("Connecting to the machine", "🔌"),
    "vm_disconnect": ("Disconnecting", "🔌"),
    "vm_read_file": ("Reading a file", "📄"),
    "vm_upload_file": ("Uploading a file", "📤"),
    "web_search": ("Searching the web", "🔎"),
    "search_github_repositories": ("Searching GitHub", "🔎"),
    "fetch_github_repo": ("Inspecting a GitHub repo", "🐙"),
    "fetch_file_content": ("Reading a repo file", "📄"),
    "check_license": ("Checking the license", "⚖️"),
    "check_doi_or_archive": ("Checking DOI / archive", "🔗"),
    "fetch_web_url": ("Fetching a web page", "🌐"),
    "read_local_pdf": ("Reading the paper", "📖"),
    "extract_pdf_text": ("Reading a PDF", "📖"),
}
_SUBAGENT_LABELS = {
    "summarize_paper": "Summarizing the paper",
    "find_repository": "Finding the repository",
    "extract_claims": "Extracting the claims",
    "inspect_env": "Inspecting the environment",
    "audit_integrity": "Auditing evaluation integrity",
    "verify_claim": "Verifying a claim",
    "critique_report": "Critiquing the report",
}


def derive_task(lines: list[str]) -> dict:
    """Best-effort high-level 'what's happening now' from the action log.

    Scans from the end for the most recent concrete step — the claim being
    verified, the command being run, the tool/sub-agent active — skipping the
    generic 'requesting model response' waits so the box shows the real task.
    """
    def clip(s: str, n: int = 320) -> str:
        s = " ".join(s.split())
        return s if len(s) <= n else s[:n] + " …"

    thinking = False
    for raw in reversed(lines[-80:]):
        t = re.sub(r"^\[\d\d:\d\d:\d\d\]\s*", "", raw).strip()
        if t.startswith("Waiting"):
            continue
        m = re.search(r"verifying claim\s*[—:\-]\s*(.+)", t)
        if m:
            return {"label": "Verifying claim", "detail": clip(m.group(1)), "icon": "🔬", "mono": False}
        m = re.search(r"starting tool vm_run_command\s*\|\s*command=(.+)", t)
        if m:
            return {"label": "Running command", "detail": clip(m.group(1)), "icon": "⚙️", "mono": True}
        m = re.search(r"starting tool ([a-z_]+)", t)
        if m:
            lbl, ic = _TOOL_LABELS.get(m.group(1), ("Using " + m.group(1), "🛠️"))
            return {"label": lbl, "detail": "", "icon": ic, "mono": False}
        if re.match(r"Verifying \d+ claim", t):
            return {"label": "Verifying claims", "detail": clip(t), "icon": "🔬", "mono": False}
        if t.startswith("Per-claim verification"):
            return {"label": "Claim verification", "detail": clip(t), "icon": "✓", "mono": False}
        if "Run completed" in t or "Repair attempt" in t:
            return {"label": "Finalizing the report", "detail": "", "icon": "📝", "mono": False}
        m = re.search(r"^Sub-agent:\s*(.+)", t)
        if m:
            return {"label": clip(m.group(1))[:1].upper() + clip(m.group(1))[1:], "detail": "", "icon": "🧭", "mono": False}
        m = re.search(r"^Sub-agent ([a-z_]+): tool ([a-z_]+)", t)
        if m:
            sa = _SUBAGENT_LABELS.get(m.group(1), m.group(1))
            tl = _TOOL_LABELS.get(m.group(2), ("using " + m.group(2), ""))[0].lower()
            return {"label": sa, "detail": tl, "icon": "🧭", "mono": False}
        if "requesting model response" in t:
            thinking = True
            continue
    if thinking:
        return {"label": "Thinking", "detail": "planning the next step…", "icon": "💭", "mono": False}
    return {"label": "Starting…", "detail": "", "icon": "⏳", "mono": False}


def parse_progress(rec: dict) -> dict:
    log_p = Path(rec["log"])
    log = log_p.read_text(errors="replace") if log_p.exists() else ""
    lines = [l for l in log.splitlines() if l.strip()]
    ts = [t for t in (_hms(l) for l in lines) if t is not None]
    elapsed = "—"
    if len(ts) >= 2:
        d = ts[-1] - ts[0]
        d += 86400 if d < 0 else 0
        elapsed = f"{d//60}m {d%60}s"
    iters = [int(i) for i in re.findall(r"Iteration (\d+)", log)]
    json_p = Path(rec["out"]).with_suffix(".json")
    done = json_p.exists()

    proc = rec.get("proc")
    alive = proc is not None and proc.poll() is None
    if done:
        status = "DONE"
    elif alive:
        status = "RUNNING"
    elif rec.get("stopped"):
        status = "STOPPED"
    elif proc is not None:
        status = "EXITED"
    else:
        status = "PENDING"

    stage = 0
    if "paper summarized" in log:
        stage = 1
    if "finding the repository" in log or "repository found" in log or "repository not found" in log:
        stage = max(stage, 2)
    if "Iteration 1" in log:
        stage = max(stage, 3)
    if "Run completed with" in log or "Repair attempt" in log or "verification" in log.lower():
        stage = max(stage, 4)
    if done:
        stage = len(STAGES)

    act = "starting…"
    for l in reversed(lines):
        if "Waiting" in l and "request" in l:
            continue
        act = re.sub(r"^\[\d\d:\d\d:\d\d\]\s*", "", l)
        break

    out = {
        "id": rec["id"], "status": status, "stage": stage,
        "pdf": Path(rec["pdf"]).name, "mode": rec["mode"], "model": rec["model"],
        "where": rec["where"], "iterations": max(iters, default=0),
        "tool_calls": log.count(": tool ") + log.count(": starting tool "),
        "commands": log.count("starting tool vm_run_command"),
        "elapsed": elapsed, "activity": act[:160], "log_lines": len(lines),
        "tail": lines, "done": done,  # full log — the client scrolls to the tail
        "task": derive_task(lines),
    }
    if done:
        try:
            rep = json.loads(json_p.read_text())
            claims = rep.get("claim_verdicts") or []
            exec_log = rep.get("execution_log") or []
            out["report"] = {
                "verdict": rep.get("overall_verdict"),
                "confidence": rep.get("confidence"),
                "repo": (rep.get("repository") or {}).get("url"),
                "found_via": (rep.get("repository") or {}).get("found_via"),
                "claims_reproduced": sum(1 for c in claims if c.get("status") == "reproduced"),
                "claims_total": len(claims),
                "cmd_ok": sum(1 for e in exec_log if e.get("success")),
                "cmd_total": len(exec_log),
                "blockers": (rep.get("blockers") or [])[:6],
                "files": {ext: Path(rec["out"]).with_suffix("." + ext).exists()
                          for ext in ("md", "json", "pdf")},
            }
        except Exception as e:
            out["report"] = {"error": str(e)}
    return out


# --- run lifecycle -------------------------------------------------------
def start_run(params: dict) -> dict:
    pdf = str(params.get("pdf") or "").strip()
    if not pdf:
        return {"error": "no PDF provided"}
    mode = str(params.get("mode") or "reproduce")
    if mode not in ("reproduce", "reproduce-deep"):
        return {"error": f"unknown mode: {mode}"}
    model = str(params.get("model") or DEFAULT_MODEL).strip()
    execution = params.get("execution", "local")
    try:
        step_budget = int(params.get("step_budget", 25))
        max_iter = int(params.get("max_iterations", 40))
    except (TypeError, ValueError):
        return {"error": "budgets must be integers"}
    if step_budget < 1 or max_iter < 1:
        return {"error": "budgets must be at least 1"}

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=timezone.utc).strftime("%H%M%S")
    rid = re.sub(r"[^A-Za-z0-9_.-]", "", f"{Path(pdf).stem[:22]}_{ts}".replace(" ", "_"))
    out_md = RUNS_DIR / f"{rid}.md"

    cmd = [PY, "repro_cli.py", "run", f"--pdf={pdf}", f"--mode={mode}",
           "--workdir", str(RUNS_DIR / f"{rid}_ws"),
           "--step-budget", str(step_budget), "--max-iterations", str(max_iter),
           "-o", str(out_md)]
    if execution == "local":
        cmd += ["--vm-host", "local"]          # force local; ignore .env VM_*
        where = "local machine"
    else:
        where = f"VM: {VM_HOST}" if VM_HOST else "configured VM"

    child_env = os.environ.copy()
    if model:
        child_env["OPENAI_MODEL"] = model
    for k in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        if ENV.get(k):
            child_env.setdefault(k, ENV[k])

    cf = open(RUNS_DIR / f"{rid}.console.log", "w")
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=child_env,
                            stdout=cf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    rec = {"id": rid, "pdf": pdf, "mode": mode, "model": model, "where": where,
           "out": str(out_md), "log": str(out_md.with_suffix(".actions.log")),
           "proc": proc, "started": ts, "stopped": False}
    with _lock:
        _runs[rid] = rec
    return {"id": rid}


def stop_run(rid: str) -> dict:
    with _lock:
        rec = _runs.get(rid)
    if not rec or not rec.get("proc"):
        return {"error": "unknown run"}
    proc = rec["proc"]
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=4)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    rec["stopped"] = True
    return {"stopped": rid}


def all_status() -> list[dict]:
    with _lock:
        recs = list(_runs.values())
    recs.sort(key=lambda r: r["started"], reverse=True)
    return [parse_progress(r) for r in recs]


# --- request guards ------------------------------------------------------
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
_REPORT_TYPES = {
    "md": "text/plain; charset=utf-8",
    "json": "application/json",
    "pdf": "application/pdf",
}


def _hostname(netloc: str) -> str:
    netloc = (netloc or "").strip().lower()
    if netloc.startswith("["):  # [::1]:8765
        end = netloc.find("]")
        return netloc[: end + 1] if end != -1 else netloc
    return netloc.rsplit(":", 1)[0] if ":" in netloc else netloc


def trusted_host(headers) -> bool:
    """DNS-rebinding guard: serve only requests addressed to the loopback name.

    A page on attacker.example that re-resolves its name to 127.0.0.1 is
    same-origin with itself, so the browser would let it read run status and
    reports; its requests still carry ``Host: attacker.example``.
    """
    return _hostname(headers.get("Host") or "") in _LOCAL_HOSTS


def trusted_post(headers) -> bool:
    """Only the dashboard's own page may start or stop runs.

    Any website can make the browser send a "simple" cross-site POST (e.g.
    ``text/plain``, no preflight) to 127.0.0.1, which used to launch runs that
    execute code on this machine. Requiring ``application/json`` forces a CORS
    preflight this server never approves, and an Origin, when sent, must be
    this server itself.
    """
    if not trusted_host(headers):
        return False
    origin = headers.get("Origin")
    if origin is not None:
        host = (headers.get("Host") or "").strip().lower()
        if origin.strip().lower() == "null" or urlparse(origin).netloc.lower() != host:
            return False
    content_type = (headers.get("Content-Type") or "").split(";")[0].strip().lower()
    return content_type == "application/json"


def report_path(rec: dict, fmt: str) -> Optional[Path]:
    """The run's report file in a whitelisted format (never the checkpoint/log)."""
    if fmt not in _REPORT_TYPES:
        return None
    return Path(rec["out"]).with_suffix("." + fmt)


# --- HTTP handler --------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not trusted_host(self.headers):
            self._send(403, {"error": "forbidden"}); return
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif u.path == "/api/init":
            self._send(200, {"pdfs": list_pdfs(), "models": list_models(),
                             "default_model": DEFAULT_MODEL, "base_url": BASE_URL,
                             "vm_host": VM_HOST, "pdf_dir": PDF_DIR})
        elif u.path == "/api/status":
            self._send(200, {"runs": all_status()})
        elif u.path == "/api/report":
            rid = q.get("id", [""])[0]
            fmt = q.get("fmt", ["md"])[0]
            with _lock:
                rec = _runs.get(rid)
            if not rec:
                self._send(404, {"error": "no run"}); return
            fp = report_path(rec, fmt)
            if fp is None:
                self._send(400, {"error": "unknown report format"}); return
            if not fp.exists():
                self._send(404, {"error": "not ready"}); return
            self._send(200, fp.read_bytes(), _REPORT_TYPES[fmt])
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not trusted_post(self.headers):
            self._send(403, {"error": "forbidden: requests must come from the dashboard page"})
            return
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n) or "{}") if n > 0 else {}
        except (ValueError, UnicodeDecodeError):
            self._send(400, {"error": "invalid JSON body"}); return
        if not isinstance(body, dict):
            self._send(400, {"error": "JSON body must be an object"}); return
        if u.path == "/api/run":
            self._send(200, start_run(body))
        elif u.path == "/api/stop":
            self._send(200, stop_run(body.get("id", "")))
        else:
            self._send(404, {"error": "not found"})


PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Repro Agent · Control Panel</title>
<style>
:root{--bg:#f6f7f9;--fg:#0f172a;--mut:#64748b;--card:#fff;--bd:#e2e8f0;--acc:#2563eb;--logbg:#0b1020;--logfg:#c8d3f5;--inp:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#0b0f17;--fg:#e5e9f0;--mut:#94a3b8;--card:#141a24;--bd:#243040;--logbg:#080b12;--logfg:#b9c6ef;--inp:#0e141d}}
:root[data-theme=dark]{--bg:#0b0f17;--fg:#e5e9f0;--mut:#94a3b8;--card:#141a24;--bd:#243040;--logbg:#080b12;--logfg:#b9c6ef;--inp:#0e141d}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:26px 20px 70px}
h1{font-size:21px;margin:0 0 2px}.sub{color:var(--mut);font-size:13px;margin-bottom:20px}
.panel{background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:18px 20px;margin-bottom:22px}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
label{font-size:12px;color:var(--mut);display:block;margin-bottom:4px}
select,input{width:100%;padding:8px 10px;border:1px solid var(--bd);border-radius:9px;background:var(--inp);color:var(--fg);font-size:13.5px}
.actions{display:flex;gap:10px;align-items:center;margin-top:14px}
button{border:0;border-radius:9px;padding:9px 18px;font-size:14px;font-weight:600;cursor:pointer}
.run{background:var(--acc);color:#fff}.run:hover{filter:brightness(1.08)}
.stop{background:#dc2626;color:#fff;padding:5px 12px;font-size:12px}
.hint{color:var(--mut);font-size:12px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:16px 18px;margin-bottom:16px}
.chead{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}
.chead h3{margin:0;font-size:15.5px}.meta{color:var(--mut);font-size:12px;margin-top:2px}
.badge{color:#fff;padding:3px 10px;border-radius:99px;font-size:11.5px;font-weight:600;text-transform:capitalize;white-space:nowrap}
.stages{display:flex;align-items:center;margin:14px 0 4px;flex-wrap:wrap;gap:1px}
.st{display:flex;align-items:center;gap:5px;font-size:12px;color:var(--mut)}
.st .dot{width:9px;height:9px;border-radius:99px;background:var(--bd)}
.st.done{color:var(--fg)}.st.done .dot{background:#16a34a}
.st.active{color:var(--acc);font-weight:600}.st.active .dot{background:var(--acc);animation:p 1.2s infinite}
.conn{flex:1;height:2px;background:var(--bd);margin:0 5px;min-width:10px}
@keyframes p{0%,100%{box-shadow:0 0 0 0 color-mix(in srgb,var(--acc) 55%,transparent)}50%{box-shadow:0 0 0 6px transparent}}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:12px 0}
.metrics>div{background:var(--bg);border:1px solid var(--bd);border-radius:9px;padding:8px;text-align:center}
.metrics b{font-size:17px;display:block}.metrics span{color:var(--mut);font-size:11px}
.activity{font-family:ui-monospace,Menlo,monospace;font-size:12px;background:var(--bg);border:1px solid var(--bd);border-radius:8px;padding:7px 10px;margin:6px 0;display:flex;gap:8px;align-items:center}
.ld{width:8px;height:8px;border-radius:99px;background:#16a34a;flex:none;animation:p 1.2s infinite}
.taskbox{display:flex;gap:10px;align-items:flex-start;background:color-mix(in srgb,var(--acc) 10%,transparent);border:1px solid color-mix(in srgb,var(--acc) 34%,transparent);border-radius:11px;padding:11px 13px;margin:12px 0}
.taskbox .ic{font-size:18px;line-height:1.25;flex:none}
.taskbox .tk{min-width:0}
.taskbox .tl{font-weight:700;font-size:13px;color:var(--acc);text-transform:uppercase;letter-spacing:.03em}
.taskbox .td{font-size:13.5px;color:var(--fg);margin-top:3px;word-break:break-word}
.taskbox .td.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px;white-space:pre-wrap}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin:10px 0}
.kv{background:var(--bg);border:1px solid var(--bd);border-radius:9px;padding:8px 10px}.kv span{color:var(--mut);font-size:11px;display:block}.kv b{font-size:13px;word-break:break-all}
.rep-links a{font-size:12px;margin-right:10px;color:var(--acc);text-decoration:none}
.blk{margin-top:8px;font-size:12px}.blk ul{margin:4px 0;padding-left:18px}
details{margin-top:10px}summary{cursor:pointer;color:var(--mut);font-size:12px}
pre.log{background:var(--logbg);color:var(--logfg);padding:11px;border-radius:8px;overflow:auto;font:11.5px/1.5 ui-monospace,Menlo,monospace;max-height:360px;margin:6px 0 0}
.empty{color:var(--mut);text-align:center;padding:26px}
</style></head><body><div class="wrap">
<h1>Paper-Reproducibility Agent · Control Panel</h1>
<div class="sub" id="sub">loading…</div>

<div class="panel">
  <div class="row">
    <div style="grid-column:1/-1"><label>Paper PDF (pick one, or paste a path / URL)</label>
      <select id="pdfsel"></select></div>
    <div style="grid-column:1/-1"><input id="pdfpath" placeholder="…or /path/to/paper.pdf  or  https://arxiv.org/pdf/xxxx.pdf"></div>
    <div><label>Mode</label><select id="mode">
      <option value="reproduce">reproduce</option>
      <option value="reproduce-deep">reproduce-deep</option></select></div>
    <div><label>Model</label><select id="model"></select></div>
    <div><label>Execution</label><select id="execution">
      <option value="local">Local machine</option>
      <option value="vm">Configured VM</option></select></div>
    <div><label>Step budget</label><input id="step" type="number" value="25" min="1"></div>
    <div><label>Max iterations</label><input id="iter" type="number" value="40" min="1"></div>
  </div>
  <div class="actions">
    <button class="run" id="go">▶ Run</button>
    <span class="hint" id="hint"></span>
  </div>
</div>

<div id="runs"></div>
<div class="empty" id="empty">No runs yet — configure above and hit Run.</div>

<script>
const $=s=>document.querySelector(s);
const VC={reproducible:"#16a34a",partially_reproducible:"#d97706",not_reproducible:"#dc2626",inconclusive:"#64748b"};
const SC={RUNNING:"#2563eb",DONE:"#16a34a",STOPPED:"#dc2626",EXITED:"#d97706",PENDING:"#64748b"};
const STAGES=["Summarize","Find repo","Inspect env","Reproduce loop","Report"];
async function init(){
  const d=await (await fetch("/api/init")).json();
  $("#sub").textContent=`Backend: ${d.base_url}  ·  models: ${d.models.length}  ·  VM: ${d.vm_host||"(none)"}  ·  PDFs from ${d.pdf_dir}`;
  $("#pdfsel").innerHTML='<option value="">— choose a PDF —</option>'+d.pdfs.map(p=>`<option value="${p}">${p.split("/").pop()}</option>`).join("");
  $("#model").innerHTML=d.models.map(m=>`<option ${m==d.default_model?"selected":""}>${m}</option>`).join("");
}
$("#go").onclick=async()=>{
  const pdf=$("#pdfpath").value.trim()||$("#pdfsel").value;
  if(!pdf){$("#hint").textContent="pick or type a PDF first";return;}
  $("#hint").textContent="launching…";
  const body={pdf,mode:$("#mode").value,model:$("#model").value,execution:$("#execution").value,
    step_budget:+$("#step").value,max_iterations:+$("#iter").value};
  const r=await (await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})).json();
  $("#hint").textContent=r.id?("started "+r.id):("error: "+(r.error||"?"));
  tick();
};
async function stop(id){await fetch("/api/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id})});tick();}
function stageBar(stage,status){return '<div class="stages">'+STAGES.map((s,i)=>{
  let c="st";if(i<stage)c="st done";else if(i==stage&&status=="RUNNING")c="st active";else if(status=="DONE")c="st done";
  return `<div class="${c}"><span class="dot"></span>${s}</div>`;}).join('<div class="conn"></div>')+'</div>';}
function card(r){
  const col=r.report&&r.report.verdict?VC[r.report.verdict]:SC[r.status]||"#64748b";
  const badge=r.report&&r.report.verdict?r.report.verdict.replace(/_/g," "):r.status;
  let done="";
  if(r.done&&r.report&&!r.report.error){const rp=r.report;
    done=`<div class="grid">
      <div class="kv"><span>Repository</span><b>${rp.repo||"—"}</b></div>
      <div class="kv"><span>Confidence</span><b>${rp.confidence||"—"}</b></div>
      <div class="kv"><span>Claims reproduced</span><b>${rp.claims_reproduced}/${rp.claims_total}</b></div>
      <div class="kv"><span>Commands ok</span><b>${rp.cmd_ok}/${rp.cmd_total}</b></div></div>
      <div class="rep-links">${["md","json","pdf"].filter(f=>rp.files[f]).map(f=>`<a href="/api/report?id=${r.id}&fmt=${f}" target="_blank">${f} report ↗</a>`).join("")}</div>
      ${rp.blockers&&rp.blockers.length?`<div class="blk">Blockers:<ul>${rp.blockers.map(b=>`<li>${esc(b).slice(0,160)}</li>`).join("")}</ul></div>`:""}`;}
  const stopBtn=r.status=="RUNNING"?`<button class="stop" onclick="stop('${r.id}')">■ Stop</button>`:"";
  const tk=r.task||{};
  const taskBox=(r.status=="RUNNING"&&tk.label)?`<div class="taskbox"><span class="ic">${tk.icon||"▶"}</span>`+
    `<div class="tk"><div class="tl">${esc(tk.label)}</div>`+
    `${tk.detail?`<div class="td${tk.mono?' mono':''}">${esc(tk.detail)}</div>`:""}</div></div>`:"";
  return `<div class="card">
    <div class="chead"><div><h3>${esc(r.pdf)}</h3>
      <div class="meta">${r.mode} · ${esc(r.model)} · ${esc(r.where)} · ${r.id}</div></div>
      <div style="display:flex;gap:8px;align-items:center">${stopBtn}
      <span class="badge" style="background:${col}">${esc(badge)}</span></div></div>
    ${stageBar(r.stage,r.status)}
    ${taskBox}
    <div class="metrics">
      <div><b>${r.iterations}</b><span>iterations</span></div>
      <div><b>${r.tool_calls}</b><span>tool calls</span></div>
      <div><b>${r.commands}</b><span>shell cmds</span></div>
      <div><b>${r.elapsed}</b><span>elapsed</span></div></div>
    <div class="activity">${r.status=="RUNNING"?'<span class="ld"></span>':""}${esc(r.activity)}</div>
    ${done}
    <details data-run="${r.id}" ${r.status=="RUNNING"?"open":""}><summary>live log · ${r.log_lines} lines</summary>
      <pre class="log" data-log="${r.id}">${r.tail.map(esc).join("\n")}</pre></details></div>`;
}
function esc(s){return (s||"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}
async function tick(){
  try{const d=await (await fetch("/api/status")).json();
    // Preserve per-run log scroll + open state across the full re-render so the
    // log follows the tail (jumps to the last line) yet lets you scroll up to read.
    const scroll={}, open={};
    document.querySelectorAll("pre.log").forEach(el=>{
      scroll[el.dataset.log]={bottom: el.scrollHeight-el.scrollTop-el.clientHeight<8, top: el.scrollTop};});
    document.querySelectorAll("details[data-run]").forEach(x=>{open[x.dataset.run]=x.open;});
    $("#empty").style.display=d.runs.length?"none":"block";
    $("#runs").innerHTML=d.runs.map(card).join("");
    document.querySelectorAll("details[data-run]").forEach(x=>{ if(x.dataset.run in open) x.open=open[x.dataset.run]; });
    document.querySelectorAll("pre.log").forEach(el=>{
      const p=scroll[el.dataset.log];
      el.scrollTop=(!p||p.bottom)?el.scrollHeight:p.top;});  // new or following -> jump to last line
  }catch(e){}
}
init();tick();setInterval(tick,2000);
</script></div></body></html>"""


def _free_port(start: int) -> int:
    for p in range(start, start + 40):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start


def main() -> None:
    global PDF_DIR
    ap = argparse.ArgumentParser(description="Web control panel for the reproducibility agent.")
    ap.add_argument("--port", type=int, default=int(os.environ.get("REPRO_DASHBOARD_PORT", 8765)))
    ap.add_argument("--pdf-dir", default=os.environ.get("REPRO_PDF_DIR", PDF_DIR),
                    help="Directory scanned for the PDF dropdown (default: ~/Downloads).")
    args = ap.parse_args()
    PDF_DIR = args.pdf_dir
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    port = _free_port(args.port)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"CONTROL PANEL READY  http://127.0.0.1:{port}")
    print(f"provider={BASE_URL}  default_model={DEFAULT_MODEL}  vm={VM_HOST or '(none)'}  python={PY}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")


if __name__ == "__main__":
    main()
