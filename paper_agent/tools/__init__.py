"""Model-facing tool definitions for the reproducibility agent.

Superset of the AE reviewer's tools, minus HotCRP, plus three that this CLI
needs and the reviewer never did:

* ``read_local_pdf`` — the input PDF is a local file, not a URL.
* ``web_search`` / ``search_github_repositories`` — mode 1 must *discover* the
  repository, so the agent needs to search the open web and GitHub.

The VM tools run on the local machine by default (``host="local"``), which is how
``git clone`` + build + run happens for this CLI. Dispatch and per-run state live
in :class:`repro_agent.tools.session.ReproToolSession`.
"""

REPRO_TOOL_DEFINITIONS = [
    # ------------------------------------------------------------------
    # Paper reading (local file)
    # ------------------------------------------------------------------
    {
        "name": "read_local_pdf",
        "description": (
            "Read text from the input paper PDF (a local file already provided to you). "
            "You do not pass a path — just choose a section, length, and offset. Use this "
            "first to understand the paper's claims and to find the code/artifact URL and "
            "run instructions. If a result is truncated it tells you the exact offset to "
            "pass next; page forward with that offset rather than re-reading from the start."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "section_hint": {
                    "type": "string",
                    "enum": ["abstract", "introduction", "results", "artifact_appendix", "full"],
                    "description": "Section to focus on (default 'full').",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters to return (default 12000).",
                },
                "offset": {
                    "type": "integer",
                    "description": (
                        "Start character offset within the section (default 0). Use the "
                        "offset suggested at the end of a truncated result to read the next part."
                    ),
                },
            },
            "required": [],
        },
    },
    # ------------------------------------------------------------------
    # Discovery: find the repository
    # ------------------------------------------------------------------
    {
        "name": "web_search",
        "description": (
            "Search the web (Google via serper.dev / Google CSE when configured, else "
            "DuckDuckGo). Use to find a paper's open-source repository, project page, or "
            "documentation when the URL is not printed in the paper. "
            "Returns a ranked list of {title, url, snippet}."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query, e.g. '<paper title> github code'."},
                "max_results": {"type": "integer", "description": "Max results (default 8)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_github_repositories",
        "description": (
            "Search GitHub repositories by keyword (paper title + distinctive system/method names). "
            "Often the most reliable way to locate a paper's artifact repo. Returns full_name, url, "
            "description, stars, language, and license."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Repository search query."},
                "max_results": {"type": "integer", "description": "Max results (default 8)."},
            },
            "required": ["query"],
        },
    },
    # ------------------------------------------------------------------
    # GitHub inspection
    # ------------------------------------------------------------------
    {
        "name": "fetch_github_repo",
        "description": (
            "Fetch metadata and file tree for a GitHub or GitLab (incl. self-hosted) repository: "
            "README, directory structure, license, last activity, and stars. For any other host "
            "(Bitbucket, Codeberg, Gitee, anonymous.4open.science, …) it returns a note telling "
            "you to clone the repo with git via vm_run_command instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "repo_url": {"type": "string", "description": "Full repo URL (GitHub or GitLab), e.g. https://github.com/owner/repo"},
                "fetch_readme": {"type": "boolean", "description": "Include README content (default true)."},
                "max_depth": {"type": "integer", "description": "Directory tree depth (default 2)."},
            },
            "required": ["repo_url"],
        },
    },
    {
        "name": "fetch_file_content",
        "description": (
            "Fetch the raw text of a specific file in a GitHub repository (README, Dockerfile, "
            "setup scripts, requirements.txt, experiment runners) without cloning."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "repo_url": {"type": "string", "description": "Full GitHub URL"},
                "file_path": {"type": "string", "description": "Path within the repo, e.g. 'scripts/run.sh'"},
                "max_chars": {"type": "integer", "description": "Maximum characters to return (default 4000)."},
            },
            "required": ["repo_url", "file_path"],
        },
    },
    {
        "name": "check_license",
        "description": (
            "Check whether a GitHub or GitLab repository has an OSI-approved open-source license. "
            "For other hosts, returns a note to clone and read the LICENSE file."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"repo_url": {"type": "string"}},
            "required": ["repo_url"],
        },
    },
    {
        "name": "check_doi_or_archive",
        "description": (
            "Check whether the artifact has a persistent identifier such as a Zenodo DOI, "
            "Figshare entry, or a stable GitHub release tag. Useful for verifying the "
            "zenodo/doi links the paper prints."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "repo_url": {"type": "string"},
                "doi_url": {"type": "string", "description": "Optional explicit DOI URL."},
            },
            "required": ["repo_url"],
        },
    },
    # ------------------------------------------------------------------
    # Web / URL PDF
    # ------------------------------------------------------------------
    {
        "name": "fetch_web_url",
        "description": (
            "Fetch the text content of any web URL (strips HTML). Use for documentation sites, "
            "project pages, or a landing page found via search."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 4000)."},
            },
            "required": ["url"],
        },
    },
    {
        "name": "extract_pdf_text",
        "description": (
            "Download and extract text from a PDF at a URL (e.g. an arXiv PDF or a supplementary "
            "document). For the input paper itself, prefer read_local_pdf."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Direct URL to the PDF."},
                "section_hint": {
                    "type": "string",
                    "enum": ["abstract", "artifact_appendix", "introduction", "full"],
                    "description": "Section to focus on (default 'full').",
                },
            },
            "required": ["url"],
        },
    },
    # ------------------------------------------------------------------
    # Execution environment (local subprocess by default; SSH if configured)
    # ------------------------------------------------------------------
    {
        "name": "vm_connect",
        "description": (
            "Open the execution environment where you clone and run code. Call with no arguments to "
            "use the environment configured for this run (local machine by default). Must be called "
            "before vm_run_command / vm_read_file / vm_upload_file. Returns OS, disk, memory, Python, "
            "and Docker info."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "host": {"type": "string", "description": "Optional hostname/IP for an alternate SSH machine."},
                "user": {"type": "string", "description": "Optional SSH username."},
                "key_path": {"type": "string", "description": "Optional SSH private key path (use this OR password)."},
                "password": {"type": "string", "description": "Optional SSH password (use this OR key_path)."},
                "step_budget": {
                    "type": "integer",
                    "description": (
                        "Optional lower command budget. The run's configured budget is a cap that "
                        "this cannot raise, and commands are counted across reconnects."
                    ),
                },
                "port": {"type": "integer", "description": "SSH port (default 22)."},
            },
            "required": [],
        },
    },
    {
        "name": "vm_run_command",
        "description": (
            "Execute a shell command in the execution environment (clone, install, build, run "
            "experiments). Returns stdout, stderr, exit_code, duration, and success. Every call is a "
            "numbered step counted against the run's budget. Commands run in the run's workspace "
            "unless cwd is given; a relative cwd is resolved inside the workspace. Very long output "
            "keeps its beginning and its end."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
                "cwd": {"type": "string", "description": "Working directory for the command (optional)."},
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Timeout in seconds (default 300, maximum 14400).",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "vm_read_file",
        "description": (
            "Read a file in the execution environment. Useful for inspecting logs, generated result "
            "files, metrics JSON/CSV, or plots' underlying data."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "remote_path": {
                    "type": "string",
                    "description": "Path to the file; a relative path is resolved inside the workspace.",
                },
                "max_chars": {"type": "integer", "description": "Maximum characters to return (default 8000)."},
            },
            "required": ["remote_path"],
        },
    },
    {
        "name": "vm_upload_file",
        "description": "Copy/upload a local file into the execution environment.",
        "input_schema": {
            "type": "object",
            "properties": {
                "local_path": {"type": "string", "description": "Path to the local file."},
                "remote_path": {"type": "string", "description": "Destination path."},
            },
            "required": ["local_path", "remote_path"],
        },
    },
    {
        "name": "vm_disconnect",
        "description": "Close the execution environment connection. Call when all execution is complete.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]
