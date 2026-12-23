<img src="assets/icon.svg" width="64" height="64" alt="">

# Seffle

Minimal, high-leverage LLM harness written in Rust. See [AGENTS.md](AGENTS.md) for the constitution and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for system design.

## Core Primitives

- **One tool: a stateful REPL** (`python`, `js`, or `bash` modes; `function` JSON or Responses API `custom` freeform tool input).
- **Rust-owned canonical capabilities as code**: `read`, `write`, `edit`, `apply_patch`, `grep`, `glob`, `sh`, `run` (lossless auto-yield + optional PTY), saved turn outputs (`out[n]`), and automatic `.venv`/conda environment detection across Python, JS, and Bash.
- **Multi-provider IR & KV-cache-aware context control**: native OpenAI Responses API + Anthropic Messages API clients over a canonical `ContextItem` IR; `ctx.stats()`, `ctx.checkpoint(name)` (mapped to explicit Anthropic `cache_control` breakpoints), `ctx.rewind(...)`, `ctx.compact(...)`, API-calibrated token accounting, and automatic hard-budget recovery while keeping REPL memory alive.
- **Event-driven async jobs & Sub-Agents-as-Code**: `jobs.{spawn,wait,yield_until,tail,output,list,kill}` and `agents.{spawn,wait,yield_until,status,list,cancel}` eliminate polling loops and enable parallel isolated sub-agent fan-out from code.
- **Zero-schema lazy MCP-as-Code**: generic stdio, Streamable HTTP (`2025-03-26`), and legacy SSE MCP servers auto-discovered from `~/.seffle/mcp.json` (plus opt-in `--trust-repo-mcp` for repo `.mcp.json`) or passed over ACP/JSON-RPC, connected lazily per session on first call (`mcp.<server>.<tool>(...)`).
- **Hierarchical `AGENTS.md` & Agent Skills (`SKILL.md`)**: automatically layers user-global (`~/.seffle/AGENTS.md`, `~/.codex/AGENTS.md`, `~/.claude/CLAUDE.md`) and git-root-to-`cwd` `AGENTS.override.md` / `AGENTS.md` / `CLAUDE.md`, and discovers `SKILL.md` skills across `~/.{seffle,agents,codex,claude}/skills` and repo `.{seffle,agents,codex,claude}/skills` using progressive disclosure (compact index in prompt; full `SKILL.md` read on demand via `read()`).
- **Unified daemon, session persistence & ACP**: append-only session journals (`loadSession`, `--resume`), non-blocking `session/cancel`, mid-turn `session/steer`, Unix socket / authenticated TCP JSON-RPC (`seffle daemon`), and full ACP stdio (`seffle acp`) for T3 Code and Zed.

## Install & Auth Setup

Requires Rust (`cargo`) and `python3` (for the default Python REPL mode).

```bash
git clone https://github.com/SangerC/Seffle.git
cd Seffle
cargo install --path .
```

**Authentication** (auto-detected — verify anytime with `seffle doctor`):
- **Codex / ChatGPT subscription (used first by default):** if you've signed in with `codex login`, Seffle automatically reads `~/.codex/auth.json` (or `~/.seffle/auth.json` / `CODEX_HOME/auth.json` / `--auth-file <path>`) and refreshes expired tokens automatically.
- **OpenAI API key:** `export OPENAI_API_KEY="sk-..."` (pass `--auth api-key` or `SEFFLE_AUTH=api-key` to prefer your API key when `~/.codex/auth.json` also exists).
- **Anthropic API key:** `export ANTHROPIC_API_KEY="sk-ant-..."` (`claude-*` models auto-route to the Anthropic Messages API).

## Quick Start

```bash
# Check auth (prefers Codex subscription `~/.codex/auth.json`, falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`)
seffle doctor

# One-shot prompt (Python REPL mode by default; auto-routes gpt-* to OpenAI and claude-* to Anthropic)
seffle --model gpt-6.2-sol run "Inspect this repository and summarize its architecture."
seffle --model claude-sonnet-4-6 run "Audit error handling across src/."

# Interactive chat & session resume
seffle --model gpt-6.2-sol --mode python chat
seffle sessions
seffle chat --resume <session_id>

# Experiment with Bash or JS (experimental) REPL modes
seffle --mode js run "List all Rust source files and their line counts."
seffle --mode bash run "Apply a patch and run tests."

# Run native JSON-RPC daemon (stdio, Unix socket, or authenticated TCP) or ACP stdio server
seffle daemon --socket /tmp/seffle.sock
seffle daemon --listen 127.0.0.1:7777
seffle acp

# Opt in to repo-local `.mcp.json` and `.venv` for trusted repositories (disabled by default)
seffle --trust-repo run "Run tests and list configured MCP tools"

# Fail-closed OS sandbox confinement on Linux 6.2+ / WSL2 (Landlock ABI >= 3) and macOS (Seatbelt)
seffle --sandbox workspace-write run "Fix the failing unit test"
seffle --sandbox read-only run "Audit this repository without modifying any files"

# Multi-repo workspaces: explicitly include an ancestor directory for AGENTS.md & SKILL.md discovery
seffle --instruction-root ~/workspace --cwd ~/workspace/repos/api/src doctor
```

## Security & Sandboxing

By default, Seffle runs model-generated code directly in a local REPL for low friction in trusted workspaces. On **Linux 6.2+ / WSL2** (native **Landlock LSM ABI ≥ 3**) and **macOS** (deny-by-default **Seatbelt** `/usr/bin/sandbox-exec`), pass `--sandbox workspace-write` (writes confined to `<cwd>` and a private `0700` `TMPDIR` scratch dir; everything else read-only) or `--sandbox read-only` for fail-closed filesystem-write confinement across REPL workers, background jobs, and stdio MCP servers. For full network/IPC isolation on untrusted repos, run inside a container or VM. Repo-local `.mcp.json` files and `.venv`/`venv`/`.env` interpreters are ignored unless `--trust-repo` (or `--trust-repo-mcp` / `--trust-repo-env`) is passed, repo `AGENTS.md`/`SKILL.md` symlinks escaping the workspace root are blocked, and harness API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `CODEX_API_KEY`, `SEFFLE_DAEMON_TOKEN`) are scrubbed from child environments. See [SECURITY.md](SECURITY.md) for details.
