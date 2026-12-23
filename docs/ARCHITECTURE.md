# Seffle Architecture

Seffle is a minimal, high-leverage Rust LLM harness built from first principles around six core mechanisms:

## 1. Rust-Owned Canonical Capabilities & Ultra-Thin REPL Workers (`src/workspace.rs`, `src/repl/`)

The model gets a single `repl` tool (configurable as standard JSON `function` or Responses API `custom` freeform input). Every workspace primitive is implemented **once in Rust** (`WorkspaceFs`) and exposed over `HostBridge`:
- **Canonical FS, Policy & Fail-Closed OS Sandbox (`src/workspace.rs`, `src/sandbox.rs`)**: `read`, `write`, `edit`, `apply_patch` (multi-file `*** Begin Patch` format preserving symlinks, CRLF/LF, and Unix file modes), `glob`, and `grep` (`rg` fast-path + uncapped Rust fallback), all guarded by a pluggable `PolicyEngine` (`AllowAllPolicy`, `WorkspaceBoundaryPolicy`, `ReadOnlyPolicy`). When `--sandbox workspace-write` or `--sandbox read-only` is set, native zero-dependency **Linux Landlock LSM** syscalls (`pre_exec`) or **macOS Seatbelt** (`/usr/bin/sandbox-exec` with parameterized `-D` rules) confine every REPL worker and background job irreversibly in the kernel (with private `0700` `TMPDIR` scratch dirs instead of shared `/tmp`), failing closed (`SANDBOX_UNAVAILABLE`) on unsupported platforms.
- **Project Environment Auto-Detection**: `DetectedEnv` automatically discovers `.venv`, `venv`, `VIRTUAL_ENV`, `CONDA_PREFIX`, and container testbeds (`/opt/miniconda3/envs/testbed`) and injects them into `sh`, `run`, `jobs`, and `BashRepl` so project dependencies work out of the box.
- **Python (`python`)**: Ultra-thin persistent Python 3 worker with POSIX private FD isolation (`dup` + `FD_CLOEXEC`) and `-I` stdlib isolation so subprocess output or repo filenames (`difflib.py`, etc.) never corrupt the RPC channel.
- **JavaScript (`js`)**: Ultra-thin persistent Node.js async worker (`vm.Context` with top-level `await`, `var` persistence, implicit return) delegating every capability to Rust `HostBridge`.
- **Bash (`bash`)**: Persistent Bash shell with full `HostBridge` parity via an authenticated per-eval loopback bridge (`seffle _bridge-call`), exposing `apply_patch`, `ctx_*`, `job_*`, `agent_*`, and `mcp_*` natively as shell functions.

## 2. Canonical Multi-Provider IR & Active Context Economics (`src/llm/`, `src/context.rs`)

- **Provider-Agnostic `ContextItem` IR**: `ContextManager` and session journals store canonical `ContextItem` values (`UserText`, `DeveloperText`, `AssistantText`, `ToolCall`, `ToolResult`, `OpaqueReasoning { provider, payload }`), decoupling context management from any single vendor wire format while preserving lossless same-provider reasoning roundtrips (OpenAI `encrypted_content`, Anthropic `thinking` + `signature`).
- **Native OpenAI & Anthropic Clients**: `OpenAiResponsesClient` (Codex OAuth or API key, SSE + retries) and `AnthropicMessagesClient` (`ANTHROPIC_API_KEY`, SSE + retries). `MultiProviderClient` routes `claude*` to Anthropic and OpenAI/Codex models to OpenAI, allowing seamless mid-session model switching.
- **Explicit Cache Breakpoints & API Calibration**: `ctx.checkpoint(name)` records immutable prefix boundaries that map directly to Anthropic `cache_control: {"type": "ephemeral"}` markers while remaining byte-identical for OpenAI prefix caching. Per-block token counts are calibrated from real API `input_tokens` deltas, and a hard-budget recovery valve (`hard_compact_ratio = 0.90`) prevents HTTP 400 context overflow while keeping REPL variables and `out[n]` alive.

## 3. Unified Reactive Wakeups, Lossless PTY Jobs & Sub-Agents-as-Code (`src/wait.rs`, `src/jobs.rs`, `src/subagents.rs`)

- **Unified `WakeMux` (`src/wait.rs`)**: Single `tokio::select!` multiplexer unifying per-job `watch::Sender<JobProgress>`, subagent completion state, pure timers, turn cancellation, and live user steering (`SteerQueue` wakes parked yields in `<1ms`). Calling `wait(jobs=..., agents=..., until=..., wait_all=False, timeout_ms=...)` or `yield_until(...)` works uniformly across Python, JS (`Promise.all`/`Promise.race` concurrent host calls), and Bash (`wait_any`/`yield_any` with paused cell timeout).
- **Hybrid Auto-Yield `run(cmd, timeout=15, pty=False)`**: Runs commands with detected venv/conda `PATH` active; always returns a uniform `CmdResult` (`.completed`, `.running`, `.ok`, `.code`, `.job_id`, `.stdout`, `.stderr`), auto-reaps completed ephemeral jobs, kills orphans on cancel via RAII `KillOnDrop`, and supports Unix PTY (`pty=True`).
- **Prefix-Cached Sub-Agent Forking (`src/subagents.rs`)**: `agents.spawn(task, cwd=None, model=None, mode=None, max_steps=24, inherit_prefix=False)` launches depth-bounded child `AgentSession`s. With `inherit_prefix=True`, forked children inherit the parent's exact `prompt_cache_key` (routing to the same OpenAI GPU replica), verbatim `instructions`, byte-identical `blocks[0..N]` prefix, and an automatic Anthropic `fork_boundary` `cache_control` breakpoint.

## 4. Lazy Per-Session MCP-as-Code (`src/mcp.rs`)

- Full generic MCP support across **stdio**, **Streamable HTTP (`2025-03-26`)**, and **legacy SSE** transports with `~/.seffle/mcp.json` auto-discovery, opt-in `--trust-repo-mcp` for repo `.mcp.json`, and ACP `mcpServers` passthrough.
- **Zero-Schema MCP & Progressive-Disclosure Skills (`src/mcp.rs`, `src/prompt.rs`)**: Servers are scoped per session and connected **lazily on first use** (zero startup penalty when untouched), exposing tools, resources, and prompts as native REPL functions (`mcp.<server>.<tool>(...)`) with zero JSON schemas injected into the model prompt. Project instructions (`AGENTS.override.md`, `AGENTS.md`, `CLAUDE.md`) cascade from user home and git root down to `cwd`, and `SKILL.md` Agent Skills are indexed compactly in deterministic sorted order (preserving KV-cache prefix stability) and read on demand via `read()`.

## 5. Unified Daemon Core, Session Journal & Protocols (`src/daemon.rs`, `src/server/`)

- **`SessionManager`** is the single runtime core shared by CLI, JSON-RPC daemon, and ACP.
- **O(1) Delta Event-Sourced Journal & Crash Repair** (`~/.seffle/sessions/<id>.jsonl` + `<id>.meta.json`) appends `TurnStarted` / `BlocksAppended` / `Compacted` deltas per turn (preserving raw history across compactions, listing sessions in O(1) via sidecar metadata, and automatically detecting/repairing interrupted turns after a mid-turn crash), powering `seffle sessions`, `--resume <id>`, JSON-RPC `session/load`, and ACP `loadSession: true`.
- **Non-Blocking Multiplexing**: Cancellation (`session/cancel`) and mid-turn steering (`session/steer`) channels live outside the session lock so live redirections and interrupts take effect immediately without blocking.
- **Transports**: Native JSON-RPC 2.0 over stdio, Unix domain socket (`--socket`), or authenticated TCP (`--listen`), plus full ACP stdio (`seffle acp`) for T3 Code / Zed.
