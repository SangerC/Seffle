# Security Policy

## Threat Model & Sandboxing

Seffle executes model-generated code directly inside a persistent local REPL (`python`, `js`, or `bash`) in the target workspace directory.

- **Optional fail-closed OS sandbox (`--sandbox`):** No OS sandbox is enabled by default (`--sandbox off`). On **Linux 6.2+ / WSL2** (native **Landlock LSM ABI ≥ 3**, enforcing `FS_TRUNCATE`) and **macOS** (deny-by-default **Seatbelt** `/usr/bin/sandbox-exec`), `--sandbox workspace-write` and `--sandbox read-only` confine filesystem writes for REPL workers, background jobs, and stdio MCP servers (with private `0700` `TMPDIR` isolation rather than exposing `/tmp`), matched by Rust HostBridge policies and canonicalized subagent `cwd` checks. If confinement is requested on an unsupported host, Seffle fails closed (`SANDBOX_UNAVAILABLE`) instead of executing unconfined.
- **Exact sandbox boundary & untrusted repositories:** Landlock and Seatbelt confine **filesystem writes** inside the workspace; they are **not** a full VM/container boundary. In particular, they do not block outbound network access, remote HTTP/SSE MCP servers, local Linux `AF_UNIX` IPC (e.g. `docker.sock`, `systemd --user`, or an unauthenticated local daemon socket), or Linux metadata-only operations (`chmod`, `utime`, `setxattr`), and in `workspace-write` mode repo files like `.git/hooks` remain writable. For untrusted repositories where full OS/network/IPC isolation is required, run `seffle` inside a container (Docker/Podman) or VM.
- **Project-local `.mcp.json`, `.venv`, and instructions:** Repo-local `.mcp.json` configs AND repo-local `.venv`/`venv`/`.env` Python/shell environments are ignored by default so opening a session in a cloned repository cannot execute attacker code before the first model call (opt in with `--trust-repo` or `--trust-repo-mcp` / `--trust-repo-env`). Repo-local `AGENTS.md` / `CLAUDE.md` / `SKILL.md` discovery rejects symlinks escaping the authorized repo/instruction root and uses bounded reads.
- **Credential scrubbing:** `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `CODEX_API_KEY`, and `SEFFLE_DAEMON_TOKEN` are stripped from child REPL, background job, and stdio MCP subprocess environments.
- **Daemon & journals:** Prefer stdio (`seffle daemon` / `seffle acp`) or Unix sockets (`--socket`) over TCP (`--listen`). Session journals (`~/.seffle/sessions/*.jsonl`) and job logs are created with `0600`/`0700` permissions on Unix.

## Reporting a Vulnerability

Please open a private security advisory on GitHub (`SangerC/Seffle`) or contact the maintainers directly before disclosing publicly.
