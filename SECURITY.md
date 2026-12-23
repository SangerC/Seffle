# Security Policy

## Threat Model & Sandboxing

Seffle executes model-generated code directly inside a persistent local REPL (`python`, `js`, or `bash`) in the target workspace directory.

- **Optional fail-closed OS sandbox (`--sandbox`):** No OS sandbox is enabled by default (`--sandbox off`). On **Linux 5.13+ / WSL2** (native **Landlock LSM**) and **macOS** (native **Seatbelt** `/usr/bin/sandbox-exec`), `--sandbox workspace-write` and `--sandbox read-only` enforce filesystem write confinement in the kernel (inherited irreversibly by all child REPL, shell, and background job processes, with private `0700` `TMPDIR` isolation rather than exposing `/tmp`), matched by Rust HostBridge policies and subagent `cwd` boundary checks. If confinement is requested on an unsupported host, Seffle fails closed (`SANDBOX_UNAVAILABLE`) instead of executing unconfined.
- **Untrusted repositories:** Use `--sandbox read-only` / `--sandbox workspace-write` (on Linux or macOS) or run `seffle` inside a container (Docker/Podman) or VM when working on untrusted codebases. Note that Landlock/Seatbelt confine filesystem writes, not outbound network access; use a network-isolated container/VM if you also need network confinement.
- **Project-local `.mcp.json` & `.venv`:** Both repo-local `.mcp.json` configs AND repo-local `.venv`/`venv`/`.env` Python/shell environments are ignored by default so opening a session in a cloned repository cannot execute attacker code before the first model call. Opt in explicitly with `--trust-repo` (or individually via `--trust-repo-mcp` / `--trust-repo-env`). User-level `~/.seffle/mcp.json` always takes precedence over repo entries.
- **Credential scrubbing:** `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `CODEX_API_KEY`, and `SEFFLE_DAEMON_TOKEN` are stripped from child REPL, background job, and stdio MCP subprocess environments.
- **Daemon & journals:** Prefer stdio (`seffle daemon` / `seffle acp`) or Unix sockets (`--socket`) over TCP (`--listen`). Session journals (`~/.seffle/sessions/*.jsonl`) and job logs are created with `0600`/`0700` permissions on Unix.

## Reporting a Vulnerability

Please open a private security advisory on GitHub (`SangerC/Seffle`) or contact the maintainers directly before disclosing publicly.
