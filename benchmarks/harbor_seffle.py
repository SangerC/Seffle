"""
Harbor custom agent adapter for Seffle.

Runs Seffle inside Harbor Docker containers (Terminal-Bench 2.0, SWE-bench Verified, etc.)
with per-step JSONL trajectory logging, automatic Python 3.8+ / Bash fallback, and
matched effort/verbosity knobs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
from pathlib import Path

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


def _locate_seffle_binary() -> Path:
    if env_bin := os.environ.get("SEFFLE_BIN"):
        p = Path(env_bin)
        if p.is_file():
            return p
        raise FileNotFoundError(f"SEFFLE_BIN does not exist: {p}")
    repo_root = Path(__file__).resolve().parent.parent
    home = Path.home()
    candidates = [
        repo_root / "benchmarks" / "bin" / "seffle-musl",
        home / ".local" / "bin" / "seffle-musl",
        home / ".local" / "bin" / "seffle",
        home / ".cache" / "seffle-target" / "x86_64-unknown-linux-musl" / "release" / "seffle",
        home / ".cache" / "seffle-target" / "release" / "seffle",
        repo_root / "target" / "release" / "seffle",
    ]
    existing = [c for c in candidates if c.is_file()]
    if existing:
        # Always pick the most recently built binary so stale artifacts can never shadow a fresh build!
        return max(existing, key=lambda p: p.stat().st_mtime)
    raise FileNotFoundError(
        "Could not find compiled `seffle` binary. Build with `benchmarks/build_static.sh` "
        "or set SEFFLE_BIN=/path/to/seffle."
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _locate_codex_auth() -> Path | None:
    if explicit := os.environ.get("SEFFLE_AUTH_FILE"):
        p = Path(explicit)
        if p.is_file():
            return p
    if codex_home := os.environ.get("CODEX_HOME"):
        p = Path(codex_home) / "auth.json"
        if p.is_file():
            return p
    for p in [Path.home() / ".seffle" / "auth.json", Path.home() / ".codex" / "auth.json"]:
        if p.is_file():
            return p
    return None


class SeffleAgent(BaseInstalledAgent):
    """Runs Seffle inside Harbor benchmark containers (Terminal-Bench, SWE-bench, etc.)."""

    @staticmethod
    def name() -> str:
        return "seffle"

    async def install(self, environment: BaseEnvironment) -> None:
        bin_path = _locate_seffle_binary()
        await environment.upload_file(bin_path, "/usr/local/bin/seffle")
        await self.exec_as_root(environment, command="chmod +x /usr/local/bin/seffle")

    async def _ensure_auth(self, environment: BaseEnvironment) -> None:
        # Only upload host Codex OAuth auth.json when explicitly requested (or no API key env is set
        # and SEFFLE_HARBOR_UPLOAD_CODEX_AUTH=1), and NEVER fall back to uploading an unstripped file!
        if os.environ.get("SEFFLE_HARBOR_UPLOAD_CODEX_AUTH", "").lower() not in ("1", "true", "yes"):
            return
        auth_path = _locate_codex_auth()
        if auth_path is None:
            raise FileNotFoundError("SEFFLE_HARBOR_UPLOAD_CODEX_AUTH=1 set, but no Codex auth.json found")

        raw = json.loads(auth_path.read_text(encoding="utf-8"))
        if isinstance(raw.get("tokens"), dict):
            raw["tokens"].pop("refresh_token", None)
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(raw, tf)
            sanitized_path = Path(tf.name)

        try:
            await self.exec_as_agent(environment, command="mkdir -p ~/.codex")
            await environment.upload_file(sanitized_path, "/tmp/.seffle_auth.json")
            await self.exec_as_agent(
                environment,
                command="mv /tmp/.seffle_auth.json ~/.codex/auth.json && chmod 600 ~/.codex/auth.json",
            )
        finally:
            sanitized_path.unlink(missing_ok=True)

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        await self._ensure_auth(environment)
        model = (self.model_name or "gpt-6.2-sol").split("/")[-1]
        requested_mode = os.environ.get("SEFFLE_REPL_MODE", "python")
        tool_format = os.environ.get("SEFFLE_TOOL_FORMAT", "auto")
        effort = os.environ.get("SEFFLE_REASONING_EFFORT", "low")
        verbosity = os.environ.get("SEFFLE_VERBOSITY", "low")
        bin_path = _locate_seffle_binary()
        bin_sha = _sha256_file(bin_path)

        # Auto-fallback to bash mode if a minimal container lacks Python 3.8+
        repl_mode = requested_mode
        if repl_mode == "python":
            chk = await self.exec_as_agent(
                environment,
                command=(
                    "python3 -c 'import sys; assert sys.version_info >= (3, 8)' >/dev/null 2>&1 "
                    "&& echo HAS_PY || echo NO_PY"
                ),
            )
            if "HAS_PY" not in (chk.stdout or ""):
                repl_mode = "bash"

        env = {
            "SEFFLE_TRAJECTORY": "/logs/agent/seffle_trajectory.jsonl",
        }
        for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "SEFFLE_BASE_URL"):
            if val := os.environ.get(key):
                env[key] = val
        if effort:
            env["SEFFLE_REASONING_EFFORT"] = effort
        if verbosity:
            env["SEFFLE_VERBOSITY"] = verbosity

        cmd = (
            f"seffle --model {shlex.quote(model)} "
            f"--mode {shlex.quote(repl_mode)} "
            f"--tool-format {shlex.quote(tool_format)} "
            f"run --json -- {shlex.quote(instruction)} "
            f"> /logs/agent/seffle_result.json 2> /logs/agent/seffle_stderr.log"
        )
        await self.exec_as_agent(environment, command=cmd, env=env)

        res = await self.exec_as_agent(
            environment,
            command="cat /logs/agent/seffle_result.json 2>/dev/null || true",
        )
        raw = (res.stdout or "").strip()
        if raw:
            try:
                data = json.loads(raw.splitlines()[-1])
                usage = data.get("turn_usage") or {}
                context.n_input_tokens = int(usage.get("input_tokens", 0))
                context.n_cache_tokens = int(usage.get("cached_input_tokens", 0))
                context.n_output_tokens = int(usage.get("output_tokens", 0))
                context.metadata = {
                    "stop_reason": data.get("stop_reason"),
                    "steps": data.get("steps", 0),
                    "repl_calls": data.get("repl_calls", 0),
                    "rewinds": data.get("rewinds", 0),
                    "duration_ms": data.get("duration_ms", 0),
                    "repl_mode": repl_mode,
                    "tool_format": tool_format,
                    "reasoning_effort": effort,
                    "verbosity": verbosity,
                    "seffle_bin": str(bin_path),
                    "seffle_bin_sha256": bin_sha,
                }
            except Exception as e:
                context.metadata = {"seffle_parse_error": str(e), "seffle_bin_sha256": bin_sha}
