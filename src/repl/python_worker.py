import _thread
import ast
import io
import itertools
import json
import linecache
import os
import queue
import signal
import sys
import tempfile
import threading
import time
import traceback
import types
from typing import Any, Dict, List, Optional

# Ensure SIGINT raises KeyboardInterrupt cleanly for cooperative cell timeouts.
try:
    signal.signal(signal.SIGINT, signal.default_int_handler)
except Exception:
    pass

# Isolate stdlib imports first (launched with `python -I`), then add cwd for project imports.
_CWD = os.getcwd()
if _CWD not in sys.path:
    sys.path.insert(0, _CWD)

# Move RPC pipes onto private non-inheritable OS descriptors so user code, C extensions,
# os.system(), and subprocesses can NEVER corrupt control frames or steal RPC stdin.
_HAS_POSIX_FDS = os.name == "posix"
if _HAS_POSIX_FDS:
    _CTRL_IN_FD = os.dup(0)
    _CTRL_OUT_FD = os.dup(1)
    os.set_inheritable(_CTRL_IN_FD, False)
    os.set_inheritable(_CTRL_OUT_FD, False)
    _DEVNULL_FD = os.open(os.devnull, os.O_RDWR)
    # Keep fd 0, 1, 2 permanently pointed away from the RPC pipes between cells!
    os.dup2(_DEVNULL_FD, 0)
    os.dup2(_DEVNULL_FD, 1)
    os.dup2(_DEVNULL_FD, 2)
    os.close(_DEVNULL_FD)
    _CTRL_IN = os.fdopen(_CTRL_IN_FD, "r", encoding="utf-8", errors="replace", buffering=1)
    _CTRL_OUT = os.fdopen(_CTRL_OUT_FD, "w", encoding="utf-8", errors="replace", buffering=1)
    sys.stdin = open(os.devnull, "r", encoding="utf-8")
else:
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    _CTRL_IN = sys.stdin
    _CTRL_OUT = sys.stdout

_SEND_LOCK = threading.Lock()
_PENDING_LOCK = threading.Lock()
_PENDING_HOST: Dict[int, tuple] = {}
_CMD_QUEUE: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
_RPC_SEQ = 0
_MAX_CAPTURE_BYTES = 512 * 1024


def _safe_str(s: str) -> str:
    return s.encode("utf-8", errors="replace").decode("utf-8")


def _send(msg: Dict[str, Any]) -> None:
    payload = _safe_str(json.dumps(msg, ensure_ascii=False, default=str))
    with _SEND_LOCK:
        _CTRL_OUT.write(payload + "\n")
        _CTRL_OUT.flush()


def _rpc_reader_loop() -> None:
    try:
        while True:
            line = _CTRL_IN.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            mtype = msg.get("type")
            if mtype == "host_response":
                req_id = msg.get("id")
                with _PENDING_LOCK:
                    slot = _PENDING_HOST.pop(req_id, None)
                if slot is not None:
                    ev, box = slot
                    box["msg"] = msg
                    ev.set()
            elif mtype == "interrupt":
                _thread.interrupt_main()
            else:
                _CMD_QUEUE.put(msg)
    except Exception:
        pass
    finally:
        # Wake any waiting host callers if the host closes the RPC channel.
        with _PENDING_LOCK:
            for ev, box in _PENDING_HOST.values():
                box["msg"] = {"error": "Seffle host closed RPC channel"}
                ev.set()
            _PENDING_HOST.clear()
        _CMD_QUEUE.put(None)


def _host_call(method: str, params: Optional[Dict[str, Any]] = None) -> Any:
    global _RPC_SEQ
    ev = threading.Event()
    box: Dict[str, Any] = {}
    with _PENDING_LOCK:
        _RPC_SEQ += 1
        req_id = _RPC_SEQ
        _PENDING_HOST[req_id] = (ev, box)
    _send({
        "type": "host_call",
        "id": req_id,
        "method": method,
        "params": params or {},
    })
    ev.wait()
    msg = box.get("msg") or {}
    if msg.get("error"):
        raise RuntimeError(msg["error"])
    return msg.get("result")


# ---------- Thin Wrappers Over Canonical Rust HostBridge ----------


class CmdResult:
    def __init__(
        self,
        code: int,
        stdout: str,
        stderr: str,
        duration_ms: int,
        job_id: Optional[str] = None,
        completed: bool = True,
        log_path: Optional[str] = None,
        running: Optional[bool] = None,
    ):
        self.code = code
        self.stdout = stdout
        self.stderr = stderr
        self.duration_ms = duration_ms
        self.job_id = job_id
        self.completed = completed
        self.log_path = log_path
        self._running = (not completed) if running is None else bool(running)

    @property
    def running(self) -> bool:
        return self._running

    @property
    def ok(self) -> bool:
        return self.completed and self.code == 0

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __str__(self) -> str:
        return self.__repr__()

    def __repr__(self) -> str:
        if self.running:
            header = f"running job_id={self.job_id} ({self.duration_ms}ms; use wait(jobs={self.job_id!r}) or yield_until(jobs={self.job_id!r}))"
        elif not self.completed:
            header = f"killed/timed_out ({self.duration_ms}ms)"
        else:
            header = f"exit={self.code} ({self.duration_ms}ms)"
        parts = [header]
        out = self.stdout.strip()
        err = self.stderr.strip()
        if out:
            if len(out) > 4000:
                parts.append(out[:2500] + f"\n... [{len(out) - 3500} chars omitted; full in .stdout] ...\n" + out[-1000:])
            else:
                parts.append(out)
        if err:
            if len(err) > 2000:
                parts.append("[stderr]\n" + err[:1200] + f"\n... [{len(err) - 1800} chars omitted; full in .stderr] ...\n" + err[-600:])
            else:
                parts.append("[stderr]\n" + err)
        return "\n".join(parts)


class GrepResults(list):
    def __init__(self, items: List[Dict[str, Any]], truncated: bool = False, max_hits: int = 100):
        super().__init__(items)
        self.truncated = truncated
        self.max_hits = max_hits

    def __repr__(self) -> str:
        if not self:
            return "(no matches)"
        lines = [f"{h['file']}:{h['line']}: {h['text']}" for h in self]
        if self.truncated:
            lines.append(f"... [truncated at max_hits={self.max_hits}; pass a narrower path/glob or higher max_hits]")
        return "\n".join(lines)


def read(path: str, start: Optional[int] = None, end: Optional[int] = None, numbered: bool = False) -> str:
    return _host_call("fs.read", {"path": path, "start": start, "end": end, "numbered": bool(numbered)})


def write(path: str, content: str) -> str:
    return _host_call("fs.write", {"path": path, "content": content})


def edit(path: str, old: str, new: str, count: int = 1) -> str:
    return _host_call("fs.edit", {"path": path, "old": old, "new": new, "count": int(count)})


def apply_patch(patch_text: str) -> str:
    return _host_call("fs.apply_patch", {"patch": patch_text})


def glob(pattern: str = "**/*", path: str = ".", max_files: int = 2000) -> List[str]:
    return _host_call("fs.glob", {"pattern": pattern, "path": path, "max_files": int(max_files)})


def grep(
    pattern: str,
    path: str = ".",
    glob_filter: Optional[str] = None,
    context: int = 0,
    max_hits: int = 100,
    ignore_case: bool = False,
) -> GrepResults:
    res = _host_call(
        "fs.grep",
        {
            "pattern": pattern,
            "path": path,
            "glob_filter": glob_filter,
            "context": int(context),
            "max_hits": int(max_hits),
            "ignore_case": bool(ignore_case),
        },
    )
    return GrepResults(res.get("hits", []), truncated=bool(res.get("truncated")), max_hits=int(res.get("max_hits", max_hits)))


def run(
    cmd: str,
    timeout: float = 15.0,
    cwd: Optional[str] = None,
    pty: bool = False,
    check: bool = False,
    kill_on_timeout: bool = False,
) -> CmdResult:
    res = _host_call(
        "jobs.run",
        {
            "command": cmd,
            "timeout_ms": int(timeout * 1000),
            "cwd": cwd,
            "pty": bool(pty),
            "kill_on_timeout": bool(kill_on_timeout),
        },
    )
    if res.get("cancelled"):
        raise InterruptedError("command cancelled")
    completed = bool(res.get("completed"))
    running = res.get("running")
    code = res.get("exit_code")
    cr = CmdResult(
        code if code is not None else -1,
        res.get("stdout", ""),
        res.get("stderr", ""),
        int(res.get("elapsed_ms", 0)),
        job_id=res.get("job_id"),
        completed=completed,
        log_path=res.get("log_path"),
        running=running,
    )
    if check and completed and cr.code != 0:
        raise RuntimeError(f"command failed (code={cr.code}): {cr.stderr or cr.stdout}")
    return cr


def sh(
    cmd: str,
    cwd: Optional[str] = None,
    timeout: float = 30.0,
    check: bool = False,
    pty: bool = False,
    kill_on_timeout: bool = False,
) -> CmdResult:
    # Unified non-destructive semantics with `run()`: if the command outlives `timeout`,
    # return a live running `CmdResult(completed=False, job_id=...)` with output so far
    # instead of destroying the process and losing partial output.
    return run(cmd, timeout=timeout, cwd=cwd, pty=pty, check=check, kill_on_timeout=kill_on_timeout)


def _extract_ids(items: Any) -> List[str]:
    if items is None:
        return []
    if isinstance(items, str):
        return [items]
    if isinstance(items, CmdResult):
        return [items.job_id] if items.job_id else []
    if isinstance(items, dict):
        v = items.get("id") or items.get("job_id")
        return [v] if v else []
    out = []
    for x in items:
        if isinstance(x, CmdResult) and x.job_id:
            out.append(x.job_id)
        elif isinstance(x, dict):
            v = x.get("id") or x.get("job_id")
            if v:
                out.append(v)
        elif x is not None:
            out.append(str(x))
    return out


def wait(
    jobs: Any = None,
    agents: Any = None,
    mcp: Any = None,
    until: Optional[str] = None,
    wait_all: bool = False,
    timeout_ms: int = 30000,
) -> Dict[str, Any]:
    return _host_call(
        "wait.wait",
        {
            "job_ids": _extract_ids(jobs),
            "agent_ids": _extract_ids(agents),
            "mcp_ids": _extract_ids(mcp),
            "until_regex": until,
            "wait_all": bool(wait_all),
            "timeout_ms": int(timeout_ms),
        },
    )


def yield_until(
    jobs: Any = None,
    agents: Any = None,
    mcp: Any = None,
    until: Optional[str] = None,
    wait_all: bool = False,
    timeout_ms: int = 300000,
) -> Dict[str, Any]:
    return _host_call(
        "wait.yield_until",
        {
            "job_ids": _extract_ids(jobs),
            "agent_ids": _extract_ids(agents),
            "mcp_ids": _extract_ids(mcp),
            "until_regex": until,
            "wait_all": bool(wait_all),
            "timeout_ms": int(timeout_ms),
        },
    )


class _CtxApi:
    def stats(self) -> Dict[str, Any]:
        return _host_call("ctx.stats")

    def checkpoint(self, name: str, include_current: bool = True) -> Dict[str, Any]:
        return _host_call("ctx.checkpoint", {"name": name, "include_current": bool(include_current)})

    def rewind(self, target: Any, summary: str, keep_vars: Optional[List[str]] = None) -> Dict[str, Any]:
        return _host_call("ctx.rewind", {"target": target, "summary": summary, "keep_vars": keep_vars or []})

    def compact(self, summary: str, keep_vars: Optional[List[str]] = None) -> Dict[str, Any]:
        return _host_call("ctx.compact", {"summary": summary, "keep_vars": keep_vars or []})

    def vars(self) -> Dict[str, Any]:
        return _summarize_user_vars()

    def save_vars(self, names: Any) -> Dict[str, Any]:
        if isinstance(names, str):
            req = [names]
        else:
            req = [str(n) for n in (names or [])]
        payload: Dict[str, Any] = {}
        skipped: List[str] = []
        for k in req:
            if not k or k in _BUILTIN_NAMES or not k.isidentifier() or k.startswith("__"):
                skipped.append(f"{k} (invalid/builtin name)")
                continue
            if k not in _NS:
                skipped.append(f"{k} (not defined)")
                continue
            val = _NS[k]
            try:
                # Validate strict JSON compatibility without executing code or pickling.
                encoded = json.dumps(val, allow_nan=False)
                payload[k] = json.loads(encoded)
            except Exception as exc:
                skipped.append(f"{k} (not JSON-serializable: {type(val).__name__}: {exc})")
        res = _host_call("ctx.save_vars", {"vars": payload, "skipped": skipped})
        return res

    def saved_vars(self) -> Dict[str, Any]:
        return _host_call("ctx.saved_vars")


class _JobsApi:
    def spawn(self, command: str, cwd: Optional[str] = None, pty: bool = False) -> Dict[str, Any]:
        return _host_call("jobs.spawn", {"command": command, "cwd": cwd, "pty": bool(pty)})

    def wait(self, job_ids: Any, timeout_ms: int = 30000, until_regex: Optional[str] = None, wait_all: bool = False) -> Dict[str, Any]:
        return _host_call("jobs.wait", {"job_ids": _extract_ids(job_ids), "timeout_ms": timeout_ms, "until_regex": until_regex, "wait_all": wait_all})

    def yield_until(self, job_ids: Any, until_regex: Optional[str] = None, timeout_ms: int = 300000, wait_all: bool = False) -> Dict[str, Any]:
        return _host_call("jobs.yield_until", {"job_ids": _extract_ids(job_ids), "until_regex": until_regex, "timeout_ms": timeout_ms, "wait_all": wait_all})

    def tail(self, job_id: Any, lines: int = 50) -> Dict[str, Any]:
        return _host_call("jobs.tail", {"id": _extract_ids(job_id)[0], "lines": lines})

    def output(self, job_id: Any) -> Dict[str, Any]:
        return _host_call("jobs.output", {"id": _extract_ids(job_id)[0]})

    def list(self) -> List[Dict[str, Any]]:
        return _host_call("jobs.list")

    def kill(self, job_id: Any) -> Dict[str, Any]:
        return _host_call("jobs.kill", {"id": _extract_ids(job_id)[0]})


class _AgentsApi:
    def spawn(self, task: str, cwd: Optional[str] = None, model: Optional[str] = None, mode: Optional[str] = None, max_steps: int = 24, inherit_prefix: bool = False) -> Dict[str, Any]:
        return _host_call("agents.spawn", {"task": task, "cwd": cwd, "model": model, "mode": mode, "max_steps": max_steps, "inherit_prefix": bool(inherit_prefix)})

    def wait(self, agent_ids: Any, wait_all: bool = True, timeout_ms: int = 120000) -> Dict[str, Any]:
        return _host_call("agents.wait", {"agent_ids": _extract_ids(agent_ids), "timeout_ms": timeout_ms, "wait_all": bool(wait_all)})

    def yield_until(self, agent_ids: Any, wait_all: bool = True, timeout_ms: int = 300000) -> Dict[str, Any]:
        return _host_call("agents.yield_until", {"agent_ids": _extract_ids(agent_ids), "timeout_ms": timeout_ms, "wait_all": bool(wait_all)})

    def status(self, agent_id: Any) -> Dict[str, Any]:
        return _host_call("agents.status", {"id": _extract_ids(agent_id)[0]})

    def list(self) -> List[Dict[str, Any]]:
        return _host_call("agents.list")

    def cancel(self, agent_id: Any) -> Dict[str, Any]:
        return _host_call("agents.cancel", {"id": _extract_ids(agent_id)[0]})


class _McpServerProxy:
    def __init__(self, server_name: str):
        self._server = server_name

    def __getattr__(self, tool_name: str):
        def _invoke(**kwargs: Any) -> Any:
            return _host_call("mcp.call", {"server": self._server, "tool": tool_name, "arguments": kwargs})
        return _invoke


class _McpApi:
    def servers(self) -> List[Dict[str, Any]]:
        return _host_call("mcp.servers")

    def list(self, server: Optional[str] = None, query: Optional[str] = None) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {}
        if server is not None:
            params["server"] = server
        if query is not None:
            params["query"] = query
        return _host_call("mcp.list", params)

    def help(self, server: str, tool: Optional[str] = None, query: Optional[str] = None) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"server": server, "tool": tool}
        if query is not None:
            params["query"] = query
        return _host_call("mcp.help", params)

    def call(self, server: str, tool: str, /, **kwargs: Any) -> Any:
        return _host_call("mcp.call", {"server": server, "tool": tool, "arguments": kwargs})

    def spawn(self, server: str, tool: str, /, **kwargs: Any) -> str:
        res = _host_call("mcp.spawn", {"server": server, "tool": tool, "arguments": kwargs})
        return res["id"] if isinstance(res, dict) and "id" in res else str(res)

    def result(self, task_id: Any) -> Dict[str, Any]:
        ids = _extract_ids(task_id)
        return _host_call("mcp.result", {"id": ids[0] if ids else None})

    def cancel(self, task_id: Any) -> Dict[str, Any]:
        ids = _extract_ids(task_id)
        return _host_call("mcp.cancel", {"id": ids[0] if ids else None})

    def tasks(self) -> List[Dict[str, Any]]:
        return _host_call("mcp.tasks")

    def resources(self, server: Optional[str] = None) -> List[Dict[str, Any]]:
        return _host_call("mcp.resources", {"server": server} if server else {})

    def read_resource(self, server: str, uri: str) -> Any:
        return _host_call("mcp.read_resource", {"server": server, "uri": uri})

    def prompts(self, server: Optional[str] = None) -> List[Dict[str, Any]]:
        return _host_call("mcp.prompts", {"server": server} if server else {})

    def get_prompt(self, server: str, name: str, /, **kwargs: Any) -> Any:
        return _host_call("mcp.get_prompt", {"server": server, "name": name, "arguments": kwargs})

    def __getattr__(self, server_name: str) -> _McpServerProxy:
        return _McpServerProxy(server_name)


# ---------- Persistent REPL Namespace & Eval Loop ----------

_BUILTIN_NAMES = {
    "__builtins__", "__name__", "__doc__", "__package__", "__loader__", "__spec__",
    "read", "write", "edit", "apply_patch", "glob", "grep",
    "sh", "run", "wait", "yield_until", "CmdResult", "GrepResults", "ctx", "jobs", "agents", "mcp", "out", "_",
}
_OUT: Dict[int, Dict[str, Any]] = {}
_REPL_MOD: Optional[types.ModuleType] = None
_NS: Dict[str, Any] = {}


def _init_namespace() -> None:
    global _NS, _OUT, _REPL_MOD
    _OUT = {}
    # Register REPL namespace as a real module in `sys.modules` so user-defined classes pickle cleanly!
    _REPL_MOD = types.ModuleType("__seffle_repl__")
    sys.modules["__seffle_repl__"] = _REPL_MOD
    _NS = _REPL_MOD.__dict__
    _NS.update({
        "__name__": "__seffle_repl__",
        "read": read, "write": write, "edit": edit, "apply_patch": apply_patch,
        "glob": glob, "grep": grep, "sh": sh, "run": run,
        "wait": wait, "yield_until": yield_until,
        "CmdResult": CmdResult, "GrepResults": GrepResults,
        "ctx": _CtxApi(), "jobs": _JobsApi(), "agents": _AgentsApi(), "mcp": _McpApi(),
        "out": _OUT, "_": None,
    })


def _describe_value(val: Any) -> str:
    tname = type(val).__name__
    try:
        if isinstance(val, (str, bytes, list, dict, set, tuple)):
            return f"{tname}(len={len(val)})"
        if isinstance(val, (int, float, bool)) or val is None:
            return f"{tname}={val!r}"
        return tname
    except Exception:
        return tname


def _summarize_user_vars(keep_vars: Optional[List[str]] = None) -> Dict[str, Any]:
    user_vars = {k: _describe_value(v) for k, v in _NS.items() if k not in _BUILTIN_NAMES and not k.startswith("__")}
    pinned = {n: (_describe_value(_NS[n]) if n in _NS else "<not defined>") for n in (keep_vars or [])}
    return {"vars": user_vars, "pinned": pinned, "saved_out_cells": sorted(_OUT.keys())}


def _format_memory_manifest(keep_vars: Optional[List[str]] = None) -> str:
    info = _summarize_user_vars(keep_vars)
    lines = []
    if info["pinned"]:
        lines.append("- kept vars: " + ", ".join(f"{k}: {v}" for k, v in info["pinned"].items()))
    if info["vars"]:
        vlist = list(info["vars"].items())[:25]
        s = ", ".join(f"{k}: {v}" for k, v in vlist)
        if len(info["vars"]) > 25:
            s += f", ... (+{len(info['vars']) - 25} more)"
        lines.append(f"- live vars: {s}")
    else:
        lines.append("- live vars: (none)")
    cells = info["saved_out_cells"]
    if cells:
        lines.append(f"- saved turn outputs: out[{cells[0]}..{cells[-1]}] ({len(cells)} cells)")
    return "\n".join(lines)


def _needs_structural_summary(val: Any, depth: int = 0, budget: Optional[List[int]] = None) -> bool:
    if budget is None:
        budget = [24]
    budget[0] -= 1
    if budget[0] <= 0:
        return True
    t = type(val)
    if t is str:
        return len(val) > 240
    if t is bytes:
        return len(val) > 120
    if t in (list, tuple, set):
        n = len(val)
        if n > 12 or (depth >= 3 and n > 0):
            return True
        for item in itertools.islice(iter(val), 12):
            if _needs_structural_summary(item, depth + 1, budget):
                return True
        return False
    if t is dict:
        n = len(val)
        if n > 12 or (depth >= 3 and n > 0):
            return True
        for k, v in itertools.islice(val.items(), 12):
            if _needs_structural_summary(k, depth + 1, budget) or _needs_structural_summary(v, depth + 1, budget):
                return True
        return False
    return False


def _safe_repr(val: Any, max_len: int = 240) -> tuple:
    try:
        r = repr(val)
    except Exception as exc:
        return f"<unreprable {type(val).__name__}: {type(exc).__name__}>", True
    if len(r) > max_len:
        head = max(16, max_len - 40)
        return f"{r[:head]}...(len={len(r)})", True
    return r, False


def _summarize_expr(val: Any, depth: int, seen: set) -> tuple:
    t = type(val)
    if t is str:
        if len(val) > 120:
            return f"{val[:100]!r}...(len={len(val)})", True
        return repr(val), False
    if t is bytes:
        if len(val) > 80:
            return f"{val[:60]!r}...(len={len(val)})", True
        return repr(val), False
    if t not in (list, tuple, dict, set):
        return _safe_repr(val, max_len=240)

    obj_id = id(val)
    if obj_id in seen:
        return f"<circular {t.__name__}>", True
    seen.add(obj_id)
    try:
        n = len(val)
        if depth >= 3:
            if t is dict:
                sample_keys = [_safe_repr(k, max_len=60)[0] for k in itertools.islice(val.keys(), 4)]
                more = f", +{n - 4} more" if n > 4 else ""
                return f"dict(len={n}, keys=[{', '.join(sample_keys)}{more}])", n > 0
            return f"{t.__name__}(len={n})", n > 0

        truncated = False
        if t in (list, tuple):
            open_ch, close_ch = ("[", "]") if t is list else ("(", ")")
            head_limit = 4 if depth == 0 else 3
            parts: List[str] = []
            if n > head_limit + 1:
                truncated = True
                for i in range(head_limit):
                    s, tr = _summarize_expr(val[i], depth + 1, seen)
                    truncated = truncated or tr
                    parts.append(s)
                omitted = n - head_limit - 1
                parts.append(f"... (+{omitted} more)")
                last_s, tr = _summarize_expr(val[-1], depth + 1, seen)
                truncated = truncated or tr
                parts.append(last_s)
            else:
                for item in val:
                    s, tr = _summarize_expr(item, depth + 1, seen)
                    truncated = truncated or tr
                    parts.append(s)
            body = ", ".join(parts)
            if t is tuple and n == 1:
                body += ","
            prefix = f"{t.__name__}(len={n}) " if depth == 0 else ""
            return f"{prefix}{open_ch}{body}{close_ch}", truncated

        if t is dict:
            max_keys = 10 if depth == 0 else 6
            parts = []
            for k, v in itertools.islice(val.items(), max_keys):
                ks, trk = _summarize_expr(k, depth + 1, seen)
                vs, trv = _summarize_expr(v, depth + 1, seen)
                truncated = truncated or trk or trv
                parts.append(f"{ks}: {vs}")
            if n > max_keys:
                truncated = True
                parts.append(f"... (+{n - max_keys} more keys)")
            prefix = f"dict(len={n}) " if depth == 0 else ""
            return f"{prefix}{{{', '.join(parts)}}}", truncated

        # set
        if n == 0:
            return "set()", False
        max_items = 8 if depth == 0 else 4
        parts = []
        for item in itertools.islice(iter(val), max_items):
            s, tr = _summarize_expr(item, depth + 1, seen)
            truncated = truncated or tr
            parts.append(s)
        if n > max_items:
            truncated = True
            parts.append(f"... (+{n - max_items} more)")
        prefix = f"set(len={n}) " if depth == 0 else ""
        return f"{prefix}{{{', '.join(parts)}}}", truncated
    finally:
        seen.discard(obj_id)


def _format_expr_value(val: Any) -> str:
    if isinstance(val, str):
        return val if ("\n" in val or len(val) > 60) else repr(val)
    if type(val) in (list, tuple, dict, set) and _needs_structural_summary(val):
        summary, truncated = _summarize_expr(val, 0, set())
        if truncated:
            return f"{summary}\n[structural summary; full value preserved in `_`]"
        return summary
    return repr(val)


def _read_capped(f: Any) -> str:
    f.flush()
    f.seek(0)
    data = f.read(_MAX_CAPTURE_BYTES + 1)
    if isinstance(data, bytes):
        text = data[:_MAX_CAPTURE_BYTES].decode("utf-8", errors="replace")
        return text + ("\n... [capture capped at 512KB]" if len(data) > _MAX_CAPTURE_BYTES else "")
    return data[:_MAX_CAPTURE_BYTES] + ("\n... [capture capped at 512KB]" if len(data) > _MAX_CAPTURE_BYTES else "")


_WORKER_FILENAME = globals().get("__file__", "<string>")


def _format_cell_traceback(exc_type: Any, exc_val: Any, exc_tb: Any) -> str:
    if exc_type is not None and issubclass(exc_type, SyntaxError):
        return "".join(traceback.format_exception_only(exc_type, exc_val))
    # Strip outer worker frames (`_eval_cell`) so tracebacks show ONLY user cell lines!
    tb = exc_tb
    while tb is not None and tb.tb_frame.f_code.co_filename == _WORKER_FILENAME:
        tb = tb.tb_next
    return "".join(traceback.format_exception(exc_type, exc_val, tb))


def _eval_cell(cell_index: int, code: str) -> Dict[str, Any]:
    value_repr = None
    error_str = None
    t0 = time.monotonic()
    cell_file = f"<cell {cell_index}>"
    linecache.cache[cell_file] = (len(code), None, code.splitlines(True), cell_file)

    if _HAS_POSIX_FDS:
        cap_out = tempfile.TemporaryFile(mode="w+b")
        cap_err = tempfile.TemporaryFile(mode="w+b")
        saved_fd1, saved_fd2 = os.dup(1), os.dup(2)
        os.dup2(cap_out.fileno(), 1)
        os.dup2(cap_err.fileno(), 2)
        old_out, old_err = sys.stdout, sys.stderr
        wrap_out = io.TextIOWrapper(cap_out, encoding="utf-8", errors="replace", line_buffering=True)
        wrap_err = io.TextIOWrapper(cap_err, encoding="utf-8", errors="replace", line_buffering=True)
        sys.stdout, sys.stderr = wrap_out, wrap_err
    else:
        cap_out, cap_err = io.StringIO(), io.StringIO()
        old_out, old_err = sys.stdout, sys.stderr
        wrap_out = wrap_err = None
        sys.stdout, sys.stderr = cap_out, cap_err

    try:
        tree = ast.parse(code, cell_file, "exec")
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body.pop()
            if tree.body:
                exec(compile(tree, cell_file, "exec", dont_inherit=True), _NS, _NS)
            expr_mod = ast.Expression(last_expr.value)
            ast.fix_missing_locations(expr_mod)
            val = eval(compile(expr_mod, cell_file, "eval", dont_inherit=True), _NS, _NS)
            if val is not None:
                _NS["_"] = val
                value_repr = _safe_str(_format_expr_value(val))
        else:
            exec(compile(tree, cell_file, "exec", dont_inherit=True), _NS, _NS)
    except BaseException:
        et, ev, etb = sys.exc_info()
        error_str = _safe_str(_format_cell_traceback(et, ev, etb))
    finally:
        if _HAS_POSIX_FDS:
            for w in (wrap_out, wrap_err):
                try:
                    w.flush()
                except Exception:
                    pass
                try:
                    w.detach()
                except Exception:
                    pass
            sys.stdout, sys.stderr = old_out, old_err
            os.dup2(saved_fd1, 1); os.dup2(saved_fd2, 2)
            os.close(saved_fd1); os.close(saved_fd2)
            stdout_s = _safe_str(_read_capped(cap_out))
            stderr_s = _safe_str(_read_capped(cap_err))
            cap_out.close(); cap_err.close()
        else:
            sys.stdout, sys.stderr = old_out, old_err
            stdout_s = _safe_str(_read_capped(cap_out))
            stderr_s = _safe_str(_read_capped(cap_err))

    entry = {
        "cell_index": cell_index, "stdout": stdout_s, "stderr": stderr_s,
        "value": value_repr, "error": error_str,
        "duration_ms": int((time.monotonic() - t0) * 1000),
        "timed_out": False, "state_lost": False,
    }
    _OUT[cell_index] = entry
    return entry


def main() -> None:
    _init_namespace()
    reader = threading.Thread(target=_rpc_reader_loop, daemon=True)
    reader.start()
    _send({"type": "ready", "mode": "python", "cwd": os.getcwd()})
    while True:
        try:
            msg = _CMD_QUEUE.get()
        except KeyboardInterrupt:
            # Stray interrupt arriving right after a cell finished — ignore safely.
            continue
        if msg is None:
            break
        mtype = msg.get("type")
        if mtype == "eval":
            _send({"type": "eval_result", "result": _eval_cell(int(msg["cell_index"]), msg["code"])})
        elif mtype == "memory_manifest":
            _send({"type": "memory_manifest_result", "manifest": _format_memory_manifest(msg.get("keep_vars"))})
        elif mtype == "restore_vars":
            raw_vars = msg.get("vars") or {}
            restored: List[str] = []
            skipped: List[str] = []
            if isinstance(raw_vars, dict):
                for k, v in raw_vars.items():
                    ks = str(k)
                    if not ks or ks in _BUILTIN_NAMES or not ks.isidentifier() or ks.startswith("__"):
                        skipped.append(f"{ks} (invalid/builtin name)")
                        continue
                    _NS[ks] = v
                    restored.append(ks)
            restored.sort()
            skipped.sort()
            _send({"type": "restore_vars_result", "restored": restored, "skipped": skipped})
        elif mtype == "reset":
            _init_namespace()
            _send({"type": "reset_ok"})
        elif mtype == "shutdown":
            break


if __name__ == "__main__":
    main()
