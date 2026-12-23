use crate::config::{ReplMode, SeffleConfig};
use crate::wait::WakeResult;
use crate::workspace::WorkspaceFs;

/// Minimal, high-leverage system prompt. Stay out of the model's way; emphasize batching in code
/// and accurately describe only the helpers available in the active REPL mode.
pub fn build_instructions(
    config: &SeffleConfig,
    workspace: &WorkspaceFs,
    mcp_server_names: &[String],
) -> String {
    let mode_doc = match config.repl_mode {
        ReplMode::Python => "\
REPL Mode: persistent Python 3 (`repl` tool). Variables, imports, and `out[cell_idx]` persist across turns and context rewinds.
```python
# Pre-imported REPL SDK (.pyi)
class CmdResult:
    code: int; stdout: str; stderr: str; duration_ms: int
    job_id: str | None; completed: bool; running: bool; ok: bool; log_path: str | None
class GrepHit(TypedDict): file: str; line: int; text: str

def read(path: str, start: int | None = None, end: int | None = None, numbered: bool = False) -> str: ...
def write(path: str, content: str) -> str: ...
def edit(path: str, old: str, new: str, count: int = 1) -> str: ...
def apply_patch(patch_text: str) -> str: ...  # *** Begin Patch / Update|Add|Delete File / *** End Patch
def grep(pattern: str, path: str = '.', glob_filter: str | None = None, context: int = 0, max_hits: int = 100) -> list[GrepHit]: ...
def glob(pattern: str = '**/*', path: str = '.') -> list[str]: ...
def run(cmd: str, timeout: float = 15, cwd: str | None = None, pty: bool = False, check: bool = False) -> CmdResult: ...  # alias: sh()
def wait(jobs=None, agents=None, until: str | None = None, wait_all: bool = False, timeout_ms: int = 30000) -> dict: ...
def yield_until(jobs=None, agents=None, until: str | None = None, wait_all: bool = False, timeout_ms: int = 300000) -> dict: ...
# jobs.{spawn,tail,output,list,kill} | agents.{spawn(task, cwd=None, model=None, mode=None, max_steps=24, inherit_prefix=False),status,list,cancel}
# ctx.{stats(), checkpoint(name, include_current=True), rewind(target, summary, keep_vars=[]), compact(summary, keep_vars=[])}
```",
        ReplMode::Js => "\
REPL Mode: persistent Node.js (`repl` tool; top-level `await`, `require`, `process`, and concurrent `Promise.all`/`Promise.race` supported; global variables and `out[cell_idx]` persist across turns).
Helpers in scope: `await read`, `await write`, `await edit`, `await apply_patch`, `await grep`, `await glob`, `await run` (`sh`), `await wait({jobs, agents, until, wait_all, timeout_ms})`, `await yield_until({...})`, `await ctx.{stats,checkpoint,rewind,compact}`, `await jobs.{spawn,tail,output,list,kill}`, `await agents.{spawn,status,list,cancel}`, `await mcp.{servers,list,help,call}` / `await mcp.<server>.<tool>(args)`.",
        ReplMode::Bash => "\
REPL Mode: persistent Bash shell (`repl` tool). Working directory, shell variables, and functions persist across turns; raw cell outputs are saved in `$SEFFLE_OUT/<cell>.txt`.
Built-in bridged helpers: `apply_patch <<'EOF' ... EOF`, `ctx_stats`, `ctx_checkpoint <name>`, `ctx_rewind <target> <summary>`, `ctx_compact <summary>`, `job_spawn <cmd>`, `job_wait <id> [regex]`, `job_yield <id> [regex]`, `agent_spawn <task>`, `agent_fork <task>`, `agent_wait <id>`, `agent_yield <id>`, `wait_any '<json>'`, `yield_any '<json>'`, `mcp_list`, `mcp_call <server> <tool> [json]`.",
    };

    let env_line = match &workspace.detected_env().label {
        Some(lbl) => format!("\nProject env (active in `run`/`sh`/`jobs`): {lbl}"),
        None => String::new(),
    };
    let sandbox_line = if config.sandbox_mode.is_confined() {
        format!("\nSandbox: {} (OS-enforced)", config.sandbox_mode.as_str())
    } else {
        String::new()
    };

    let project_doc = load_project_instructions(&config.cwd);

    let mcp_doc = if mcp_server_names.is_empty() {
        String::new()
    } else {
        match config.repl_mode {
            ReplMode::Python => format!(
                "\n- MCP servers (lazy-connected on first call): {} — use `mcp.list()`, `mcp.help(server, tool=None)`, `mcp.<server>.<tool>(**kwargs)`, `mcp.resources()`, `mcp.read_resource(server, uri)`, `mcp.prompts()`, `mcp.get_prompt(server, name, **kwargs)`.",
                mcp_server_names.join(", ")
            ),
            ReplMode::Js => format!(
                "\n- MCP servers (lazy-connected on first call): {} — use `await mcp.list()`, `await mcp.help(server, tool)`, `await mcp.<server>.<tool>(args)`, `await mcp.resources()`, `await mcp.read_resource(server, uri)`.",
                mcp_server_names.join(", ")
            ),
            ReplMode::Bash => format!(
                "\n- MCP servers (lazy-connected on first call): {} — use `mcp_list` and `mcp_call <server> <tool> '<json>'`.",
                mcp_server_names.join(", ")
            ),
        }
    };

    format!(
        "You are operating inside Seffle, a minimal stateful-REPL agent harness.\n\
         Workspace: {}{env_line}{sandbox_line}\n\
         {mode_doc}{mcp_doc}\n\n\
         Work efficiently:\n\
         1. Batch related searches, file reads, edits, and verification into a single REPL call whenever practical; filter verbose output in code and print only the signal you need.\n\
         2. Keep commands non-interactive or pass `pty=True` when a tool requires a TTY; for long builds/servers prefer `run(...)` or `jobs.spawn` + `yield_until(...)` rather than polling.\n\
         3. For independent parallel research or multi-module changes, you may spawn parallel sub-agents via `agents.spawn` + `wait(...)` / `yield_until(...)`.\n\
         4. Only verify what you actually changed and answer concisely once done.{project_doc}",
        config.cwd.display()
    )
}

fn load_project_instructions(cwd: &std::path::Path) -> String {
    const MAX_PROJECT_DOC_CHARS: usize = 8_000;
    for name in ["AGENTS.md", "CLAUDE.md"] {
        let p = cwd.join(name);
        if let Ok(raw) = std::fs::read_to_string(&p) {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let body = if trimmed.len() > MAX_PROJECT_DOC_CHARS {
                let mut end = MAX_PROJECT_DOC_CHARS;
                while end > 0 && !trimmed.is_char_boundary(end) {
                    end -= 1;
                }
                format!("{}\n... [{name} truncated at {MAX_PROJECT_DOC_CHARS} chars]", &trimmed[..end])
            } else {
                trimmed.to_string()
            };
            return format!("\n\nProject instructions ({name}):\n{body}");
        }
    }
    String::new()
}

pub fn format_wake_event(res: &WakeResult, max_chars: usize) -> String {
    let cap = max_chars.max(1024);
    let item_count = (res.jobs.len() + res.agents.len()).max(1);
    let per_item_cap = (cap / item_count).max(512);

    let mut s = format!(
        "[seffle:wake_event triggered_by={} timed_out={} elapsed_ms={}]",
        res.triggered_by, res.timed_out, res.elapsed_ms
    );
    if let Some(job) = &res.matched_job {
        s.push_str(&format!("\njob: {job}"));
    }
    if let Some(line) = &res.matched_line {
        s.push_str(&format!("\nmatched_line: {}", cap_str(line, 512)));
    }
    for j in &res.jobs {
        let excerpt = cap_tail(&j.recent_output, per_item_cap, &format!("... [truncated; use jobs.output({:?}) for full log]\n", j.id));
        s.push_str(&format!("\n--- {} ({:?}) ---\n{}", j.id, j.status, excerpt));
    }
    for a in &res.agents {
        let excerpt = cap_str_with_note(
            &a.assistant_text,
            per_item_cap,
            &format!("\n... [truncated; use agents.status({:?}) for full text]", a.id),
        );
        s.push_str(&format!(
            "\n--- {} ({:?}, {} steps) ---\n{}",
            a.id, a.status, a.steps, excerpt
        ));
    }
    cap_str_with_note(&s, cap, "\n... [wake_event truncated]")
}

fn cap_str(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn cap_str_with_note(s: &str, max_bytes: usize, note: &str) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    format!("{}{note}", cap_str(s, max_bytes))
}

fn cap_tail(s: &str, max_bytes: usize, prefix_note: &str) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut start = s.len().saturating_sub(max_bytes);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    format!("{prefix_note}{}", &s[start..])
}

pub fn truncate_label(s: &str, max: usize) -> String {
    let first_line = s.lines().next().unwrap_or("");
    if first_line.len() <= max {
        first_line.to_string()
    } else {
        let mut end = max;
        while end > 0 && !first_line.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &first_line[..end])
    }
}
