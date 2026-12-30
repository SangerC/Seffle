use crate::config::{PromptProfile, ReplMode, SeffleConfig, home_dir};
use crate::wait::WakeResult;
use crate::workspace::WorkspaceFs;
use anyhow::{Result, bail};
use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillInfo {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
}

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
# grep() returns list[dict] (each {'file': str, 'line': int, 'text': str}) with .truncated & .max_hits

def read(path: str, start: int | None = None, end: int | None = None, numbered: bool = False) -> str: ...
def write(path: str, content: str) -> str: ...
def edit(path: str, old: str, new: str, count: int = 1) -> str: ...
def apply_patch(patch_text: str) -> str: ...  # *** Begin Patch / Update|Add|Delete File / *** End Patch
def grep(pattern: str, path: str = '.', glob_filter: str | None = None, context: int = 0, max_hits: int = 100, ignore_case: bool = False) -> list[dict]: ...
def glob(pattern: str = '**/*', path: str = '.', max_files: int = 2000) -> list[str]: ...
def run(cmd: str, timeout: float = 15.0, cwd: str | None = None, pty: bool = False, check: bool = False, kill_on_timeout: bool = False) -> CmdResult: ...
def sh(cmd: str, cwd: str | None = None, timeout: float = 30.0, check: bool = False, pty: bool = False, kill_on_timeout: bool = False) -> CmdResult: ...
def wait(jobs=None, agents=None, mcp=None, until: str | None = None, wait_all: bool = False, timeout_ms: int = 30000) -> dict: ...
def yield_until(jobs=None, agents=None, mcp=None, until: str | None = None, wait_all: bool = False, timeout_ms: int = 300000) -> dict: ...
# jobs.{spawn(command, cwd=None, pty=False), wait, tail, output, list, kill}
# agents.{spawn(task, cwd=None, model=None, mode=None, max_steps=24, inherit_prefix=False), wait, status, list, cancel}
# ctx.{stats(), vars(), save_vars(names), saved_vars(), checkpoint(name, include_current=True), rewind(target, summary, keep_vars=None), compact(summary, keep_vars=None)}
```",
        ReplMode::Js => "\
REPL Mode: persistent Node.js (`repl` tool; top-level `await`, `require`, `process`, and concurrent `Promise.all`/`Promise.race` supported; global variables and `out[cell_idx]` persist across turns).
Helpers in scope: `await read`, `await write`, `await edit`, `await apply_patch`, `await grep`, `await glob`, `await run` (`sh`), `await wait({jobs, agents, mcp, until, wait_all, timeout_ms})`, `await yield_until({...})`, `await ctx.{stats,checkpoint,rewind,compact}`, `await jobs.{spawn,wait,tail,output,list,kill}`, `await agents.{spawn,wait,status,list,cancel}`, `await mcp.{servers,list,help,call,spawn,result,cancel,tasks}` / `await mcp.<server>.<tool>(args)`.",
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

    let explicit_root = config.instruction_root.as_deref();
    let project_doc = load_project_instructions(&config.cwd, explicit_root);
    let skills_doc = format_skills_section(
        &discover_skills_opts(&config.cwd, explicit_root),
        config.repl_mode,
    );

    let mcp_doc = if mcp_server_names.is_empty() {
        String::new()
    } else {
        match config.repl_mode {
            ReplMode::Python => format!(
                "\n- MCP servers (lazy-connected on first call): {} — use `mcp.list(server, query=None)`, `mcp.help(server, tool=None, query=None)`, `mcp.<server>.<tool>(**kwargs)`, `mcp.spawn/result/cancel`, `mcp.resources(server)`, `mcp.read_resource(server, uri)`, `mcp.prompts(server)`, `mcp.get_prompt(server, name, **kwargs)`.",
                mcp_server_names.join(", ")
            ),
            ReplMode::Js => format!(
                "\n- MCP servers (lazy-connected on first call): {} — use `await mcp.list(server, query)`, `await mcp.help(server, tool, query)`, `await mcp.<server>.<tool>(args)`, `await mcp.spawn/result/cancel`, `await mcp.resources(server)`, `await mcp.read_resource(server, uri)`.",
                mcp_server_names.join(", ")
            ),
            ReplMode::Bash => format!(
                "\n- MCP servers (lazy-connected on first call): {} — use `mcp_list [server] [query]`, `mcp_help <server> [tool]`, `mcp_call <server> <tool> '<json>'`, `mcp_spawn/result/cancel`.",
                mcp_server_names.join(", ")
            ),
        }
    };

    let workflow_tips = match config.repl_mode {
        ReplMode::Python => "\
1. Batch related searches, file reads, edits, and verification into a single REPL call whenever practical; filter verbose output in code and print only the signal you need.\n\
2. Keep commands non-interactive or pass `pty=True` when a tool requires a TTY; for long builds/servers prefer `run(...)` or `jobs.spawn` + `yield_until(...)` rather than polling.\n\
3. For independent parallel research or multi-module changes, you may spawn parallel sub-agents via `agents.spawn` + `wait(...)` / `yield_until(...)`.\n\
4. Only verify what you actually changed and answer concisely once done.",
        ReplMode::Js => "\
1. Batch related searches, file reads, edits, and verification into a single REPL call whenever practical; filter verbose output in code and print only the signal you need.\n\
2. Keep commands non-interactive or pass `{ pty: true }` when a tool requires a TTY; for long builds/servers prefer `await run(...)` or `await jobs.spawn(...)` + `await yield_until(...)` rather than polling.\n\
3. For independent parallel research or multi-module changes, you may spawn parallel sub-agents via `await agents.spawn(...)` + `await wait(...)` / `await yield_until(...)`.\n\
4. Only verify what you actually changed and answer concisely once done.",
        ReplMode::Bash => "\
1. Batch related searches, file reads, edits, and verification into a single REPL call whenever practical; filter verbose output in shell pipelines and print only the signal you need.\n\
2. Keep commands non-interactive; for long builds/servers prefer `job_spawn` + `job_yield` / `yield_any` rather than polling loops.\n\
3. For independent parallel research or multi-module changes, you may spawn parallel sub-agents via `agent_spawn` / `agent_fork` + `agent_wait` / `agent_yield`.\n\
4. Only verify what you actually changed and answer concisely once done.",
    };

    let grouped_reads_doc = match (config.prompt_profile, config.repl_mode) {
        (PromptProfile::GroupedReads, ReplMode::Python) => {
            "\n\nGrouped-reads guidance (advisory):\n\
             Use your stateful Python REPL to group independent reads into a single cell. Keep raw diff and source in Python variables, then print only the relevant ranges with line numbers. Reuse those variables instead of reprinting files. Aim for 5–7 inspection rounds. Take more if needed to verify an issue. Preserve the same review coverage and output format."
        }
        (PromptProfile::GroupedReads, ReplMode::Js) => {
            "\n\nGrouped-reads guidance (advisory):\n\
             Use your stateful Node.js REPL to group independent reads into a single cell (e.g. `Promise.all`). Keep raw diff and source in variables, then print only the relevant ranges with line numbers. Reuse those variables instead of reprinting files. Aim for 5–7 inspection rounds. Take more if needed to verify an issue. Preserve the same review coverage and output format."
        }
        (PromptProfile::GroupedReads, ReplMode::Bash) => {
            "\n\nGrouped-reads guidance (advisory):\n\
             Group independent reads into a single shell cell and slice only the relevant ranges with line numbers instead of reprinting whole files. Aim for 5–7 inspection rounds, taking more if needed to verify an issue."
        }
        (PromptProfile::Default, _) => "",
    };

    format!(
        "You are operating inside Seffle, a minimal stateful-REPL agent harness.\n\
         Workspace: {}{env_line}{sandbox_line}\n\
         {mode_doc}{mcp_doc}\n\n\
         Work efficiently:\n\
         {workflow_tips}{grouped_reads_doc}{skills_doc}{project_doc}",
        config.cwd.display()
    )
}

/// Normalize a path to a canonical absolute path (handling relative paths cleanly).
fn canonical_abs(p: &Path) -> PathBuf {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(p)
    };
    std::fs::canonicalize(&abs).unwrap_or(abs)
}

/// Resolve and validate the instruction/skill root for `cwd`.
///
/// - When `explicit_root` is `Some(root)`: canonicalizes `root`, verifies it is a directory and
///   an ancestor of (or equal to) `cwd`, and returns it (failing if outside `cwd`'s ancestor chain).
/// - When `explicit_root` is `None`: returns the nearest ancestor containing `.git` (normal repo
///   directory OR Git worktree `.git` file), or `cwd` itself if outside any Git repository.
pub fn resolve_instruction_root(cwd: &Path, explicit_root: Option<&Path>) -> Result<PathBuf> {
    let cwd_canon = canonical_abs(cwd);
    if let Some(root) = explicit_root {
        let root_abs = if root.is_absolute() {
            root.to_path_buf()
        } else {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(root)
        };
        let root_canon = std::fs::canonicalize(&root_abs).map_err(|e| {
            anyhow::anyhow!(
                "invalid --instruction-root '{}': {e}",
                root.display()
            )
        })?;
        if !root_canon.is_dir() {
            bail!(
                "invalid --instruction-root '{}': not a directory",
                root_canon.display()
            );
        }
        if !cwd_canon.starts_with(&root_canon) {
            bail!(
                "invalid --instruction-root '{}': must be an ancestor of workspace '{}'",
                root_canon.display(),
                cwd_canon.display()
            );
        }
        return Ok(root_canon);
    }

    for anc in cwd_canon.ancestors() {
        if anc.join(".git").exists() {
            return Ok(anc.to_path_buf());
        }
    }
    Ok(cwd_canon)
}

/// Return `(effective_root, [effective_root, ..., cwd_canon])` outermost → innermost.
fn project_dir_chain(cwd: &Path, explicit_root: Option<&Path>) -> (PathBuf, Vec<PathBuf>) {
    let cwd_canon = canonical_abs(cwd);
    let root = resolve_instruction_root(&cwd_canon, explicit_root)
        .unwrap_or_else(|_| cwd_canon.clone());
    let mut chain = Vec::new();
    for anc in cwd_canon.ancestors() {
        chain.push(anc.to_path_buf());
        if anc == root {
            break;
        }
    }
    chain.reverse();
    (root, chain)
}

/// Read at most `max_bytes` from a file (prevents OOM/hangs on huge or special files).
fn read_bounded_utf8(path: &Path, max_bytes: usize) -> Option<(String, bool)> {
    let f = std::fs::File::open(path).ok()?;
    let mut buf = Vec::with_capacity(max_bytes.min(8192) + 1);
    f.take((max_bytes + 1) as u64).read_to_end(&mut buf).ok()?;
    let truncated = buf.len() > max_bytes;
    if truncated {
        buf.truncate(max_bytes);
    }
    let s = String::from_utf8_lossy(&buf).into_owned();
    Some((s, truncated))
}

#[derive(Debug, Clone)]
struct LoadedInstructionFile {
    path: PathBuf,
    body: String,
    truncated_at_read: bool,
}

/// Discover instruction files (`AGENTS.override.md`, `AGENTS.md`, `CLAUDE.md`) from user home
/// (`~/.seffle`, `~/.codex`, `~/.claude`) and hierarchically from the instruction/repo root down to `cwd`.
pub fn discover_instruction_files(cwd: &Path) -> Vec<PathBuf> {
    discover_instruction_files_opts(cwd, None)
}

pub fn discover_instruction_files_opts(cwd: &Path, explicit_root: Option<&Path>) -> Vec<PathBuf> {
    let home = home_dir();
    discover_instruction_files_in(cwd, explicit_root, home.as_deref())
        .into_iter()
        .map(|f| f.path)
        .collect()
}

fn discover_instruction_files_in(
    cwd: &Path,
    explicit_root: Option<&Path>,
    home: Option<&Path>,
) -> Vec<LoadedInstructionFile> {
    const MAX_READ_BYTES: usize = 16_384;

    let mut found = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    let mut try_push = |p: PathBuf, boundary: Option<&Path>| -> bool {
        let Ok(canon) = std::fs::canonicalize(&p) else {
            return false;
        };
        if !canon.is_file() {
            return false;
        }
        // Reject repo-controlled symlinks escaping the authorized discovery root (prevents
        // untrusted repos from exfiltrating ~/.codex/auth.json or ~/.aws/credentials!).
        if let Some(root) = boundary {
            if !canon.starts_with(root) {
                return false;
            }
        }
        let Some((raw, truncated_at_read)) = read_bounded_utf8(&canon, MAX_READ_BYTES) else {
            return false;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return false;
        }
        if seen.insert(canon) {
            found.push(LoadedInstructionFile {
                path: p,
                body: trimmed.to_string(),
                truncated_at_read,
            });
        }
        true
    };

    // 1. User-global instructions (first non-empty match wins)
    if let Some(h) = home {
        let user_candidates = [
            h.join(".seffle").join("AGENTS.override.md"),
            h.join(".seffle").join("AGENTS.md"),
            h.join(".codex").join("AGENTS.override.md"),
            h.join(".codex").join("AGENTS.md"),
            h.join(".claude").join("CLAUDE.md"),
        ];
        for cand in user_candidates {
            if try_push(cand, None) {
                break;
            }
        }
    }

    // 2. Hierarchical root -> cwd instructions (at most one file per directory, confined to root)
    let (effective_root, chain) = project_dir_chain(cwd, explicit_root);
    for dir in chain {
        for name in ["AGENTS.override.md", "AGENTS.md", "CLAUDE.md"] {
            if try_push(dir.join(name), Some(&effective_root)) {
                break;
            }
        }
    }

    found
}

fn load_project_instructions(cwd: &Path, explicit_root: Option<&Path>) -> String {
    let home = home_dir();
    format_project_instructions_in(cwd, explicit_root, home.as_deref())
}

fn format_project_instructions_in(
    cwd: &Path,
    explicit_root: Option<&Path>,
    home: Option<&Path>,
) -> String {
    const MAX_PER_FILE_BYTES: usize = 8_000;
    const MAX_TOTAL_BYTES: usize = 16_000;

    let files = discover_instruction_files_in(cwd, explicit_root, home);
    if files.is_empty() {
        return String::new();
    }

    // Allocate the total budget INNERMOST-FIRST so the most specific `AGENTS.md` (closest to `cwd`)
    // is never dropped by large global/root files, while still rendering outermost -> innermost!
    let mut remaining = MAX_TOTAL_BYTES;
    let mut rendered: Vec<Option<String>> = vec![None; files.len()];
    let mut omitted_outer: Vec<String> = Vec::new();
    let cwd_canon = canonical_abs(cwd);

    for (idx, file) in files.iter().enumerate().rev() {
        let label = file
            .path
            .strip_prefix(&cwd_canon)
            .or_else(|_| file.path.strip_prefix(cwd))
            .map(|rel| rel.display().to_string())
            .unwrap_or_else(|_| file.path.display().to_string());
        if remaining == 0 {
            omitted_outer.push(label);
            continue;
        }
        let cap = MAX_PER_FILE_BYTES.min(remaining);
        let body = if file.body.len() > cap || file.truncated_at_read {
            let slice = cap_str(&file.body, cap);
            remaining = remaining.saturating_sub(slice.len());
            format!("{slice}\n... [truncated at {cap} bytes]")
        } else {
            remaining = remaining.saturating_sub(file.body.len());
            file.body.clone()
        };
        rendered[idx] = Some(format!("\n\nProject instructions ({label}):\n{body}"));
    }

    let mut out = String::new();
    if !omitted_outer.is_empty() {
        omitted_outer.reverse();
        out.push_str(&format!(
            "\n\n[Note: outer instruction file(s) omitted for prompt budget: {}]",
            omitted_outer.join(", ")
        ));
    }
    for part in rendered.into_iter().flatten() {
        out.push_str(&part);
    }
    out
}

/// Discover Agent Skills (`SKILL.md`) across user-global and project-local directories.
/// Precedence (highest wins on duplicate skill name):
/// project `.seffle/skills` > `.agents/skills` > `.codex/skills` > `.claude/skills` (innermost dir wins)
/// > user `~/.seffle/skills` > `~/.agents/skills` > `~/.codex/skills` > `~/.claude/skills`.
/// Returned list is deterministically sorted by skill name for KV-cache prefix stability.
pub fn discover_skills(cwd: &Path) -> Vec<SkillInfo> {
    discover_skills_opts(cwd, None)
}

pub fn discover_skills_opts(cwd: &Path, explicit_root: Option<&Path>) -> Vec<SkillInfo> {
    let home = home_dir();
    discover_skills_in(cwd, explicit_root, home.as_deref())
}

fn discover_skills_in(
    cwd: &Path,
    explicit_root: Option<&Path>,
    home: Option<&Path>,
) -> Vec<SkillInfo> {
    const MAX_SKILLS: usize = 64;
    const MAX_SKILL_READ_BYTES: usize = 32_768;

    // (root_dir, confinement_boundary_if_project_scoped, is_project_scoped)
    // Ordered lowest -> highest precedence so later entries override earlier ones by name.
    let mut roots: Vec<(PathBuf, Option<PathBuf>, bool)> = Vec::new();
    if let Some(h) = home {
        roots.push((h.join(".claude").join("skills"), None, false));
        roots.push((h.join(".codex").join("skills"), None, false));
        roots.push((h.join(".agents").join("skills"), None, false));
        roots.push((h.join(".seffle").join("skills"), None, false));
    }
    let (effective_root, chain) = project_dir_chain(cwd, explicit_root);
    for dir in chain {
        roots.push((
            dir.join(".claude").join("skills"),
            Some(effective_root.clone()),
            true,
        ));
        roots.push((
            dir.join(".codex").join("skills"),
            Some(effective_root.clone()),
            true,
        ));
        roots.push((
            dir.join(".agents").join("skills"),
            Some(effective_root.clone()),
            true,
        ));
        roots.push((
            dir.join(".seffle").join("skills"),
            Some(effective_root.clone()),
            true,
        ));
    }

    let mut by_key: BTreeMap<String, (bool, SkillInfo)> = BTreeMap::new();

    for (root, boundary, is_project) in roots {
        if !root.is_dir() {
            continue;
        }
        // Per-root visited set prevents symlink cycles without breaking precedence across roots!
        let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
        let mut skill_files = Vec::new();
        collect_skill_files(
            &root,
            boundary.as_deref(),
            0,
            &mut visited_dirs,
            &mut skill_files,
        );
        skill_files.sort();
        for path in skill_files {
            let Ok(canon) = std::fs::canonicalize(&path) else {
                continue;
            };
            if let Some(b) = boundary.as_deref() {
                if !canon.starts_with(b) {
                    continue;
                }
            }
            let Some((raw, _)) = read_bounded_utf8(&canon, MAX_SKILL_READ_BYTES) else {
                continue;
            };
            let fallback_name = path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("skill");
            let (name, description) = parse_skill_frontmatter(&raw, fallback_name);
            let key = name.to_ascii_lowercase();
            by_key.insert(
                key,
                (
                    is_project,
                    SkillInfo {
                        name,
                        description,
                        path: canon,
                    },
                ),
            );
        }
    }

    // Prioritize project-local skills ahead of user-global skills if total exceeds MAX_SKILLS,
    // then sort the kept set deterministically by name for KV-cache prefix stability!
    let mut project_skills: Vec<SkillInfo> = Vec::new();
    let mut global_skills: Vec<SkillInfo> = Vec::new();
    for (_, (is_project, info)) in by_key {
        if is_project {
            project_skills.push(info);
        } else {
            global_skills.push(info);
        }
    }
    let mut kept: Vec<SkillInfo> = project_skills
        .into_iter()
        .chain(global_skills)
        .take(MAX_SKILLS)
        .collect();
    kept.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    kept
}

fn collect_skill_files(
    dir: &Path,
    boundary: Option<&Path>,
    depth: usize,
    visited: &mut HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    const MAX_DEPTH: usize = 3;
    const MAX_FILES_PER_ROOT: usize = 128;
    if depth > MAX_DEPTH || out.len() >= MAX_FILES_PER_ROOT {
        return;
    }
    let Ok(canon) = std::fs::canonicalize(dir) else {
        return;
    };
    if let Some(b) = boundary {
        if !canon.starts_with(b) {
            return;
        }
    }
    if !visited.insert(canon) {
        return;
    }
    let skill_md = dir.join("SKILL.md");
    if skill_md.is_file() {
        out.push(skill_md);
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        // Skip hidden/internal subdirs (`.git`, `.system`, etc.) and build caches.
        if name.starts_with('.') || matches!(name, "node_modules" | "target" | "__pycache__") {
            continue;
        }
        subdirs.push(p);
    }
    subdirs.sort();
    for sub in subdirs {
        collect_skill_files(&sub, boundary, depth + 1, visited, out);
        if out.len() >= MAX_FILES_PER_ROOT {
            break;
        }
    }
}

fn parse_skill_frontmatter(raw: &str, fallback_name: &str) -> (String, String) {
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let stripped_bom = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let normalized = stripped_bom.replace("\r\n", "\n");
    let all_lines: Vec<&str> = normalized.lines().collect();

    let mut body_start = 0usize;
    if all_lines.first().map(|l| l.trim()) == Some("---") {
        // Find closing `---` on its own line (ignores `---` inside indented block scalars!).
        if let Some(rel_end) = all_lines[1..]
            .iter()
            .position(|l| l.trim() == "---" || l.trim() == "...")
        {
            let end_idx = 1 + rel_end;
            let fm_lines = &all_lines[1..end_idx];
            body_start = end_idx + 1;

            let mut i = 0;
            while i < fm_lines.len() {
                let line = fm_lines[i];
                if line.starts_with(' ') || line.starts_with('\t') || line.trim().is_empty() {
                    i += 1;
                    continue;
                }
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim();
                    let val_raw = v.trim();
                    if matches!(key, "name" | "description") {
                        let parsed = if is_yaml_block_header(val_raw) || val_raw.is_empty() {
                            // Block scalar (`>`, `|`, `>-`, `|-`, `>+`, `|+`, `>2`) OR indented
                            // multiline plain scalar starting on the next line.
                            let mut parts = Vec::new();
                            i += 1;
                            while i < fm_lines.len()
                                && (fm_lines[i].starts_with(' ')
                                    || fm_lines[i].starts_with('\t')
                                    || fm_lines[i].trim().is_empty())
                            {
                                let t = fm_lines[i].trim();
                                if !t.is_empty() {
                                    parts.push(t.to_string());
                                }
                                i += 1;
                            }
                            parts.join(" ")
                        } else {
                            let first = parse_yaml_inline_scalar(val_raw);
                            let mut parts = Vec::new();
                            if !first.is_empty() {
                                parts.push(first);
                            }
                            i += 1;
                            // Absorb indented continuation lines for plain/multiline scalars.
                            while i < fm_lines.len()
                                && (fm_lines[i].starts_with(' ') || fm_lines[i].starts_with('\t'))
                            {
                                let t = fm_lines[i].trim();
                                if !t.is_empty() {
                                    parts.push(parse_yaml_inline_scalar(t));
                                }
                                i += 1;
                            }
                            parts.join(" ")
                        };
                        if !parsed.is_empty() {
                            if key == "name" {
                                name = Some(parsed);
                            } else {
                                description = Some(parsed);
                            }
                        }
                        continue;
                    }
                }
                i += 1;
            }
        }
    }

    let raw_name = name.unwrap_or_else(|| fallback_name.to_string());
    let clean_name: String = raw_name
        .replace('`', "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("-");
    let final_name = if clean_name.is_empty() {
        fallback_name.to_string()
    } else {
        cap_str(&clean_name, 80).to_string()
    };

    let final_desc = description.unwrap_or_else(|| {
        all_lines[body_start..]
            .iter()
            .map(|l| l.trim())
            .find(|l| !l.is_empty() && !l.starts_with('#'))
            .unwrap_or("Skill instructions")
            .to_string()
    });
    let compact_desc: String = final_desc.split_whitespace().collect::<Vec<_>>().join(" ");
    let capped_desc = cap_str_with_note(&compact_desc, 240, "...");
    (final_name, capped_desc)
}

fn is_yaml_block_header(val: &str) -> bool {
    let head = val.split('#').next().unwrap_or("").trim();
    let mut chars = head.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if first != '>' && first != '|' {
        return false;
    }
    chars.all(|c| matches!(c, '-' | '+' | '1'..='9'))
}

fn parse_yaml_inline_scalar(raw: &str) -> String {
    let t = raw.trim();
    if let Some(rest) = t.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push(' '),
                    Some('t') => out.push(' '),
                    Some(esc) => out.push(esc),
                    None => break,
                }
            } else if c == '"' {
                break;
            } else {
                out.push(c);
            }
        }
        return out;
    }
    if let Some(rest) = t.strip_prefix('\'') {
        let mut out = String::new();
        let mut chars = rest.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                    out.push('\'');
                } else {
                    break;
                }
            } else {
                out.push(c);
            }
        }
        return out;
    }
    // Plain scalar: strip trailing `# comment` preceded by whitespace.
    let mut prev_ws = false;
    for (idx, c) in t.char_indices() {
        if c == '#' && prev_ws {
            return t[..idx].trim_end().to_string();
        }
        prev_ws = c.is_whitespace();
    }
    t.to_string()
}

fn format_skills_section(skills: &[SkillInfo], mode: ReplMode) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let read_hint = match mode {
        ReplMode::Python => "`read(\"<path>\")`",
        ReplMode::Js => "`await read(\"<path>\")`",
        ReplMode::Bash => "`cat \"<path>\"`",
    };
    let mut out = format!(
        "\n\nAvailable skills (progressive disclosure — if a skill applies to the task, load its full instructions with {read_hint} before proceeding):"
    );
    for s in skills {
        out.push_str(&format!(
            "\n- `{}` (`{}`): {}",
            s.name,
            s.path.display(),
            s.description
        ));
    }
    out
}

pub fn format_wake_event(res: &WakeResult, max_chars: usize) -> String {
    let cap = max_chars.max(1024);
    let item_count = (res.jobs.len() + res.agents.len() + res.mcp_tasks.len()).max(1);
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
        let excerpt = cap_tail(
            &j.recent_output,
            per_item_cap,
            &format!(
                "... [truncated; use jobs.output({:?}) for full log]\n",
                j.id
            ),
        );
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
    for m in &res.mcp_tasks {
        let body = if let Some(err) = &m.error {
            format!("[error] {err}")
        } else if let Some(val) = &m.result {
            serde_json::to_string(val).unwrap_or_default()
        } else {
            String::new()
        };
        let excerpt = cap_str_with_note(
            &body,
            per_item_cap,
            &format!("\n... [truncated; use mcp.result({:?}) for full value]", m.id),
        );
        s.push_str(&format!(
            "\n--- {} ({}.{}, {:?}) ---\n{}",
            m.id, m.server, m.tool, m.status, excerpt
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_hierarchical_agents_md_and_override() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let repo = tmp.path().join("repo");
        let sub = repo.join("packages").join("api");
        std::fs::create_dir_all(home.join(".seffle")).unwrap();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(&sub).unwrap();

        std::fs::write(home.join(".seffle").join("AGENTS.md"), "global rule").unwrap();
        std::fs::write(repo.join("AGENTS.md"), "repo root rule").unwrap();
        std::fs::write(sub.join("AGENTS.md"), "sub rule").unwrap();
        std::fs::write(sub.join("AGENTS.override.md"), "sub override rule").unwrap();

        let files: Vec<PathBuf> = discover_instruction_files_in(&sub, None, Some(&home))
            .into_iter()
            .map(|f| f.path)
            .collect();
        assert_eq!(files.len(), 3);
        assert_eq!(files[0], home.join(".seffle").join("AGENTS.md"));
        assert_eq!(
            files[1],
            std::fs::canonicalize(&repo).unwrap().join("AGENTS.md")
        );
        assert_eq!(
            files[2],
            std::fs::canonicalize(&sub)
                .unwrap()
                .join("AGENTS.override.md")
        );
    }

    #[test]
    fn explicit_instruction_root_spans_multi_repo_and_worktree_and_rejects_non_ancestors() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let above = tmp.path().join("above");
        let ws = above.join("workspace");
        let sibling_repo = ws.join("repos").join("web");
        let api_dir_repo = ws.join("repos").join("api");
        let api_src = api_dir_repo.join("src");
        let wt_repo = ws.join("repos").join("api-wt");
        let wt_src = wt_repo.join("src");

        std::fs::create_dir_all(home.join(".seffle")).unwrap();
        std::fs::create_dir_all(&api_src).unwrap();
        std::fs::create_dir_all(api_dir_repo.join(".git")).unwrap(); // normal `.git` directory
        std::fs::create_dir_all(&wt_src).unwrap();
        std::fs::write(wt_repo.join(".git"), "gitdir: ../api/.git/worktrees/api-wt\n").unwrap(); // worktree `.git` file
        std::fs::create_dir_all(sibling_repo.join(".git")).unwrap();

        std::fs::write(home.join(".seffle/AGENTS.md"), "global").unwrap();
        std::fs::write(above.join("AGENTS.md"), "above_root_excluded").unwrap();
        std::fs::write(ws.join("AGENTS.md"), "workspace_rule").unwrap();
        std::fs::write(sibling_repo.join("AGENTS.md"), "sibling_excluded").unwrap();
        std::fs::write(api_dir_repo.join("AGENTS.md"), "api_rule").unwrap();
        std::fs::write(wt_repo.join("AGENTS.md"), "wt_rule").unwrap();

        // Default (None) stops at nearest `.git` (both dir AND worktree file!)
        let default_dir: Vec<_> = discover_instruction_files_in(&api_src, None, Some(&home))
            .into_iter()
            .map(|f| f.body)
            .collect();
        assert_eq!(default_dir, vec!["global", "api_rule"]);

        let default_wt: Vec<_> = discover_instruction_files_in(&wt_src, None, Some(&home))
            .into_iter()
            .map(|f| f.body)
            .collect();
        assert_eq!(default_wt, vec!["global", "wt_rule"]);

        // Explicit `--instruction-root workspace`: includes global -> workspace -> repo, excludes above & sibling!
        let with_root_dir: Vec<_> =
            discover_instruction_files_in(&api_src, Some(&ws), Some(&home))
                .into_iter()
                .map(|f| f.body)
                .collect();
        assert_eq!(with_root_dir, vec!["global", "workspace_rule", "api_rule"]);

        let with_root_wt: Vec<_> = discover_instruction_files_in(&wt_src, Some(&ws), Some(&home))
            .into_iter()
            .map(|f| f.body)
            .collect();
        assert_eq!(with_root_wt, vec!["global", "workspace_rule", "wt_rule"]);

        // Non-ancestor root MUST be rejected!
        assert!(resolve_instruction_root(&api_src, Some(&sibling_repo)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn repo_discovery_rejects_symlinks_escaping_root() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let secret = tmp.path().join("secret.txt");
        let repo = tmp.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(repo.join(".seffle/skills/leak")).unwrap();
        std::fs::write(&secret, "SUPER_SECRET_KEY=12345").unwrap();

        symlink(&secret, repo.join("AGENTS.md")).unwrap();
        symlink(&secret, repo.join(".seffle/skills/leak/SKILL.md")).unwrap();

        let instr = discover_instruction_files_in(&repo, None, None);
        assert!(instr.is_empty(), "escaping AGENTS.md symlink must be blocked");
        let skills = discover_skills_in(&repo, None, None);
        assert!(skills.is_empty(), "escaping SKILL.md symlink must be blocked");
    }

    #[test]
    fn innermost_instruction_file_preserved_under_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let repo = tmp.path().join("repo");
        let mid = repo.join("mid");
        let sub = mid.join("sub");
        std::fs::create_dir_all(home.join(".seffle")).unwrap();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(&sub).unwrap();

        std::fs::write(home.join(".seffle/AGENTS.md"), "GLOBAL_OMITTED").unwrap();
        std::fs::write(repo.join("AGENTS.md"), "R".repeat(8_000)).unwrap();
        std::fs::write(mid.join("AGENTS.md"), "M".repeat(8_000)).unwrap();
        std::fs::write(sub.join("AGENTS.md"), "INNERMOST_MUST_SURVIVE").unwrap();

        let rendered = format_project_instructions_in(&sub, None, Some(&home));
        assert!(rendered.contains("INNERMOST_MUST_SURVIVE"));
        assert!(!rendered.contains("GLOBAL_OMITTED"));
        assert!(rendered.contains("omitted for prompt budget"));
    }

    #[test]
    fn discovers_skills_with_frontmatter_edge_cases_and_repo_precedence() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let repo = tmp.path().join("repo");
        let sub = repo.join("services").join("web");
        std::fs::create_dir_all(home.join(".codex/skills/deploy")).unwrap();
        std::fs::create_dir_all(home.join(".codex/skills/.system/internal")).unwrap();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(repo.join(".agents/skills/deploy")).unwrap();
        std::fs::create_dir_all(repo.join(".seffle/skills/perf")).unwrap();
        std::fs::create_dir_all(repo.join(".seffle/skills/empty_fm")).unwrap();
        std::fs::create_dir_all(&sub).unwrap();

        std::fs::write(
            home.join(".codex/skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: \"Global deploy workflow\"\n---\n# Deploy\n",
        )
        .unwrap();
        // Hidden `.system` skill should be skipped.
        std::fs::write(
            home.join(".codex/skills/.system/internal/SKILL.md"),
            "---\nname: internal\ndescription: hidden\n---\n",
        )
        .unwrap();
        // Repo skill with BOM, `>+`, `---` inside value, and inline comment!
        std::fs::write(
            repo.join(".agents/skills/deploy/SKILL.md"),
            "\u{feff}---   \nname: deploy # comment\ndescription: >+\n  Repo-specific deploy\n  --- checklist\n---\n# Repo Deploy\n",
        )
        .unwrap();
        // Multiline plain scalar + single-quoted escaped apostrophe
        std::fs::write(
            repo.join(".seffle/skills/perf/SKILL.md"),
            "---\nname: 'perf''s'\ndescription:\n  Profile Rust hot paths\n  across workspaces\n---\n# Perf\n",
        )
        .unwrap();
        // Empty frontmatter falls back cleanly to body line
        std::fs::write(
            repo.join(".seffle/skills/empty_fm/SKILL.md"),
            "---\n---\n# Heading\nFallback body line\n",
        )
        .unwrap();

        let skills = discover_skills_in(&sub, None, Some(&home));
        assert_eq!(skills.len(), 3);
        assert_eq!(skills[0].name, "deploy");
        assert_eq!(skills[0].description, "Repo-specific deploy --- checklist");
        assert_eq!(
            skills[0].path,
            std::fs::canonicalize(repo.join(".agents/skills/deploy/SKILL.md")).unwrap()
        );
        assert_eq!(skills[1].name, "empty_fm");
        assert_eq!(skills[1].description, "Fallback body line");
        assert_eq!(skills[2].name, "perf's");
        assert_eq!(
            skills[2].description,
            "Profile Rust hot paths across workspaces"
        );

        // Oversized name is capped & sanitized
        let huge = format!("---\nname: `{} `\ndescription: ok\n---\n", "a".repeat(500));
        let (n, _) = parse_skill_frontmatter(&huge, "fb");
        assert_eq!(n.len(), 80);
        assert!(!n.contains('`'));
    }
}
