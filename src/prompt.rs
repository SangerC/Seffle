use crate::config::{ReplMode, SeffleConfig, home_dir};
use crate::wait::WakeResult;
use crate::workspace::WorkspaceFs;
use std::collections::{BTreeMap, HashSet};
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
    let skills_doc = format_skills_section(&discover_skills(&config.cwd), config.repl_mode);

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
         4. Only verify what you actually changed and answer concisely once done.{skills_doc}{project_doc}",
        config.cwd.display()
    )
}

/// Find the enclosing git repository root (stopping at the nearest ancestor containing `.git`),
/// or return `cwd` itself if outside a git repository.
fn find_repo_root(cwd: &Path) -> PathBuf {
    for anc in cwd.ancestors() {
        if anc.join(".git").exists() {
            return anc.to_path_buf();
        }
    }
    cwd.to_path_buf()
}

/// Return directories from `repo_root` down to `cwd` (outermost → innermost).
fn project_dir_chain(cwd: &Path) -> Vec<PathBuf> {
    let root = find_repo_root(cwd);
    let mut chain = Vec::new();
    for anc in cwd.ancestors() {
        chain.push(anc.to_path_buf());
        if anc == root {
            break;
        }
    }
    chain.reverse();
    chain
}

/// Discover instruction files (`AGENTS.override.md`, `AGENTS.md`, `CLAUDE.md`) from user home
/// (`~/.seffle`, `~/.codex`, `~/.claude`) and hierarchically from git root down to `cwd`.
pub fn discover_instruction_files(cwd: &Path) -> Vec<PathBuf> {
    let home = home_dir();
    discover_instruction_files_in(cwd, home.as_deref())
}

fn discover_instruction_files_in(cwd: &Path, home: Option<&Path>) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    let mut push_if_nonempty = |p: PathBuf| -> bool {
        if !p.is_file() {
            return false;
        }
        let Ok(raw) = std::fs::read_to_string(&p) else {
            return false;
        };
        if raw.trim().is_empty() {
            return false;
        }
        let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.insert(canon) {
            found.push(p);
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
            if push_if_nonempty(cand) {
                break;
            }
        }
    }

    // 2. Hierarchical repo-root -> cwd instructions (at most one file per directory)
    for dir in project_dir_chain(cwd) {
        for name in ["AGENTS.override.md", "AGENTS.md", "CLAUDE.md"] {
            if push_if_nonempty(dir.join(name)) {
                break;
            }
        }
    }

    found
}

fn load_project_instructions(cwd: &Path) -> String {
    const MAX_PER_FILE_CHARS: usize = 8_000;
    const MAX_TOTAL_CHARS: usize = 16_000;

    let files = discover_instruction_files(cwd);
    if files.is_empty() {
        return String::new();
    }

    let mut out = String::new();
    let mut remaining = MAX_TOTAL_CHARS;
    for path in files {
        if remaining == 0 {
            break;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cap = MAX_PER_FILE_CHARS.min(remaining);
        let body = if trimmed.len() > cap {
            format!("{}... [truncated at {cap} chars]", cap_str(trimmed, cap))
        } else {
            trimmed.to_string()
        };
        remaining = remaining.saturating_sub(body.len());

        let label = path
            .strip_prefix(cwd)
            .map(|rel| rel.display().to_string())
            .unwrap_or_else(|_| path.display().to_string());
        out.push_str(&format!("\n\nProject instructions ({label}):\n{body}"));
    }
    out
}

/// Discover Agent Skills (`SKILL.md`) across user-global and project-local directories.
/// Precedence (highest wins on duplicate skill name):
/// repo `.seffle/skills` > `.agents/skills` > `.codex/skills` > `.claude/skills` (innermost dir wins)
/// > user `~/.seffle/skills` > `~/.agents/skills` > `~/.codex/skills` > `~/.claude/skills`.
/// Returned list is deterministically sorted by skill name for KV-cache prefix stability.
pub fn discover_skills(cwd: &Path) -> Vec<SkillInfo> {
    let home = home_dir();
    discover_skills_in(cwd, home.as_deref())
}

fn discover_skills_in(cwd: &Path, home: Option<&Path>) -> Vec<SkillInfo> {
    const MAX_SKILLS: usize = 64;

    // Ordered lowest -> highest precedence so later entries override earlier ones by name.
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(h) = home {
        roots.push(h.join(".claude").join("skills"));
        roots.push(h.join(".codex").join("skills"));
        roots.push(h.join(".agents").join("skills"));
        roots.push(h.join(".seffle").join("skills"));
    }
    for dir in project_dir_chain(cwd) {
        roots.push(dir.join(".claude").join("skills"));
        roots.push(dir.join(".codex").join("skills"));
        roots.push(dir.join(".agents").join("skills"));
        roots.push(dir.join(".seffle").join("skills"));
    }

    let mut by_key: BTreeMap<String, SkillInfo> = BTreeMap::new();
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();

    for root in roots {
        if !root.is_dir() {
            continue;
        }
        let mut skill_files = Vec::new();
        collect_skill_files(&root, 0, &mut visited_dirs, &mut skill_files);
        skill_files.sort();
        for path in skill_files {
            let Ok(raw) = std::fs::read_to_string(&path) else {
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
                SkillInfo {
                    name,
                    description,
                    path,
                },
            );
        }
    }

    by_key.into_values().take(MAX_SKILLS).collect()
}

fn collect_skill_files(
    dir: &Path,
    depth: usize,
    visited: &mut HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    const MAX_DEPTH: usize = 3;
    if depth > MAX_DEPTH {
        return;
    }
    let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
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
        collect_skill_files(&sub, depth + 1, visited, out);
    }
}

fn parse_skill_frontmatter(raw: &str, fallback_name: &str) -> (String, String) {
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let normalized = raw.replace("\r\n", "\n");
    let mut body = normalized.as_str();

    if let Some(rest) = normalized.strip_prefix("---\n") {
        if let Some(end_idx) = rest.find("\n---") {
            let fm = &rest[..end_idx];
            body = rest[end_idx + 4..].trim_start_matches('\n');
            let lines: Vec<&str> = fm.lines().collect();
            let mut i = 0;
            while i < lines.len() {
                let line = lines[i];
                if line.starts_with(' ') || line.starts_with('\t') || line.trim().is_empty() {
                    i += 1;
                    continue;
                }
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim();
                    let val = v.trim();
                    if matches!(key, "name" | "description") {
                        let parsed = if matches!(val, ">" | "|" | ">-" | "|-") {
                            let mut parts = Vec::new();
                            i += 1;
                            while i < lines.len()
                                && (lines[i].starts_with(' ')
                                    || lines[i].starts_with('\t')
                                    || lines[i].trim().is_empty())
                            {
                                let t = lines[i].trim();
                                if !t.is_empty() {
                                    parts.push(t);
                                }
                                i += 1;
                            }
                            parts.join(" ")
                        } else {
                            i += 1;
                            unquote_yaml_scalar(val)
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

    let final_name = name.unwrap_or_else(|| fallback_name.to_string());
    let final_desc = description.unwrap_or_else(|| {
        body.lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#'))
            .unwrap_or("Skill instructions")
            .to_string()
    });
    let compact_desc: String = final_desc.split_whitespace().collect::<Vec<_>>().join(" ");
    let capped_desc = cap_str_with_note(&compact_desc, 240, "...");
    (final_name, capped_desc)
}

fn unquote_yaml_scalar(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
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

        let files = discover_instruction_files_in(&sub, Some(&home));
        assert_eq!(files.len(), 3);
        assert_eq!(files[0], home.join(".seffle").join("AGENTS.md"));
        assert_eq!(files[1], repo.join("AGENTS.md"));
        assert_eq!(files[2], sub.join("AGENTS.override.md"));
    }

    #[test]
    fn discovers_skills_with_frontmatter_and_repo_precedence() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let repo = tmp.path().join("repo");
        let sub = repo.join("services").join("web");
        std::fs::create_dir_all(home.join(".codex/skills/deploy")).unwrap();
        std::fs::create_dir_all(home.join(".codex/skills/.system/internal")).unwrap();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(repo.join(".agents/skills/deploy")).unwrap();
        std::fs::create_dir_all(repo.join(".seffle/skills/perf")).unwrap();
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
        // Repo skill with same name overrides global skill!
        std::fs::write(
            repo.join(".agents/skills/deploy/SKILL.md"),
            "---\nname: deploy\ndescription: >\n  Repo-specific deploy\n  checklist\n---\n# Repo Deploy\n",
        )
        .unwrap();
        std::fs::write(
            repo.join(".seffle/skills/perf/SKILL.md"),
            "---\nname: perf\ndescription: Profile Rust hot paths\n---\n# Perf\n",
        )
        .unwrap();

        let skills = discover_skills_in(&sub, Some(&home));
        assert_eq!(skills.len(), 2);
        assert_eq!(skills[0].name, "deploy");
        assert_eq!(skills[0].description, "Repo-specific deploy checklist");
        assert_eq!(skills[0].path, repo.join(".agents/skills/deploy/SKILL.md"));
        assert_eq!(skills[1].name, "perf");
        assert_eq!(skills[1].description, "Profile Rust hot paths");
    }
}
