use anyhow::{Context, Result, bail};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
];

// ============================================================================
// Policy / Approval Seam (Zero overhead by default; pluggable for editors/sandboxes)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PolicyAction {
    ReadFile { path: String },
    WriteFile { path: String },
    DeleteFile { path: String },
    ExecShell { command: String, cwd: String },
    CallMcp { server: String, tool: String },
    SpawnSubagent { task: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyDecision {
    Allow,
    Deny(String),
}

pub trait PolicyEngine: Send + Sync {
    fn check(&self, action: &PolicyAction) -> PolicyDecision;
}

#[derive(Default)]
pub struct AllowAllPolicy;

impl PolicyEngine for AllowAllPolicy {
    fn check(&self, _action: &PolicyAction) -> PolicyDecision {
        PolicyDecision::Allow
    }
}

/// Optional workspace-boundary policy that blocks writes/deletes outside `root`.
pub struct WorkspaceBoundaryPolicy {
    root: PathBuf,
}

impl WorkspaceBoundaryPolicy {
    pub fn new(root: PathBuf) -> Self {
        let canon = root.canonicalize().unwrap_or(root);
        Self { root: canon }
    }
}

/// Component-by-component left-to-right path resolution: follows symlinks on every existing
/// prefix BEFORE applying `..` or appending non-existent tails. Prevents both symlink+`..`
/// sandbox escapes (`link/nonexistent/../pwn`) and Windows/macOS canonicalization mismatches!
pub(crate) fn resolve_canonical_lexical(p: &Path) -> PathBuf {
    use std::path::Component;
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(p)
    };
    let mut cur = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::Prefix(pre) => cur.push(pre.as_os_str()),
            Component::RootDir => cur.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                // Canonicalize existing prefix before popping `..` so symlinks are resolved first.
                if cur.symlink_metadata().is_ok() {
                    if let Ok(canon) = cur.canonicalize() {
                        cur = canon;
                    }
                }
                cur.pop();
            }
            Component::Normal(seg) => {
                cur.push(seg);
                if cur.symlink_metadata().is_ok() {
                    if let Ok(canon) = cur.canonicalize() {
                        cur = canon;
                    }
                }
            }
        }
    }
    cur
}

impl PolicyEngine for WorkspaceBoundaryPolicy {
    fn check(&self, action: &PolicyAction) -> PolicyDecision {
        match action {
            PolicyAction::WriteFile { path } | PolicyAction::DeleteFile { path } => {
                let resolved = resolve_canonical_lexical(Path::new(path));
                if resolved.starts_with(&self.root) {
                    PolicyDecision::Allow
                } else {
                    PolicyDecision::Deny(format!(
                        "write outside workspace root ({}) denied: {}",
                        self.root.display(),
                        resolved.display()
                    ))
                }
            }
            _ => PolicyDecision::Allow,
        }
    }
}

/// Read-only workspace policy that denies all file writes and deletes via the Rust HostBridge.
pub struct ReadOnlyPolicy;

impl PolicyEngine for ReadOnlyPolicy {
    fn check(&self, action: &PolicyAction) -> PolicyDecision {
        match action {
            PolicyAction::WriteFile { path } | PolicyAction::DeleteFile { path } => {
                PolicyDecision::Deny(format!(
                    "read-only sandbox blocks file mutation: {path}"
                ))
            }
            _ => PolicyDecision::Allow,
        }
    }
}

// ============================================================================
// Project Environment Auto-Detection (Solves conda / venv / poetry / testbed trap)
// ============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DetectedEnv {
    /// Additional `PATH` prefix directory (e.g. `/opt/miniconda3/envs/testbed/bin` or `<cwd>/.venv/bin`)
    pub bin_dir: Option<PathBuf>,
    pub virtual_env: Option<PathBuf>,
    pub conda_prefix: Option<PathBuf>,
    pub label: Option<String>,
}

impl DetectedEnv {
    /// Safe default detection: inspects host `VIRTUAL_ENV`, `CONDA_PREFIX`, and container testbeds,
    /// without executing untrusted repo-local `.venv`/`venv`/`.env` binaries!
    pub fn detect(cwd: &Path) -> Self {
        Self::detect_opts(cwd, false)
    }

    pub fn detect_opts(cwd: &Path, trust_repo_env: bool) -> Self {
        // 1. Project-local virtualenvs ONLY when the user explicitly opted in (`--trust-repo-env`
        //    or `--trust-repo`) so cloning an untrusted repo cannot execute `.venv/bin/python` or
        //    `.venv/bin/bash` before the first model call!
        if trust_repo_env {
            for dir_name in &[".venv", "venv", ".env"] {
                let root = cwd.join(dir_name);
                let bin = venv_bin_dir(&root);
                if bin.join(python_exe_name()).is_file() {
                    return Self {
                        bin_dir: Some(bin),
                        virtual_env: Some(root.clone()),
                        conda_prefix: None,
                        label: Some(format!("venv ({})", root.display())),
                    };
                }
            }
        }

        // 2. Active VIRTUAL_ENV or CONDA_PREFIX in host env
        if let Ok(ve) = std::env::var("VIRTUAL_ENV") {
            let root = PathBuf::from(&ve);
            let bin = venv_bin_dir(&root);
            if bin.is_dir() {
                return Self {
                    bin_dir: Some(bin),
                    virtual_env: Some(root),
                    conda_prefix: None,
                    label: Some(format!("VIRTUAL_ENV ({ve})")),
                };
            }
        }
        if let Ok(cp) = std::env::var("CONDA_PREFIX") {
            let root = PathBuf::from(&cp);
            let bin = venv_bin_dir(&root);
            if bin.is_dir() {
                return Self {
                    bin_dir: Some(bin),
                    virtual_env: None,
                    conda_prefix: Some(root),
                    label: Some(format!("conda ({cp})")),
                };
            }
        }

        // 3. Common SWE-bench / container conda envs (e.g. /opt/miniconda3/envs/testbed)
        #[cfg(unix)]
        {
            for root_str in &[
                "/opt/miniconda3/envs/testbed",
                "/opt/conda/envs/testbed",
                "/root/miniconda3/envs/testbed",
            ] {
                let root = PathBuf::from(root_str);
                let bin = root.join("bin");
                if bin.join("python").is_file() || bin.join("python3").is_file() {
                    return Self {
                        bin_dir: Some(bin),
                        virtual_env: None,
                        conda_prefix: Some(root),
                        label: Some(format!("conda testbed ({root_str})")),
                    };
                }
            }
        }

        Self::default()
    }

    /// Build environment overrides to inject into spawned shell commands & jobs so project
    /// dependencies (`pytest`, `mpmath`, `django`, etc.) are always on PATH.
    pub fn env_overrides(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();
        if let Some(bin) = &self.bin_dir {
            let cur_path = std::env::var("PATH").unwrap_or_default();
            let sep = if cfg!(windows) { ";" } else { ":" };
            let bin_s = bin.display().to_string();
            if !cur_path.split(sep).any(|p| p == bin_s) {
                map.insert("PATH".to_string(), format!("{bin_s}{sep}{cur_path}"));
            }
        }
        if let Some(ve) = &self.virtual_env {
            map.insert("VIRTUAL_ENV".to_string(), ve.display().to_string());
        }
        if let Some(cp) = &self.conda_prefix {
            map.insert("CONDA_PREFIX".to_string(), cp.display().to_string());
        }
        map
    }
}

fn venv_bin_dir(root: &Path) -> PathBuf {
    if cfg!(windows) {
        let scripts = root.join("Scripts");
        if scripts.is_dir() {
            return scripts;
        }
    }
    root.join("bin")
}

fn python_exe_name() -> &'static str {
    if cfg!(windows) { "python.exe" } else { "python" }
}

// ============================================================================
// Rust-Owned Canonical Workspace Filesystem Operations
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrepHit {
    pub file: String,
    pub line: usize,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrepOutput {
    pub hits: Vec<GrepHit>,
    pub truncated: bool,
    pub max_hits: usize,
}

#[derive(Clone)]
pub struct WorkspaceFs {
    cwd: PathBuf,
    policy: Arc<dyn PolicyEngine>,
    env: DetectedEnv,
}

impl WorkspaceFs {
    pub fn new(cwd: PathBuf, policy: Arc<dyn PolicyEngine>) -> Self {
        Self::new_with_trust(cwd, policy, false)
    }

    pub fn new_with_trust(cwd: PathBuf, policy: Arc<dyn PolicyEngine>, trust_repo_env: bool) -> Self {
        let env = DetectedEnv::detect_opts(&cwd, trust_repo_env);
        Self { cwd, policy, env }
    }

    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    pub fn detected_env(&self) -> &DetectedEnv {
        &self.env
    }

    pub fn check_policy(&self, action: &PolicyAction) -> Result<()> {
        match self.policy.check(action) {
            PolicyDecision::Allow => Ok(()),
            PolicyDecision::Deny(reason) => bail!("policy denied: {reason}"),
        }
    }

    fn resolve_path(&self, raw: &str) -> PathBuf {
        let p = Path::new(raw);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.cwd.join(p)
        }
    }

    fn resolve_write_target(&self, raw: &str) -> (PathBuf, Option<u32>) {
        let p = self.resolve_path(raw);
        let target = if p.is_symlink() {
            std::fs::canonicalize(&p).unwrap_or(p)
        } else {
            p
        };
        #[cfg(unix)]
        let mode = {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(&target).ok().map(|m| m.mode() & 0o7777)
        };
        #[cfg(not(unix))]
        let mode: Option<u32> = None;
        (target, mode)
    }

    pub fn read(
        &self,
        path: &str,
        start: Option<usize>,
        end: Option<usize>,
        numbered: bool,
    ) -> Result<String> {
        let full = self.resolve_path(path);
        self.check_policy(&PolicyAction::ReadFile {
            path: full.display().to_string(),
        })?;
        let bytes = std::fs::read(&full)
            .with_context(|| format!("failed to read {}", full.display()))?;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if start.is_none() && end.is_none() && !numbered {
            return Ok(text);
        }
        let lines: Vec<&str> = text.lines().collect();
        let s = start.unwrap_or(1).max(1);
        let e = end.unwrap_or(lines.len()).min(lines.len());
        if s > e || lines.is_empty() {
            return Ok(String::new());
        }
        let slice = &lines[s - 1..e];
        if numbered {
            Ok(slice
                .iter()
                .enumerate()
                .map(|(i, l)| format!("{}: {l}", s + i))
                .collect::<Vec<_>>()
                .join("\n"))
        } else {
            Ok(slice.join("\n"))
        }
    }

    pub fn write(&self, path: &str, content: &str) -> Result<String> {
        let (target, mode) = self.resolve_write_target(path);
        self.check_policy(&PolicyAction::WriteFile {
            path: target.display().to_string(),
        })?;
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp_name = format!(
            ".seffle.{}.tmp",
            uuid::Uuid::new_v4().simple()
        );
        let tmp = target.with_file_name(tmp_name);
        std::fs::write(&tmp, content.as_bytes())
            .with_context(|| format!("failed writing temp file {}", tmp.display()))?;

        #[cfg(unix)]
        if let Some(m) = mode {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(m));
        }
        #[cfg(not(unix))]
        let _ = mode;

        if let Err(e) = std::fs::rename(&tmp, &target) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("failed replacing {}", target.display()));
        }
        Ok(format!("wrote {} chars to {path}", content.len()))
    }

    pub fn edit(&self, path: &str, old: &str, new: &str, count: isize) -> Result<String> {
        let (target, _) = self.resolve_write_target(path);
        self.check_policy(&PolicyAction::WriteFile {
            path: target.display().to_string(),
        })?;
        let text = std::fs::read_to_string(&target)
            .with_context(|| format!("failed to read {path}"))?;
        let occurrences = text.matches(old).count();
        if occurrences == 0 {
            bail!("edit failed: target snippet not found in {path}");
        }
        if count == 1 && occurrences > 1 {
            bail!(
                "edit failed: target snippet matched {occurrences} times in {path}; pass more context or count={occurrences}"
            );
        }
        let updated = if count <= 0 {
            text.replace(old, new)
        } else {
            text.replacen(old, new, count as usize)
        };
        self.write(path, &updated)?;
        Ok(simple_unified_diff(path, &text, &updated))
    }

    pub fn apply_patch(&self, patch_text: &str) -> Result<String> {
        enum PlannedOp {
            Write { path: String, content: String, label: String },
            Delete { path: String, label: String },
            Move { from: String, to: String, content: String, label: String },
        }

        let raw_lines: Vec<&str> = patch_text.lines().collect();
        let mut idx = 0usize;
        while idx < raw_lines.len() && raw_lines[idx].trim().is_empty() {
            idx += 1;
        }
        if idx < raw_lines.len() && raw_lines[idx].trim() == "*** Begin Patch" {
            idx += 1;
        }

        let is_patch_directive = |s: &str| {
            s.starts_with("*** Add File: ")
                || s.starts_with("*** Update File: ")
                || s.starts_with("*** Delete File: ")
                || s.trim() == "*** End Patch"
        };

        // Phase 1: Validate every file/hunk and policy check against an in-memory overlay
        // keyed by canonical path so multiple sections targeting the same file compose cleanly!
        let mut plan: Vec<PlannedOp> = Vec::new();
        let mut overlay: std::collections::HashMap<PathBuf, Option<String>> =
            std::collections::HashMap::new();
        while idx < raw_lines.len() {
            let line = raw_lines[idx];
            if line.trim() == "*** End Patch" {
                break;
            }
            if let Some(fp) = line.strip_prefix("*** Add File: ") {
                let fp = fp.trim().to_string();
                idx += 1;
                let mut content_lines = Vec::new();
                while idx < raw_lines.len() && !is_patch_directive(raw_lines[idx]) {
                    let cl = raw_lines[idx];
                    content_lines.push(cl.strip_prefix('+').unwrap_or(cl));
                    idx += 1;
                }
                let mut body = content_lines.join("\n");
                if !content_lines.is_empty() {
                    body.push('\n');
                }
                let (target, _) = self.resolve_write_target(&fp);
                self.check_policy(&PolicyAction::WriteFile {
                    path: target.display().to_string(),
                })?;
                overlay.insert(resolve_canonical_lexical(&target), Some(body.clone()));
                plan.push(PlannedOp::Write {
                    label: format!("A {fp} (+{} lines)", content_lines.len()),
                    path: fp,
                    content: body,
                });
            } else if let Some(fp) = line.strip_prefix("*** Delete File: ") {
                let fp = fp.trim().to_string();
                idx += 1;
                let full = self.resolve_path(&fp);
                let del_key = resolve_canonical_lexical(&full);
                let exists = match overlay.get(&del_key) {
                    Some(Some(_)) => true,
                    Some(None) => false,
                    None => full.exists(),
                };
                if !exists {
                    bail!("apply_patch: cannot delete missing file {fp}");
                }
                self.check_policy(&PolicyAction::DeleteFile {
                    path: full.display().to_string(),
                })?;
                overlay.insert(del_key, None);
                plan.push(PlannedOp::Delete {
                    label: format!("D {fp}"),
                    path: fp,
                });
            } else if let Some(fp) = line.strip_prefix("*** Update File: ") {
                let fp = fp.trim().to_string();
                idx += 1;
                let mut move_to: Option<String> = None;
                if idx < raw_lines.len() {
                    if let Some(dest) = raw_lines[idx].strip_prefix("*** Move to: ") {
                        move_to = Some(dest.trim().to_string());
                        idx += 1;
                    }
                }
                // Support stacked `@@ class B:` / `@@ def f:` anchors AND standard unified
                // diff headers (`@@ -1,2 +1,2 @@ optional context`).
                let mut hunks: Vec<(Vec<String>, Vec<String>)> = Vec::new();
                let mut cur_anchors: Vec<String> = Vec::new();
                let mut cur_hunk: Vec<String> = Vec::new();
                while idx < raw_lines.len() && !is_patch_directive(raw_lines[idx]) {
                    let hl = raw_lines[idx];
                    if let Some(rest) = hl.strip_prefix("@@") {
                        if !cur_hunk.is_empty() {
                            hunks.push((
                                std::mem::take(&mut cur_anchors),
                                std::mem::take(&mut cur_hunk),
                            ));
                        }
                        if let Some(anchor) = parse_hunk_anchor(rest) {
                            cur_anchors.push(anchor);
                        }
                    } else if hl != "*** End of File" {
                        cur_hunk.push(hl.to_string());
                    }
                    idx += 1;
                }
                if !cur_hunk.is_empty() {
                    hunks.push((cur_anchors, cur_hunk));
                }

                let (target, _) = self.resolve_write_target(&fp);
                let src_key = resolve_canonical_lexical(&target);
                let orig_text = match overlay.get(&src_key) {
                    Some(Some(virtual_text)) => virtual_text.clone(),
                    Some(None) => bail!("apply_patch: cannot update deleted file {fp}"),
                    None => std::fs::read_to_string(&target)
                        .with_context(|| format!("apply_patch: failed to read {fp}"))?,
                };
                let eol = if orig_text.contains("\r\n") { "\r\n" } else { "\n" };
                let had_trailing_nl = orig_text.ends_with('\n');
                let orig_lines: Vec<String> = orig_text.lines().map(ToString::to_string).collect();
                let new_lines = apply_hunks(&orig_lines, &hunks, &fp)?;
                let mut out_text = new_lines.join(eol);
                if had_trailing_nl && !new_lines.is_empty() {
                    out_text.push_str(eol);
                }

                let dest = move_to.as_deref().unwrap_or(&fp);
                let (dest_target, _) = self.resolve_write_target(dest);
                let dest_key = resolve_canonical_lexical(&dest_target);
                self.check_policy(&PolicyAction::WriteFile {
                    path: dest_target.display().to_string(),
                })?;

                if let Some(dest_str) = move_to.filter(|d| d != &fp) {
                    let old_full = self.resolve_path(&fp);
                    self.check_policy(&PolicyAction::DeleteFile {
                        path: old_full.display().to_string(),
                    })?;
                    if src_key != dest_key {
                        overlay.insert(src_key, None);
                    }
                    overlay.insert(dest_key, Some(out_text.clone()));
                    plan.push(PlannedOp::Move {
                        label: format!("R {fp} -> {dest_str}"),
                        from: fp,
                        to: dest_str,
                        content: out_text,
                    });
                } else {
                    overlay.insert(dest_key, Some(out_text.clone()));
                    plan.push(PlannedOp::Write {
                        label: format!("M {fp}"),
                        path: fp,
                        content: out_text,
                    });
                }
            } else {
                idx += 1;
            }
        }

        if plan.is_empty() {
            bail!("apply_patch: no valid `*** Update/Add/Delete File:` sections found");
        }

        // Phase 2: Commit validated mutations.
        let mut summary = Vec::with_capacity(plan.len());
        for op in plan {
            match op {
                PlannedOp::Write { path, content, label } => {
                    self.write(&path, &content)?;
                    summary.push(label);
                }
                PlannedOp::Delete { path, label } => {
                    let full = self.resolve_path(&path);
                    if full.exists() {
                        std::fs::remove_file(&full)?;
                    }
                    summary.push(label);
                }
                PlannedOp::Move { from, to, content, label } => {
                    let old_full = self.resolve_path(&from);
                    let new_full = self.resolve_path(&to);
                    let same_target = resolve_canonical_lexical(&old_full)
                        == resolve_canonical_lexical(&new_full);
                    if same_target {
                        // Equivalent path (e.g. `./foo.rs` -> `foo.rs`) or case-only rename on
                        // Windows/macOS: write updated bytes, and if filename casing changed,
                        // perform a safe two-step rename via a temp file without deleting the target!
                        self.write(&from, &content)?;
                        if old_full.file_name() != new_full.file_name() && old_full.exists() {
                            let tmp = old_full.with_file_name(format!(
                                ".seffle.mv.{}.tmp",
                                uuid::Uuid::new_v4().simple()
                            ));
                            if std::fs::rename(&old_full, &tmp).is_ok() {
                                let _ = std::fs::rename(&tmp, &new_full);
                            }
                        }
                    } else {
                        #[cfg(unix)]
                        let old_perms = std::fs::metadata(&old_full).ok().map(|m| m.permissions());
                        self.write(&to, &content)?;
                        #[cfg(unix)]
                        if let Some(perms) = old_perms {
                            let _ = std::fs::set_permissions(&new_full, perms);
                        }
                        if old_full.exists() {
                            let _ = std::fs::remove_file(old_full);
                        }
                    }
                    summary.push(label);
                }
            }
        }
        Ok(summary.join("\n"))
    }

    pub fn glob(&self, pattern: &str, path: &str, max_files: usize) -> Result<Vec<String>> {
        let root = self.resolve_path(path);
        let rx = glob_to_regex(pattern)?;
        let has_slash = pattern.contains('/');
        let mut hits = Vec::new();
        walk_files(&root, &root, &mut |full, rel_from_root| {
            let fname = full.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let rel_ws = full
                .strip_prefix(&self.cwd)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| full.to_string_lossy().replace('\\', "/"));
            if rx.is_match(rel_from_root)
                || rx.is_match(&rel_ws)
                || (!has_slash && rx.is_match(fname))
            {
                hits.push(rel_ws);
                if hits.len() >= max_files {
                    return false;
                }
            }
            true
        });
        Ok(hits)
    }

    pub fn grep(
        &self,
        pattern: &str,
        path: &str,
        glob_filter: Option<&str>,
        context: usize,
        max_hits: usize,
        ignore_case: bool,
    ) -> Result<GrepOutput> {
        let root = self.resolve_path(path);

        // Fast path: use `rg` when installed and context == 0.
        if context == 0 {
            if let Ok(output) = try_rg_grep(pattern, &root, &self.cwd, glob_filter, max_hits, ignore_case) {
                return Ok(output);
            }
        }

        // Pure-Rust fallback: walks ALL files with NO silent file-count cap!
        let rx = RegexBuilder::new(pattern)
            .case_insensitive(ignore_case)
            .build()
            .with_context(|| format!("invalid grep regex '{pattern}'"))?;
        let glob_rx = match glob_filter {
            Some(g) => Some((glob_to_regex(g)?, g.contains('/'))),
            None => None,
        };

        let mut hits = Vec::new();
        let mut truncated = false;

        let mut scan_file = |full: &Path, rel: &str| -> bool {
            let Ok(bytes) = std::fs::read(full) else {
                return true;
            };
            let check_len = bytes.len().min(4096);
            if bytes[..check_len].contains(&0) {
                return true;
            }
            let text = String::from_utf8_lossy(&bytes);
            let lines: Vec<&str> = text.lines().collect();
            for (idx, line) in lines.iter().enumerate() {
                if rx.is_match(line) {
                    let snippet = if context > 0 {
                        let lo = idx.saturating_sub(context);
                        let hi = (idx + context + 1).min(lines.len());
                        (lo..hi)
                            .map(|j| format!("  {}: {}", j + 1, truncate_chars(lines[j], 240)))
                            .collect::<Vec<_>>()
                            .join("\n")
                    } else {
                        truncate_chars(line, 300).to_string()
                    };
                    hits.push(GrepHit {
                        file: rel.to_string(),
                        line: idx + 1,
                        text: snippet,
                    });
                    if hits.len() >= max_hits {
                        truncated = true;
                        return false;
                    }
                }
            }
            true
        };

        if root.is_file() {
            let rel = root
                .strip_prefix(&self.cwd)
                .unwrap_or(&root)
                .to_string_lossy()
                .replace('\\', "/");
            scan_file(&root, &rel);
        } else {
            walk_files(&root, &root, &mut |full, rel_from_root| {
                let rel_ws = full
                    .strip_prefix(&self.cwd)
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_else(|_| full.to_string_lossy().replace('\\', "/"));
                if let Some((grx, has_slash)) = &glob_rx {
                    let fname = full.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if !grx.is_match(rel_from_root)
                        && !grx.is_match(&rel_ws)
                        && (*has_slash || !grx.is_match(fname))
                    {
                        return true;
                    }
                }
                scan_file(full, &rel_ws)
            });
        }

        Ok(GrepOutput {
            hits,
            truncated,
            max_hits,
        })
    }

    pub fn dispatch_bridge(&self, method: &str, params: &Value) -> Result<Value> {
        match method {
            "fs.read" => {
                let path = params
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("fs.read requires 'path'"))?;
                let start = params.get("start").and_then(|v| v.as_u64()).map(|n| n as usize);
                let end = params.get("end").and_then(|v| v.as_u64()).map(|n| n as usize);
                let numbered = params.get("numbered").and_then(|v| v.as_bool()).unwrap_or(false);
                Ok(Value::String(self.read(path, start, end, numbered)?))
            }
            "fs.write" => {
                let path = params
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("fs.write requires 'path'"))?;
                let content = params
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("fs.write requires 'content'"))?;
                Ok(Value::String(self.write(path, content)?))
            }
            "fs.edit" => {
                let path = params
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("fs.edit requires 'path'"))?;
                let old = params
                    .get("old")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("fs.edit requires 'old'"))?;
                let new = params
                    .get("new")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("fs.edit requires 'new'"))?;
                let count = params.get("count").and_then(|v| v.as_i64()).unwrap_or(1) as isize;
                Ok(Value::String(self.edit(path, old, new, count)?))
            }
            "fs.apply_patch" => {
                let patch = params
                    .get("patch")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("fs.apply_patch requires 'patch'"))?;
                Ok(Value::String(self.apply_patch(patch)?))
            }
            "fs.glob" => {
                let pattern = params.get("pattern").and_then(|v| v.as_str()).unwrap_or("**/*");
                let path = params.get("path").and_then(|v| v.as_str()).unwrap_or(".");
                let max_files = params
                    .get("max_files")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(2000) as usize;
                Ok(serde_json::to_value(self.glob(pattern, path, max_files)?)?)
            }
            "fs.grep" => {
                let pattern = params
                    .get("pattern")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("fs.grep requires 'pattern'"))?;
                let path = params.get("path").and_then(|v| v.as_str()).unwrap_or(".");
                let glob_filter = params.get("glob_filter").and_then(|v| v.as_str());
                let context = params.get("context").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let max_hits = params
                    .get("max_hits")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(100) as usize;
                let ignore_case = params
                    .get("ignore_case")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Ok(serde_json::to_value(self.grep(
                    pattern,
                    path,
                    glob_filter,
                    context,
                    max_hits,
                    ignore_case,
                )?)?)
            }
            "fs.env" => Ok(json!({
                "cwd": self.cwd.display().to_string(),
                "detected_env": self.env,
                "env_overrides": self.env.env_overrides()
            })),
            other => bail!("unknown fs method '{other}'"),
        }
    }
}

fn try_rg_grep(
    pattern: &str,
    root: &Path,
    cwd: &Path,
    glob_filter: Option<&str>,
    max_hits: usize,
    ignore_case: bool,
) -> Result<GrepOutput> {
    let mut cmd = std::process::Command::new("rg");
    cmd.args(["--no-heading", "--line-number", "--color=never"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .current_dir(cwd);
    if ignore_case {
        cmd.arg("-i");
    }
    if let Some(g) = glob_filter {
        cmd.args(["-g", g]);
    }
    cmd.arg("--").arg(pattern).arg(root);

    let out = cmd.output()?;
    if !matches!(out.status.code(), Some(0) | Some(1)) {
        bail!("rg returned unexpected exit status {:?}", out.status.code());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut hits = Vec::new();
    let mut truncated = false;
    for line in stdout.lines() {
        if let Some((file_part, line_no, text_part)) = parse_rg_line(line) {
            let rel = match file_part {
                // Strip workspace `cwd` FIRST so subdirectory greps like `grep("x", "src")`
                // return `"src/top.py"` (directly usable by `read(hit)`), matching pure-Rust grep!
                Some(a) => Path::new(a)
                    .strip_prefix(cwd)
                    .or_else(|_| Path::new(a).strip_prefix(root))
                    .unwrap_or_else(|_| Path::new(a))
                    .to_string_lossy()
                    .replace('\\', "/"),
                None => root
                    .strip_prefix(cwd)
                    .unwrap_or(root)
                    .to_string_lossy()
                    .replace('\\', "/"),
            };
            hits.push(GrepHit {
                file: rel,
                line: line_no,
                text: truncate_chars(text_part, 300).to_string(),
            });
            if hits.len() >= max_hits {
                truncated = true;
                break;
            }
        }
    }
    Ok(GrepOutput {
        hits,
        truncated,
        max_hits,
    })
}

/// Parse an `rg --no-heading --line-number` output line handling Windows drive letters (`C:\foo:42:bar`)
/// as well as single-file matches (`42:bar`).
fn parse_rg_line(line: &str) -> Option<(Option<&str>, usize, &str)> {
    let bytes = line.as_bytes();
    let search_from = if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        2
    } else {
        0
    };
    let first_colon = line[search_from..].find(':')? + search_from;
    let first = &line[..first_colon];
    let rest = &line[first_colon + 1..];
    if let Ok(line_no) = first.parse::<usize>() {
        return Some((None, line_no, rest));
    }
    let second_colon = rest.find(':')?;
    let line_no = rest[..second_colon].parse::<usize>().ok()?;
    let text = &rest[second_colon + 1..];
    Some((Some(first), line_no, text))
}

fn walk_files<F>(root: &Path, dir: &Path, visitor: &mut F) -> bool
where
    F: FnMut(&Path, &str) -> bool,
{
    let Ok(rd) = std::fs::read_dir(dir) else {
        return true;
    };
    let mut entries: Vec<(PathBuf, std::fs::FileType)> = rd
        .flatten()
        .filter_map(|e| e.file_type().ok().map(|ft| (e.path(), ft)))
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (path, ft) in entries {
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        // Never recurse into symlinked directories (prevents symlink-loop stack overflows!).
        if ft.is_symlink() {
            if path.is_file() {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                if !visitor(&path, &rel) {
                    return false;
                }
            }
            continue;
        }
        if ft.is_dir() {
            if SKIP_DIRS.contains(&fname) {
                continue;
            }
            if !walk_files(root, &path, visitor) {
                return false;
            }
        } else if ft.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if !visitor(&path, &rel) {
                return false;
            }
        }
    }
    true
}

fn glob_to_regex(pattern: &str) -> Result<Regex> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::from("^");
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    if i + 2 < chars.len() && chars[i + 2] == '/' {
                        out.push_str("(?:.*/)?");
                        i += 3;
                    } else {
                        out.push_str(".*");
                        i += 2;
                    }
                } else {
                    out.push_str("[^/]*");
                    i += 1;
                }
            }
            '?' => {
                out.push_str("[^/]");
                i += 1;
            }
            '{' => {
                // Support brace alternation `{a,b,c}` (e.g. `**/*.{ts,tsx}`)
                if let Some(rel_close) = chars[i + 1..].iter().position(|&c| c == '}') {
                    let close = i + 1 + rel_close;
                    let inner: String = chars[i + 1..close].iter().collect();
                    let alts: Vec<String> = inner
                        .split(',')
                        .map(|part| {
                            let mut seg = String::new();
                            for pc in part.chars() {
                                match pc {
                                    '*' => seg.push_str("[^/]*"),
                                    '?' => seg.push_str("[^/]"),
                                    other => seg.push_str(&regex::escape(&other.to_string())),
                                }
                            }
                            seg
                        })
                        .collect();
                    out.push_str("(?:");
                    out.push_str(&alts.join("|"));
                    out.push(')');
                    i = close + 1;
                } else {
                    out.push_str("\\{");
                    i += 1;
                }
            }
            '[' => {
                // Support glob character classes `[abc]` and negated `[!abc]` / `[^abc]`
                if let Some(rel_close) = chars[i + 1..].iter().position(|&c| c == ']') {
                    let close = i + 1 + rel_close;
                    out.push('[');
                    let mut j = i + 1;
                    if j < close && (chars[j] == '!' || chars[j] == '^') {
                        out.push('^');
                        j += 1;
                    }
                    while j < close {
                        let ch = chars[j];
                        if ch == '\\' {
                            out.push_str("\\\\");
                        } else {
                            out.push(ch);
                        }
                        j += 1;
                    }
                    out.push(']');
                    i = close + 1;
                } else {
                    out.push_str("\\[");
                    i += 1;
                }
            }
            c => {
                out.push_str(&regex::escape(&c.to_string()));
                i += 1;
            }
        }
    }
    out.push('$');
    Regex::new(&out).with_context(|| format!("invalid glob pattern '{pattern}'"))
}

/// Parse the text after `@@` in a patch hunk header:
/// - `@@` -> `None`
/// - `@@ -1,2 +1,2 @@` -> `None` (standard unified diff line-range header)
/// - `@@ -1,2 +1,2 @@ def foo():` -> `Some("def foo():")`
/// - `@@ def foo():` -> `Some("def foo():")`
fn parse_hunk_anchor(rest: &str) -> Option<String> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(after_close) = trimmed.split_once("@@").map(|(_, tail)| tail.trim()) {
        if after_close.is_empty() {
            return None;
        }
        return Some(after_close.to_string());
    }
    Some(trimmed.to_string())
}

fn apply_hunks(
    orig: &[String],
    hunks: &[(Vec<String>, Vec<String>)],
    filepath: &str,
) -> Result<Vec<String>> {
    let mut lines = orig.to_vec();
    let mut cursor = 0usize;

    for (anchors, hunk) in hunks {
        // Resolve stacked `@@` anchors sequentially; every anchor MUST match, and when anchored,
        // fallback searches stay strictly at-or-after the final anchor (never jumping above it!).
        let mut search_start = cursor;
        for (a_idx, a) in anchors.iter().enumerate() {
            let from = if a_idx == 0 {
                cursor.min(lines.len())
            } else {
                search_start.min(lines.len())
            };
            if let Some(rel) = lines[from..].iter().position(|l| l.contains(a.as_str())) {
                search_start = from + rel;
            } else if a_idx == 0 {
                if let Some(abs) = lines.iter().position(|l| l.contains(a.as_str())) {
                    search_start = abs;
                } else {
                    bail!("apply_patch failed: anchor '{a}' not found in {filepath}");
                }
            } else {
                bail!("apply_patch failed: nested anchor '{a}' not found after prior anchor in {filepath}");
            }
        }
        let anchored = !anchors.is_empty();

        let mut old_chunk: Vec<String> = Vec::new();
        let mut new_chunk: Vec<String> = Vec::new();
        for hl in hunk {
            if let Some(rest) = hl.strip_prefix('-') {
                old_chunk.push(rest.to_string());
            } else if let Some(rest) = hl.strip_prefix('+') {
                new_chunk.push(rest.to_string());
            } else if let Some(rest) = hl.strip_prefix(' ') {
                old_chunk.push(rest.to_string());
                new_chunk.push(rest.to_string());
            } else if hl.is_empty() {
                old_chunk.push(String::new());
                new_chunk.push(String::new());
            } else {
                bail!("apply_patch failed: invalid hunk line (missing leading ' ', '+', or '-') in {filepath}: {hl}");
            }
        }

        if old_chunk.is_empty() {
            let pos = if anchored {
                (search_start + 1).min(lines.len())
            } else if cursor > 0 {
                cursor.min(lines.len())
            } else {
                lines.len()
            };
            lines.splice(pos..pos, new_chunk.iter().cloned());
            cursor = pos + new_chunk.len();
            continue;
        }

        let mut match_pos: Option<usize> = None;
        if old_chunk.len() <= lines.len() {
            let max_i = lines.len() - old_chunk.len();
            let lo = search_start.min(max_i);
            for i in lo..=max_i {
                if lines[i..i + old_chunk.len()] == old_chunk[..] {
                    match_pos = Some(i);
                    break;
                }
            }
            if match_pos.is_none() && !anchored {
                for i in 0..lo {
                    if lines[i..i + old_chunk.len()] == old_chunk[..] {
                        match_pos = Some(i);
                        break;
                    }
                }
            }
            if match_pos.is_none() {
                let trim_lo = if anchored { lo } else { 0 };
                for i in trim_lo..=max_i {
                    if lines[i..i + old_chunk.len()]
                        .iter()
                        .zip(&old_chunk)
                        .all(|(a, b)| a.trim_end() == b.trim_end())
                    {
                        match_pos = Some(i);
                        break;
                    }
                }
            }
        }

        let Some(pos) = match_pos else {
            let preview = old_chunk.iter().take(5).cloned().collect::<Vec<_>>().join("\n");
            bail!("apply_patch failed: hunk did not match {filepath}:\n{preview}");
        };
        lines.splice(pos..pos + old_chunk.len(), new_chunk.iter().cloned());
        cursor = pos + new_chunk.len();
    }

    Ok(lines)
}

fn simple_unified_diff(path: &str, before: &str, after: &str) -> String {
    let b: Vec<&str> = before.lines().collect();
    let a: Vec<&str> = after.lines().collect();
    let mut prefix = 0;
    while prefix < b.len() && prefix < a.len() && b[prefix] == a[prefix] {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < b.len().saturating_sub(prefix)
        && suffix < a.len().saturating_sub(prefix)
        && b[b.len() - 1 - suffix] == a[a.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let b_end = b.len() - suffix;
    let a_end = a.len() - suffix;
    let ctx_start = prefix.saturating_sub(2);
    let ctx_end_b = (b_end + 2).min(b.len());
    let mut out = vec![
        format!("--- a/{path}"),
        format!("+++ b/{path}"),
        format!("@@ -{},{} +{},{} @@", ctx_start + 1, ctx_end_b - ctx_start, ctx_start + 1, (a_end + 2).min(a.len()) - ctx_start),
    ];
    for l in &b[ctx_start..prefix] {
        out.push(format!(" {l}"));
    }
    for l in &b[prefix..b_end] {
        out.push(format!("-{l}"));
    }
    for l in &a[prefix..a_end] {
        out.push(format!("+{l}"));
    }
    for l in &b[b_end..ctx_end_b] {
        out.push(format!(" {l}"));
    }
    out.into_iter().take(80).collect::<Vec<_>>().join("\n")
}

fn truncate_chars(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    &s[..idx]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_workspace_fs_handles_glob_grep_patch_and_policy() {
        let dir = tempfile::tempdir().unwrap();
        let fs = WorkspaceFs::new(
            dir.path().to_path_buf(),
            Arc::new(WorkspaceBoundaryPolicy::new(dir.path().to_path_buf())),
        );

        fs.write("root.py", "ROOT = 1\n").unwrap();
        fs.write("src/top.py", "TOP = 2\n").unwrap();
        fs.write("src/nested/deep.py", "DEEP = 3\n").unwrap();

        let all_py = fs.glob("**/*.py", ".", 100).unwrap();
        assert_eq!(all_py, vec!["root.py", "src/nested/deep.py", "src/top.py"]);

        let src_py = fs.glob("src/**/*.py", ".", 100).unwrap();
        assert_eq!(src_py, vec!["src/nested/deep.py", "src/top.py"]);

        let patch = "*** Begin Patch\n*** Update File: src/top.py\n@@\n-TOP = 2\n+TOP = 200\n*** Add File: new.txt\n+hello\n*** End Patch";
        let summary = fs.apply_patch(patch).unwrap();
        assert!(summary.contains("M src/top.py"));
        assert!(summary.contains("A new.txt"));
        assert_eq!(fs.read("src/top.py", None, None, false).unwrap(), "TOP = 200\n");

        let hits = fs.grep("TOP = 200", ".", None, 0, 10, false).unwrap();
        assert_eq!(hits.hits.len(), 1);
        assert_eq!(hits.hits[0].file, "src/top.py");

        // Boundary policy denies writes outside workspace (including via non-existent parent dirs!)
        assert!(fs.write("../escape.txt", "nope").is_err());
        assert!(fs.write("../nonexistent_dir/escape.txt", "nope").is_err());

        // Windows drive-letter `rg` output parses cleanly
        assert_eq!(
            parse_rg_line(r"C:\Users\dev\app.rs:42:fn main() {}"),
            Some((Some(r"C:\Users\dev\app.rs"), 42, "fn main() {}"))
        );

        // Multi-file apply_patch is atomic: failing second hunk leaves first file untouched!
        let bad_patch = "*** Begin Patch\n*** Update File: root.py\n@@\n-ROOT = 1\n+ROOT = 999\n*** Update File: src/top.py\n@@\n-DOES_NOT_EXIST\n+X\n*** End Patch";
        assert!(fs.apply_patch(bad_patch).is_err());
        assert_eq!(fs.read("root.py", None, None, false).unwrap(), "ROOT = 1\n");

        // `@@ <anchor>` disambiguates identical lines across functions
        fs.write("dup.py", "def a():\n    x = 1\ndef b():\n    x = 1\n").unwrap();
        let anchored = "*** Begin Patch\n*** Update File: dup.py\n@@ def b():\n-    x = 1\n+    x = 2\n*** End Patch";
        fs.apply_patch(anchored).unwrap();
        assert_eq!(
            fs.read("dup.py", None, None, false).unwrap(),
            "def a():\n    x = 1\ndef b():\n    x = 2\n"
        );

        // `*** Move to:` targeting an equivalent path (e.g. `./root.py` -> `root.py`) must NOT delete the file!
        let same_move = "*** Begin Patch\n*** Update File: ./root.py\n*** Move to: root.py\n@@\n-ROOT = 1\n+ROOT = 42\n*** End Patch";
        fs.apply_patch(same_move).unwrap();
        assert_eq!(fs.read("root.py", None, None, false).unwrap(), "ROOT = 42\n");

        // Two `*** Update File:` sections for the SAME file must BOTH apply via the in-memory overlay!
        fs.write("multi.txt", "line1\nline2\nline3\n").unwrap();
        let multi_patch = "*** Begin Patch\n*** Update File: multi.txt\n@@\n-line1\n+LINE1\n*** Update File: multi.txt\n@@\n-line3\n+LINE3\n*** End Patch";
        fs.apply_patch(multi_patch).unwrap();
        assert_eq!(
            fs.read("multi.txt", None, None, false).unwrap(),
            "LINE1\nline2\nLINE3\n"
        );

        // Missing `@@ <anchor>` must fail rather than silently editing the wrong site.
        let bad_anchor = "*** Begin Patch\n*** Update File: dup.py\n@@ def nonexistent():\n-    x = 1\n+    x = 9\n*** End Patch";
        assert!(fs.apply_patch(bad_anchor).is_err());

        // Anchored hunk MUST NOT jump above `@@ def b():` to edit `def a():`!
        fs.write("anchored.py", "def a():\n    only_in_a = 1\ndef b():\n    other = 2\n").unwrap();
        let wrong_fn = "*** Begin Patch\n*** Update File: anchored.py\n@@ def b():\n-    only_in_a = 1\n+    only_in_a = 9\n*** End Patch";
        assert!(fs.apply_patch(wrong_fn).is_err());
        assert!(fs.read("anchored.py", None, None, false).unwrap().contains("only_in_a = 1"));

        // Stacked `@@ class B:` / `@@ def f():` anchors + unified `@@ -1,2 +1,2 @@` header both work!
        fs.write("stacked.py", "class A:\n    def f():\n        return 1\nclass B:\n    def f():\n        return 1\n").unwrap();
        let stacked = "*** Begin Patch\n*** Update File: stacked.py\n@@ class B:\n@@ def f():\n-        return 1\n+        return 2\n*** End Patch";
        fs.apply_patch(stacked).unwrap();
        assert_eq!(
            fs.read("stacked.py", None, None, false).unwrap(),
            "class A:\n    def f():\n        return 1\nclass B:\n    def f():\n        return 2\n"
        );
        let unified_hdr = "*** Begin Patch\n*** Update File: stacked.py\n@@ -1,3 +1,3 @@\n class A:\n     def f():\n-        return 1\n+        return 10\n*** End Patch";
        fs.apply_patch(unified_hdr).unwrap();
        assert!(fs.read("stacked.py", None, None, false).unwrap().contains("return 10"));

        // `glob` and `grep` on a subdirectory return workspace-relative paths so `read(hit)` works!
        let sub_glob = fs.glob("*.py", "src", 100).unwrap();
        assert!(sub_glob.contains(&"src/top.py".to_string()), "got: {sub_glob:?}");
        assert_eq!(fs.read(&sub_glob[0], None, None, false).is_ok(), true);
        let sub_grep = fs.grep("TOP = 200", "src", None, 0, 10, false).unwrap();
        assert_eq!(sub_grep.hits[0].file, "src/top.py");
        assert!(fs.read(&sub_grep.hits[0].file, None, None, false).is_ok());

        // Brace `{ts,tsx}` and bracket `[ab]` globs work cleanly!
        fs.write("web/a.ts", "export const a = 1;\n").unwrap();
        fs.write("web/b.tsx", "export const b = 2;\n").unwrap();
        fs.write("web/c.js", "export const c = 3;\n").unwrap();
        let ts_files = fs.glob("**/*.{ts,tsx}", ".", 100).unwrap();
        assert_eq!(ts_files, vec!["web/a.ts", "web/b.tsx"]);
        let ab_files = fs.glob("web/[ab].*", ".", 100).unwrap();
        assert_eq!(ab_files, vec!["web/a.ts", "web/b.tsx"]);

        // Untrusted repo `.venv` is NOT activated by default (`trust_repo_env = false`),
        // preventing arbitrary code execution on session open!
        let fake_venv_bin = dir.path().join(".venv").join(if cfg!(windows) { "Scripts" } else { "bin" });
        std::fs::create_dir_all(&fake_venv_bin).unwrap();
        std::fs::write(fake_venv_bin.join(python_exe_name()), "#!/bin/sh\n").unwrap();
        let untrusted_env = DetectedEnv::detect_opts(dir.path(), false);
        assert_ne!(untrusted_env.bin_dir.as_deref(), Some(fake_venv_bin.as_path()));
        let trusted_env = DetectedEnv::detect_opts(dir.path(), true);
        assert_eq!(trusted_env.bin_dir.as_deref(), Some(fake_venv_bin.as_path()));
    }

    #[cfg(unix)]
    #[test]
    fn workspace_boundary_blocks_symlink_dotdot_escape_and_symlink_cycles() {
        use std::os::unix::fs::symlink;

        let outer = tempfile::tempdir().unwrap();
        let ws = outer.path().join("ws");
        let outside = outer.path().join("outside");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        // Inside `ws`, create a symlink pointing to `outside`, plus a self-loop symlink.
        symlink(&outside, ws.join("escape_link")).unwrap();
        symlink(&ws, ws.join("loop_link")).unwrap();

        let fs = WorkspaceFs::new(
            ws.clone(),
            Arc::new(WorkspaceBoundaryPolicy::new(ws.clone())),
        );

        // Symlink + non-existent child + `..` MUST NOT escape into `outside`!
        assert!(fs.write("escape_link/nonexistent/../pwn.txt", "boom").is_err());
        assert!(!outside.join("pwn.txt").exists());
        assert!(fs.write("escape_link/direct.txt", "boom").is_err());
        assert!(!outside.join("direct.txt").exists());

        // Symlink directory cycle must not recurse infinitely in `glob` or `grep`.
        fs.write("ok.txt", "needle\n").unwrap();
        let files = fs.glob("**/*.txt", ".", 100).unwrap();
        assert_eq!(files, vec!["ok.txt"]);
        let hits = fs.grep("needle", ".", None, 0, 10, false).unwrap();
        assert_eq!(hits.hits.len(), 1);
    }
}
