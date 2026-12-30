use crate::agent::AgentEvent;
use crate::workspace::{PolicyAction, WorkspaceFs};
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::{Mutex, RwLock, broadcast, mpsc, watch};
use tokio::time::{Duration, Instant};

const MAX_BUFFERED_LINES: usize = 2_000;
const MAX_LINE_BYTES: usize = 16_384;
const MAX_LOG_FILE_BYTES: usize = 16 * 1024 * 1024;
const MAX_STREAM_CHUNK_BYTES: usize = 4_096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobEventKind {
    Started,
    Exited,
    Killed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Running,
    Exited { code: Option<i32> },
    Killed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobProgress {
    pub total_lines: usize,
    pub done: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSnapshot {
    pub id: String,
    pub command: String,
    pub cwd: String,
    pub pty: bool,
    pub status: JobStatus,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    pub total_lines: usize,
    pub log_path: String,
    pub recent_output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunOutput {
    pub completed: bool,
    pub running: bool,
    pub cancelled: bool,
    pub job_id: String,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: u64,
    pub log_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaitResult {
    pub triggered_by: String,
    pub timed_out: bool,
    pub matched_job: Option<String>,
    pub matched_line: Option<String>,
    pub elapsed_ms: u64,
    pub jobs: Vec<JobSnapshot>,
}

#[derive(Debug, Clone)]
struct JobLine {
    seq: usize,
    stream_line_no: usize,
    is_stderr: bool,
    text: String,
}

struct JobEntry {
    id: String,
    command: String,
    cwd: PathBuf,
    pty: bool,
    status: JobStatus,
    started_at: DateTime<Utc>,
    finished_at: Option<DateTime<Utc>>,
    lines: VecDeque<JobLine>,
    total_lines: usize,
    stdout_lines_total: usize,
    stderr_lines_total: usize,
    evicted_out_lines: usize,
    evicted_err_lines: usize,
    stdout_log_path: PathBuf,
    stderr_log_path: PathBuf,
    /// Uncommitted trailing bytes without `\n` (for live `until=` matching & snapshot previews
    /// WITHOUT ever splicing fake newlines into the byte-exact disk log!).
    partial_out: String,
    partial_err: String,
    matched_cursor: usize,
    matched_out_line: usize,
    matched_err_line: usize,
    matched_partial_out: String,
    matched_partial_err: String,
    /// True once this job has been promoted to a client-visible background job (`jobs.spawn` or
    /// timed-out `run()`/`sh()`). Ephemeral synchronous commands stay `false` so they never emit
    /// separate job cards or `[seffle:bg_done]` footers.
    announced: bool,
    /// True once terminal completion has been surfaced via `[seffle:bg_done]` or a `WakeResult`.
    bg_notified: bool,
    kill_tx: Option<tokio::sync::oneshot::Sender<()>>,
    progress_tx: watch::Sender<JobProgress>,
}

impl JobEntry {
    fn snapshot(&self, tail_lines: usize) -> JobSnapshot {
        let start = self.lines.len().saturating_sub(tail_lines);
        let mut parts: Vec<String> = self
            .lines
            .iter()
            .skip(start)
            .map(|l| {
                if l.is_stderr {
                    format!("[stderr] {}", l.text)
                } else {
                    l.text.clone()
                }
            })
            .collect();
        if !self.partial_out.is_empty() {
            parts.push(self.partial_out.clone());
        }
        if !self.partial_err.is_empty() {
            parts.push(format!("[stderr] {}", self.partial_err));
        }
        let recent_output = parts.join("\n");
        JobSnapshot {
            id: self.id.clone(),
            command: self.command.clone(),
            cwd: self.cwd.display().to_string(),
            pty: self.pty,
            status: self.status.clone(),
            started_at: self.started_at,
            finished_at: self.finished_at,
            total_lines: self.total_lines,
            log_path: self.stdout_log_path.display().to_string(),
            recent_output,
        }
    }

    fn is_done(&self) -> bool {
        !matches!(self.status, JobStatus::Running)
    }
}

/// RAII guard: if `run_command` is dropped mid-flight (e.g. due to `session/cancel`),
/// immediately kill & reap the orphaned ephemeral OS process.
struct KillOnDrop {
    jobs: JobSupervisor,
    id: String,
    armed: bool,
}

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        if self.armed {
            let jobs = self.jobs.clone();
            let id = self.id.clone();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    let _ = jobs.kill(&id).await;
                    jobs.reap(&id).await;
                });
            }
        }
    }
}

#[derive(Clone)]
pub struct JobSupervisor {
    default_cwd: PathBuf,
    log_dir: PathBuf,
    scratch_dir: PathBuf,
    sandbox_mode: crate::sandbox::SandboxMode,
    env_overrides: HashMap<String, String>,
    workspace: Option<WorkspaceFs>,
    jobs: Arc<RwLock<HashMap<String, Arc<Mutex<JobEntry>>>>>,
    counter: Arc<std::sync::atomic::AtomicUsize>,
    session_id: Arc<RwLock<String>>,
    /// Low-volume critical lifecycle events (`JobEvent::Started/Exited/Killed`), strictly isolated
    /// from output bursts so high-volume stdout/stderr can NEVER evict lifecycle transitions.
    lifecycle_tx: Arc<RwLock<Option<broadcast::Sender<AgentEvent>>>>,
    /// Separate lossy broadcast channel for ACP v2 `JobOutputChunk` streaming (zero overhead when
    /// no v2 subscriber is attached).
    chunk_tx: Arc<RwLock<Option<broadcast::Sender<AgentEvent>>>>,
    turn_event_tx: Arc<RwLock<Option<mpsc::UnboundedSender<AgentEvent>>>>,
}

impl JobSupervisor {
    pub fn new(default_cwd: PathBuf) -> Self {
        let log_dir =
            std::env::temp_dir().join(format!("seffle-jobs-{}", uuid::Uuid::new_v4().simple()));
        let scratch_dir = log_dir.join("tmp");
        let _ = std::fs::create_dir_all(&scratch_dir);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&log_dir, std::fs::Permissions::from_mode(0o700));
            let _ = std::fs::set_permissions(&scratch_dir, std::fs::Permissions::from_mode(0o700));
        }
        Self {
            default_cwd,
            log_dir,
            scratch_dir,
            sandbox_mode: crate::sandbox::SandboxMode::DangerFullAccess,
            env_overrides: HashMap::new(),
            workspace: None,
            jobs: Arc::new(RwLock::new(HashMap::new())),
            counter: Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            session_id: Arc::new(RwLock::new(String::new())),
            lifecycle_tx: Arc::new(RwLock::new(None)),
            chunk_tx: Arc::new(RwLock::new(None)),
            turn_event_tx: Arc::new(RwLock::new(None)),
        }
    }

    pub fn with_workspace(workspace: WorkspaceFs) -> Self {
        let mut sup = Self::new(workspace.cwd().to_path_buf());
        sup.env_overrides = workspace.detected_env().env_overrides();
        sup.workspace = Some(workspace);
        sup
    }

    pub fn with_sandbox(mut self, sandbox_mode: crate::sandbox::SandboxMode) -> Self {
        self.sandbox_mode = sandbox_mode;
        self
    }

    pub async fn set_session_context(
        &self,
        session_id: String,
        lifecycle_tx: broadcast::Sender<AgentEvent>,
        chunk_tx: broadcast::Sender<AgentEvent>,
    ) {
        *self.session_id.write().await = session_id;
        *self.lifecycle_tx.write().await = Some(lifecycle_tx);
        *self.chunk_tx.write().await = Some(chunk_tx);
    }

    pub async fn set_turn_event_tx(&self, tx: Option<mpsc::UnboundedSender<AgentEvent>>) {
        *self.turn_event_tx.write().await = tx;
    }

    pub async fn spawn(&self, command: String, cwd: Option<&Path>) -> Result<JobSnapshot> {
        self.spawn_with_opts(command, cwd, false).await
    }

    pub async fn spawn_with_opts(
        &self,
        command: String,
        cwd: Option<&Path>,
        pty: bool,
    ) -> Result<JobSnapshot> {
        self.spawn_internal(command, cwd, pty, true).await
    }

    async fn spawn_internal(
        &self,
        command: String,
        cwd: Option<&Path>,
        pty: bool,
        announce: bool,
    ) -> Result<JobSnapshot> {
        let workdir = match cwd {
            Some(p) if p.is_absolute() => p.to_path_buf(),
            Some(p) => self.default_cwd.join(p),
            None => self.default_cwd.clone(),
        };

        if let Some(ws) = &self.workspace {
            ws.check_policy(&PolicyAction::ExecShell {
                command: command.clone(),
                cwd: workdir.display().to_string(),
            })?;
        }

        let id = format!(
            "job_{}",
            self.counter
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        );
        let stdout_log_path = self.log_dir.join(format!("{id}.stdout.log"));
        let stderr_log_path = self.log_dir.join(format!("{id}.stderr.log"));

        let (prog, args) = shell_command_parts(&command, pty);
        let (mut cmd, _sb_guard) = crate::sandbox::confined_command(
            prog,
            args,
            &self.default_cwd,
            Some(&self.scratch_dir),
            &[],
            self.sandbox_mode,
        )?;
        for key in crate::config::SCRUBBED_CHILD_ENV_KEYS {
            cmd.env_remove(key);
        }
        cmd.current_dir(&workdir)
            .envs(&self.env_overrides)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn background job `{command}`"))?;

        let child_pid = child.id();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let (kill_tx, mut kill_rx) = tokio::sync::oneshot::channel::<()>();
        let (progress_tx, _) = watch::channel(JobProgress {
            total_lines: 0,
            done: false,
        });

        let entry = Arc::new(Mutex::new(JobEntry {
            id: id.clone(),
            command: command.clone(),
            cwd: workdir,
            pty,
            status: JobStatus::Running,
            started_at: Utc::now(),
            finished_at: None,
            lines: VecDeque::new(),
            total_lines: 0,
            stdout_lines_total: 0,
            stderr_lines_total: 0,
            evicted_out_lines: 0,
            evicted_err_lines: 0,
            stdout_log_path: stdout_log_path.clone(),
            stderr_log_path: stderr_log_path.clone(),
            partial_out: String::new(),
            partial_err: String::new(),
            matched_cursor: 0,
            matched_out_line: 0,
            matched_err_line: 0,
            matched_partial_out: String::new(),
            matched_partial_err: String::new(),
            announced: announce,
            bg_notified: !announce,
            kill_tx: Some(kill_tx),
            progress_tx: progress_tx.clone(),
        }));

        self.jobs.write().await.insert(id.clone(), entry.clone());
        let initial_snap = {
            let sid = self.session_id.read().await.clone();
            let ltx = self.lifecycle_tx.read().await.clone();
            let ttx = self.turn_event_tx.read().await.clone();
            let guard = entry.lock().await;
            let snap = guard.snapshot(20);
            if announce {
                // Emit synchronously while holding `entry.lock()` BEFORE spawning pumps/exit waiter
                // so `Started` is strictly ordered ahead of every chunk and `Exited`/`Killed`!
                send_job_event_sync(&sid, ltx.as_ref(), ttx.as_ref(), JobEventKind::Started, snap.clone());
            }
            snap
        };

        let sid_ref = self.session_id.clone();
        let ltx_ref = self.lifecycle_tx.clone();
        let ctx_ref = self.chunk_tx.clone();
        let ttx_ref = self.turn_event_tx.clone();

        let out_handle = stdout.map(|out| {
            let entry_c = entry.clone();
            let path = stdout_log_path.clone();
            let sid_c = sid_ref.clone();
            let ctx_c = ctx_ref.clone();
            let jid_c = id.clone();
            tokio::spawn(async move {
                pump_lossy_lines(out, false, path, entry_c, jid_c, sid_c, ctx_c).await;
            })
        });

        let err_handle = stderr.map(|err| {
            let entry_c = entry.clone();
            let path = stderr_log_path.clone();
            let sid_c = sid_ref.clone();
            let ctx_c = ctx_ref.clone();
            let jid_c = id.clone();
            tokio::spawn(async move {
                pump_lossy_lines(err, true, path, entry_c, jid_c, sid_c, ctx_c).await;
            })
        });

        let entry_w = entry.clone();
        tokio::spawn(async move {
            let final_status = tokio::select! {
                _ = &mut kill_rx => {
                    terminate_process_tree(child_pid, &mut child).await;
                    JobStatus::Killed
                }
                res = child.wait() => {
                    match res {
                        Ok(st) => JobStatus::Exited { code: st.code() },
                        Err(_) => JobStatus::Exited { code: None },
                    }
                }
            };

            // Drain BOTH stdout and stderr pumps CONCURRENTLY under a single 2s grace window
            // (so `kill()`'s 3s wait always sees `done=true`), aborting any pipe-holding grandchild pump!
            let drain_deadline = Instant::now() + Duration::from_secs(2);
            match (out_handle, err_handle) {
                (Some(mut oh), Some(mut eh)) => {
                    let _ = tokio::time::timeout_at(drain_deadline, async {
                        let _ = tokio::join!(&mut oh, &mut eh);
                    })
                    .await;
                    oh.abort();
                    eh.abort();
                }
                (Some(mut oh), None) => {
                    if tokio::time::timeout_at(drain_deadline, &mut oh).await.is_err() {
                        oh.abort();
                    }
                }
                (None, Some(mut eh)) => {
                    if tokio::time::timeout_at(drain_deadline, &mut eh).await.is_err() {
                        eh.abort();
                    }
                }
                (None, None) => {}
            }

            // Snapshot channels BEFORE locking `entry_w`, then emit `Exited`/`Killed` synchronously
            // WHILE holding `entry_w` (before `progress_tx.send_replace(done=true)` unblocks waiters)
            // so `Started` -> chunks -> `Exited`/`Killed` is strictly ordered!
            let sid = sid_ref.read().await.clone();
            let ltx = ltx_ref.read().await.clone();
            let ttx = ttx_ref.read().await.clone();
            {
                let mut guard = entry_w.lock().await;
                let ev_kind = match final_status {
                    JobStatus::Killed => JobEventKind::Killed,
                    _ => JobEventKind::Exited,
                };
                guard.status = final_status;
                guard.finished_at = Some(Utc::now());
                guard.kill_tx = None;
                let total = guard.total_lines;
                if guard.announced {
                    let snap = guard.snapshot(30);
                    send_job_event_sync(&sid, ltx.as_ref(), ttx.as_ref(), ev_kind, snap);
                }
                // Use `send_replace` (NOT `send`) so completion is NEVER dropped when 0 receivers
                // are currently subscribed (fixes late `wait()` / `kill()` hanging until timeout!).
                guard.progress_tx.send_replace(JobProgress {
                    total_lines: total,
                    done: true,
                });
            }
        });

        Ok(initial_snap)
    }

    /// Hybrid auto-yield command runner: runs `command` with project venv/conda PATH active;
    /// if it finishes within `timeout_ms`, returns FULL lossless stdout + stderr and auto-reaps
    /// the ephemeral job/logs; if cancelled, kills & reaps cleanly; if still running and
    /// `!kill_on_timeout`, returns a live `job_id` + output so far!
    pub async fn run_command(
        &self,
        command: String,
        timeout_ms: u64,
        cwd: Option<&Path>,
        pty: bool,
    ) -> Result<RunOutput> {
        self.run_command_opts(command, timeout_ms, cwd, pty, false, None)
            .await
    }

    pub async fn run_command_opts(
        &self,
        command: String,
        timeout_ms: u64,
        cwd: Option<&Path>,
        pty: bool,
        kill_on_timeout: bool,
        mut cancel_rx: Option<watch::Receiver<bool>>,
    ) -> Result<RunOutput> {
        let start = Instant::now();
        // Start unannounced: fast synchronous commands never emit separate background job cards.
        let snap = self.spawn_internal(command, cwd, pty, false).await?;
        let mut guard = KillOnDrop {
            jobs: self.clone(),
            id: snap.id.clone(),
            armed: true,
        };

        let mut rx = self.subscribe(&snap.id).await?;
        let deadline = start + Duration::from_millis(timeout_ms);
        let mut cancelled = false;

        loop {
            if rx.borrow().done {
                break;
            }
            if cancel_rx.as_ref().is_some_and(|c| *c.borrow()) {
                cancelled = true;
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let rem = deadline - now;
            if let Some(crx) = cancel_rx.as_mut() {
                tokio::select! {
                    res = tokio::time::timeout(rem, rx.changed()) => {
                        if res.is_err() || matches!(res, Ok(Err(_))) {
                            break;
                        }
                    }
                    c = crx.changed() => {
                        if c.is_err() || *crx.borrow() {
                            cancelled = true;
                            break;
                        }
                    }
                }
            } else if tokio::time::timeout(rem, rx.changed()).await.is_err() {
                break;
            }
        }

        if cancelled || (kill_on_timeout && !rx.borrow().done) {
            let _ = self.kill(&snap.id).await;
        }

        // Snapshot channels BEFORE locking `entry` so promotion (`announced = true`), disarming
        // `KillOnDrop`, and emitting `JobEventKind::Started` happen atomically under `entry.lock()`,
        // guaranteeing `Started` ALWAYS precedes any `JobOutputChunk` or `Exited`/`Killed`!
        let sid = self.session_id.read().await.clone();
        let ltx = self.lifecycle_tx.read().await.clone();
        let ttx = self.turn_event_tx.read().await.clone();
        let (completed, running, exit_code, raw_log_path) = {
            let entry = self.jobs.read().await.get(&snap.id).cloned();
            if let Some(entry) = entry {
                let mut g = entry.lock().await;
                let (c, r, code) = match g.status {
                    JobStatus::Exited { code } => (true, false, code),
                    JobStatus::Killed => (false, false, None),
                    JobStatus::Running => (false, true, None),
                };
                if r && !cancelled && !kill_on_timeout {
                    g.announced = true;
                    g.bg_notified = false;
                    guard.armed = false;
                    let bg_snap = g.snapshot(20);
                    send_job_event_sync(&sid, ltx.as_ref(), ttx.as_ref(), JobEventKind::Started, bg_snap);
                }
                (c, r, code, Some(g.stdout_log_path.display().to_string()))
            } else {
                (false, false, None, None)
            }
        };

        // Read logs AFTER confirming `g.status` (the exit waiter flushes & drains both pumps BEFORE
        // setting `JobStatus::Exited`) and BEFORE reaping so boundary exits never return truncated stdout!
        let (stdout, stderr) = self.output(&snap.id).await.unwrap_or_default();

        guard.armed = false;
        let should_reap = completed || cancelled || kill_on_timeout;
        // Auto-reap completed or killed ephemeral jobs so `jobs.list()` stays clean!
        if should_reap {
            self.reap(&snap.id).await;
        }

        Ok(RunOutput {
            completed,
            running: running && !should_reap,
            cancelled,
            job_id: snap.id,
            exit_code,
            stdout,
            stderr,
            elapsed_ms: start.elapsed().as_millis() as u64,
            log_path: if should_reap { None } else { raw_log_path },
        })
    }

    pub async fn exists(&self, id: &str) -> bool {
        self.jobs.read().await.contains_key(id)
    }

    pub async fn is_done(&self, id: &str) -> bool {
        let Some(entry) = self.jobs.read().await.get(id).cloned() else {
            return true;
        };
        entry.lock().await.is_done()
    }

    pub async fn subscribe(&self, id: &str) -> Result<watch::Receiver<JobProgress>> {
        let entry = self
            .jobs
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown job id '{id}'"))?;
        let guard = entry.lock().await;
        if guard.is_done() && !guard.progress_tx.borrow().done {
            guard.progress_tx.send_replace(JobProgress {
                total_lines: guard.total_lines,
                done: true,
            });
        }
        let rx = guard.progress_tx.subscribe();
        Ok(rx)
    }

    pub async fn snapshot(&self, id: &str, tail_lines: usize) -> Result<JobSnapshot> {
        let entry = self
            .jobs
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown job id '{id}'"))?;
        let snap = entry.lock().await.snapshot(tail_lines);
        Ok(snap)
    }

    /// Durable regex search on lines strictly after `after_seq` (or `matched_cursor` when `None`).
    /// Scans in-memory `VecDeque` first; if high-volume output evicted lines past the cursor,
    /// transparently falls back to scanning the on-disk log files via `spawn_blocking`!
    pub async fn find_regex_match(
        &self,
        id: &str,
        re: &Regex,
        after_seq: Option<usize>,
    ) -> Option<(usize, String)> {
        let entry = self.jobs.read().await.get(id).cloned()?;
        let fallback_paths = {
            let mut guard = entry.lock().await;
            let cursor = after_seq.unwrap_or(guard.matched_cursor);
            let first_seq = guard.lines.front().map(|l| l.seq).unwrap_or(usize::MAX);
            if let Some(found) = guard
                .lines
                .iter()
                .find(|l| l.seq > cursor && re.is_match(&l.text))
                .cloned()
            {
                if after_seq.is_none() {
                    guard.matched_cursor = found.seq;
                    if found.is_stderr {
                        guard.matched_err_line = guard.matched_err_line.max(found.stream_line_no);
                    } else {
                        guard.matched_out_line = guard.matched_out_line.max(found.stream_line_no);
                    }
                }
                return Some((found.seq, found.text));
            }
            // Also check uncommitted partial lines (prompts or multi-write chunks without `\n` yet!)
            if !guard.partial_out.is_empty()
                && guard.partial_out != guard.matched_partial_out
                && re.is_match(&guard.partial_out)
            {
                let text = guard.partial_out.clone();
                if after_seq.is_none() {
                    guard.matched_partial_out = text.clone();
                }
                return Some((guard.total_lines + 1, text));
            }
            if !guard.partial_err.is_empty()
                && guard.partial_err != guard.matched_partial_err
                && re.is_match(&guard.partial_err)
            {
                let text = guard.partial_err.clone();
                if after_seq.is_none() {
                    guard.matched_partial_err = text.clone();
                }
                return Some((guard.total_lines + 1, text));
            }
            // Only scan evicted disk lines strictly within `(matched_*_line ..= evicted_*_lines]`!
            // Never scans already-consumed lines, never scans lines still in memory, and on an
            // early match advances ONLY to the exact matched line so remaining evicted lines stay searchable!
            let has_unscanned_evicted = first_seq != usize::MAX
                && cursor + 1 < first_seq
                && (guard.matched_out_line < guard.evicted_out_lines
                    || guard.matched_err_line < guard.evicted_err_lines);
            if after_seq.is_none() && has_unscanned_evicted {
                Some((
                    guard.stdout_log_path.clone(),
                    guard.stderr_log_path.clone(),
                    guard.matched_out_line,
                    guard.evicted_out_lines,
                    guard.matched_err_line,
                    guard.evicted_err_lines,
                    first_seq - 1,
                ))
            } else {
                None
            }
        };

        if let Some((out_p, err_p, skip_out, max_out, skip_err, max_err, evicted_end_seq)) =
            fallback_paths
        {
            let re_c = re.clone();
            let scan_res = tokio::task::spawn_blocking(move || {
                let mut out_pos = skip_out;
                let mut err_pos = skip_err;
                let mut hit: Option<String> = None;
                if skip_out < max_out {
                    if let Ok(raw_bytes) = std::fs::read(&out_p) {
                        let raw = String::from_utf8_lossy(&raw_bytes);
                        for (idx, line) in raw.lines().enumerate() {
                            let line_no = idx + 1;
                            if line_no <= skip_out {
                                continue;
                            }
                            if line_no > max_out {
                                break;
                            }
                            out_pos = line_no;
                            if re_c.is_match(line) {
                                hit = Some(line.to_string());
                                break;
                            }
                        }
                    }
                    // If the disk log hit EOF before `max_out` (truncated at MAX_LOG_FILE_BYTES),
                    // advance `out_pos` to `max_out` so we never re-read the 16MB file on every batch!
                    if hit.is_none() {
                        out_pos = max_out;
                    }
                }
                if hit.is_none() && skip_err < max_err {
                    if let Ok(raw_bytes) = std::fs::read(&err_p) {
                        let raw = String::from_utf8_lossy(&raw_bytes);
                        for (idx, line) in raw.lines().enumerate() {
                            let line_no = idx + 1;
                            if line_no <= skip_err {
                                continue;
                            }
                            if line_no > max_err {
                                break;
                            }
                            err_pos = line_no;
                            if re_c.is_match(line) {
                                hit = Some(line.to_string());
                                break;
                            }
                        }
                    }
                    if hit.is_none() {
                        err_pos = max_err;
                    }
                }
                (hit, out_pos, err_pos)
            })
            .await
            .ok();

            if let Some((matched, new_out_pos, new_err_pos)) = scan_res {
                let mut guard = entry.lock().await;
                guard.matched_out_line = guard.matched_out_line.max(new_out_pos);
                guard.matched_err_line = guard.matched_err_line.max(new_err_pos);
                // Only advance `matched_cursor` past all evicted lines once BOTH streams are caught up!
                if guard.matched_out_line >= max_out
                    && guard.matched_err_line >= max_err
                    && guard.matched_cursor < evicted_end_seq
                {
                    guard.matched_cursor = evicted_end_seq;
                }
                if let Some(line) = matched {
                    return Some((guard.matched_cursor.max(1), line));
                }
            }
        }
        None
    }

    pub async fn list(&self) -> Vec<JobSnapshot> {
        let entries: Vec<Arc<Mutex<JobEntry>>> =
            self.jobs.read().await.values().cloned().collect();
        let mut out = Vec::with_capacity(entries.len());
        for e in entries {
            let g = e.lock().await;
            // Only surface announced background jobs (`jobs.spawn` and timed-out backgrounded
            // `run()`/`sh()`); fast ephemeral synchronous commands stay internal until promoted.
            if g.announced {
                out.push(g.snapshot(10));
            }
        }
        out.sort_by(|a, b| a.started_at.cmp(&b.started_at));
        out
    }

    pub async fn tail(&self, id: &str, lines: usize) -> Result<JobSnapshot> {
        self.snapshot(id, lines).await
    }

    /// Read full lossless stdout & stderr asynchronously WITHOUT holding the `JobEntry` mutex.
    pub async fn output(&self, id: &str) -> Result<(String, String)> {
        let entry = self
            .jobs
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown job '{id}'"))?;
        let (out_path, err_path) = {
            let g = entry.lock().await;
            (g.stdout_log_path.clone(), g.stderr_log_path.clone())
        };
        // Decode lossily so a single non-UTF-8 byte (Latin-1 / binary) NEVER wipes the stream to ""!
        let stdout = tokio::fs::read(&out_path)
            .await
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        let stderr = tokio::fs::read(&err_path)
            .await
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        Ok((stdout, stderr))
    }

    pub async fn kill(&self, id: &str) -> Result<JobSnapshot> {
        let entry = self
            .jobs
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown job '{id}'"))?;
        // Subscribe BEFORE sending kill_tx so the completion watch signal can NEVER be missed!
        let mut rx = {
            let mut guard = entry.lock().await;
            if guard.is_done() {
                return Ok(guard.snapshot(20));
            }
            let rx = guard.progress_tx.subscribe();
            if let Some(tx) = guard.kill_tx.take() {
                let _ = tx.send(());
            }
            rx
        };
        if !rx.borrow().done {
            let _ = tokio::time::timeout(Duration::from_secs(3), rx.wait_for(|p| p.done)).await;
        }
        let snap = entry.lock().await.snapshot(20);
        Ok(snap)
    }

    async fn reap(&self, id: &str) {
        if let Some(entry) = self.jobs.write().await.remove(id) {
            let (out_p, err_p) = {
                let g = entry.lock().await;
                (g.stdout_log_path.clone(), g.stderr_log_path.clone())
            };
            let _ = tokio::fs::remove_file(out_p).await;
            let _ = tokio::fs::remove_file(err_p).await;
        }
    }

    pub async fn kill_all(&self) {
        let ids: Vec<String> = self.jobs.read().await.keys().cloned().collect();
        let futs = ids.into_iter().map(|id| async move {
            let _ = self.kill(&id).await;
        });
        futures_util::future::join_all(futs).await;
        let dir = self.log_dir.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let _ = std::fs::remove_dir_all(dir);
        })
        .await;
    }

    /// Lag-free, watch-backed multi-job wait (convenience wrapper used by unit tests and direct callers).
    pub async fn wait(
        &self,
        job_ids: &[String],
        timeout_ms: u64,
        until_regex: Option<&str>,
        wait_all: bool,
    ) -> Result<WaitResult> {
        if job_ids.is_empty() {
            bail!("wait requires at least one job id");
        }
        let regex = match until_regex {
            Some(pat) => Some(Regex::new(pat).with_context(|| format!("invalid regex '{pat}'"))?),
            None => None,
        };
        let mut watchers: Vec<(String, watch::Receiver<JobProgress>)> = Vec::with_capacity(job_ids.len());
        for id in job_ids {
            watchers.push((id.clone(), self.subscribe(id).await?));
        }

        let start = Instant::now();
        let deadline = start + Duration::from_millis(timeout_ms);
        let mut matched: HashSet<String> = HashSet::new();
        let mut last_match: Option<(String, String)> = None;

        loop {
            if let Some(re) = &regex {
                for (id, _) in &watchers {
                    if matched.contains(id) {
                        continue;
                    }
                    if let Some((_, line)) = self.find_regex_match(id, re, None).await {
                        matched.insert(id.clone());
                        last_match = Some((id.clone(), line));
                        if !wait_all {
                            let (mid, mline) = last_match.unwrap();
                            return Ok(WaitResult {
                                triggered_by: "pattern".into(),
                                timed_out: false,
                                matched_job: Some(mid),
                                matched_line: Some(mline),
                                elapsed_ms: start.elapsed().as_millis() as u64,
                                jobs: self.snapshot_many(job_ids, 40).await,
                            });
                        }
                    }
                }
                if wait_all && matched.len() == watchers.len() {
                    let (mid, mline) = last_match.unwrap_or_else(|| (job_ids[0].clone(), String::new()));
                    return Ok(WaitResult {
                        triggered_by: "pattern_all".into(),
                        timed_out: false,
                        matched_job: Some(mid),
                        matched_line: (!mline.is_empty()).then_some(mline),
                        elapsed_ms: start.elapsed().as_millis() as u64,
                        jobs: self.snapshot_many(job_ids, 40).await,
                    });
                }
            }

            let mut done_ids = Vec::new();
            let mut resolved = 0usize;
            for (id, rx) in &watchers {
                let done = rx.borrow().done;
                if done {
                    done_ids.push(id.clone());
                }
                if done || matched.contains(id) {
                    resolved += 1;
                }
            }
            let done_ready = if wait_all {
                !done_ids.is_empty() && resolved == watchers.len()
            } else {
                !done_ids.is_empty()
            };
            if done_ready {
                return Ok(WaitResult {
                    triggered_by: if wait_all { "all_exited" } else { "exited" }.into(),
                    timed_out: false,
                    matched_job: done_ids.into_iter().next(),
                    matched_line: None,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    jobs: self.snapshot_many(job_ids, 40).await,
                });
            }

            let now = Instant::now();
            if now >= deadline {
                return Ok(WaitResult {
                    triggered_by: "timeout".into(),
                    timed_out: true,
                    matched_job: None,
                    matched_line: None,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    jobs: self.snapshot_many(job_ids, 40).await,
                });
            }

            let mut futs: Vec<_> = watchers
                .iter_mut()
                .map(|(_, rx)| Box::pin(rx.changed()))
                .collect();
            let _ = tokio::time::timeout(deadline - now, futures_util::future::select_all(&mut futs))
                .await;
        }
    }

    pub async fn snapshot_many(&self, job_ids: &[String], tail: usize) -> Vec<JobSnapshot> {
        self.snapshot_many_opts(job_ids, tail, false).await
    }

    pub async fn snapshot_many_opts(
        &self,
        job_ids: &[String],
        tail: usize,
        mark_notified: bool,
    ) -> Vec<JobSnapshot> {
        let mut out = Vec::with_capacity(job_ids.len());
        for id in job_ids {
            let entry = self.jobs.read().await.get(id).cloned();
            if let Some(entry) = entry {
                let mut g = entry.lock().await;
                if mark_notified && g.is_done() {
                    g.bg_notified = true;
                }
                out.push(g.snapshot(tail));
            }
        }
        out
    }

    pub async fn active_summary(&self) -> Vec<String> {
        let snaps = self.list().await;
        snaps
            .into_iter()
            .filter(|j| matches!(j.status, JobStatus::Running))
            .map(|j| format!("{} (running: `{}`)", j.id, j.command))
            .collect()
    }

    pub async fn active_announced_snapshots(&self) -> Vec<JobSnapshot> {
        let entries: Vec<Arc<Mutex<JobEntry>>> =
            self.jobs.read().await.values().cloned().collect();
        let mut out = Vec::new();
        for e in entries {
            let g = e.lock().await;
            if g.announced && matches!(g.status, JobStatus::Running) {
                out.push(g.snapshot(10));
            }
        }
        out.sort_by_key(|s| s.started_at);
        out
    }

    pub async fn mark_notified(&self, job_ids: &[String]) {
        for id in job_ids {
            let entry = self.jobs.read().await.get(id).cloned();
            if let Some(entry) = entry {
                let mut g = entry.lock().await;
                if g.is_done() {
                    g.bg_notified = true;
                }
            }
        }
    }

    pub async fn drain_newly_finished_notices(&self) -> Vec<String> {
        let entries: Vec<Arc<Mutex<JobEntry>>> =
            self.jobs.read().await.values().cloned().collect();
        let mut finished: Vec<(DateTime<Utc>, String)> = Vec::new();
        for e in entries {
            let mut g = e.lock().await;
            if g.announced && g.is_done() && !g.bg_notified {
                g.bg_notified = true;
                let elapsed = g
                    .finished_at
                    .map(|f| (f - g.started_at).num_milliseconds().max(0) as f64 / 1000.0)
                    .unwrap_or(0.0);
                let label = match g.status {
                    JobStatus::Exited { code: Some(c) } => {
                        format!("{} exited({}, {:.1}s)", g.id, c, elapsed)
                    }
                    JobStatus::Exited { code: None } => {
                        format!("{} exited(signal, {:.1}s)", g.id, elapsed)
                    }
                    JobStatus::Killed => format!("{} killed({:.1}s)", g.id, elapsed),
                    JobStatus::Running => continue,
                };
                finished.push((g.finished_at.unwrap_or(g.started_at), label));
            }
        }
        finished.sort_by_key(|(ts, _)| *ts);
        finished.into_iter().map(|(_, s)| s).collect()
    }

    /// Canonical `jobs.*` HostBridge dispatcher (wait/yield_until are handled by `WakeMux`).
    pub async fn dispatch_bridge(
        &self,
        method: &str,
        params: &Value,
        cancel_rx: Option<watch::Receiver<bool>>,
    ) -> Result<Value> {
        match method {
            "jobs.run" => {
                let command = params
                    .get("command")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("jobs.run requires 'command'"))?
                    .to_string();
                let timeout_ms = params
                    .get("timeout_ms")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(15_000);
                let cwd = params.get("cwd").and_then(|v| v.as_str()).map(Path::new);
                let pty = params.get("pty").and_then(|v| v.as_bool()).unwrap_or(false);
                let kill_on_timeout = params
                    .get("kill_on_timeout")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Ok(serde_json::to_value(
                    self.run_command_opts(command, timeout_ms, cwd, pty, kill_on_timeout, cancel_rx)
                        .await?,
                )?)
            }
            "jobs.spawn" => {
                let command = params
                    .get("command")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("jobs.spawn requires 'command'"))?
                    .to_string();
                let cwd = params.get("cwd").and_then(|v| v.as_str()).map(Path::new);
                let pty = params.get("pty").and_then(|v| v.as_bool()).unwrap_or(false);
                Ok(serde_json::to_value(
                    self.spawn_with_opts(command, cwd, pty).await?,
                )?)
            }
            "jobs.tail" => {
                let id = params
                    .get("id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("jobs.tail requires 'id'"))?;
                let lines = params.get("lines").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
                Ok(serde_json::to_value(self.tail(id, lines).await?)?)
            }
            "jobs.output" => {
                let id = params
                    .get("id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("jobs.output requires 'id'"))?;
                let (stdout, stderr) = self.output(id).await?;
                Ok(json!({ "id": id, "stdout": stdout, "stderr": stderr }))
            }
            "jobs.list" => Ok(serde_json::to_value(self.list().await)?),
            "jobs.kill" => {
                let id = params
                    .get("id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("jobs.kill requires 'id'"))?;
                Ok(serde_json::to_value(self.kill(id).await?)?)
            }
            other => bail!("unknown jobs bridge method '{other}'"),
        }
    }
}

fn send_job_event_sync(
    session_id: &str,
    lifecycle_tx: Option<&broadcast::Sender<AgentEvent>>,
    turn_event_tx: Option<&mpsc::UnboundedSender<AgentEvent>>,
    kind: JobEventKind,
    snapshot: JobSnapshot,
) {
    let ev = AgentEvent::JobEvent {
        session_id: session_id.to_string(),
        kind,
        snapshot,
    };
    if let Some(ltx) = lifecycle_tx {
        let _ = ltx.send(ev.clone());
    }
    if let Some(ttx) = turn_event_tx {
        let _ = ttx.send(ev);
    }
}

/// Emit valid-UTF-8 slices of at most `MAX_STREAM_CHUNK_BYTES` without dropping bytes or splitting
/// multi-byte UTF-8 sequences across chunks.
fn emit_utf8_stream_chunks(
    text: &str,
    session_id: &str,
    job_id: &str,
    stream_name: &str,
    ctx: &broadcast::Sender<AgentEvent>,
) {
    let mut rest = text;
    while !rest.is_empty() {
        let mut split = rest.len().min(MAX_STREAM_CHUNK_BYTES);
        while split > 0 && !rest.is_char_boundary(split) {
            split -= 1;
        }
        if split == 0 {
            split = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(rest.len());
        }
        let piece = &rest[..split];
        let _ = ctx.send(AgentEvent::JobOutputChunk {
            session_id: session_id.to_string(),
            job_id: job_id.to_string(),
            stream: stream_name.to_string(),
            data: piece.to_string(),
        });
        rest = &rest[split..];
    }
}

/// Decode complete UTF-8 prefix from `buf`, carrying any 1..3-byte incomplete trailing UTF-8
/// sequence for the next `read()` (replacing truly invalid bytes with U+FFFD).
fn drain_utf8_with_carry(buf: &mut Vec<u8>, flush_eof: bool) -> String {
    if buf.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        match std::str::from_utf8(&buf[pos..]) {
            Ok(valid) => {
                out.push_str(valid);
                pos = buf.len();
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    out.push_str(std::str::from_utf8(&buf[pos..pos + valid_len]).unwrap());
                    pos += valid_len;
                }
                match err.error_len() {
                    Some(bad_len) => {
                        out.push('\u{FFFD}');
                        pos += bad_len;
                    }
                    None => {
                        if flush_eof {
                            out.push('\u{FFFD}');
                            pos = buf.len();
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }
    buf.drain(..pos);
    out
}

/// Pump child stdout/stderr:
/// 1. Writes **raw, unmodified bytes** directly to the private (0600) disk log so `sh().stdout`
///    and `jobs.output()` are 100% byte-exact for arbitrarily long single-line JSON/base64/UTF-8!
/// 2. Splits lines strictly for the bounded in-memory preview & regex matching ring buffer,
///    and exposes uncommitted trailing partial bytes in `partial_out`/`partial_err` so
///    newline-less interactive prompts & multi-write anchors match immediately without ever
///    mutating the log bytes!
/// 3. For announced background jobs with an active ACP v2 chunk subscriber, streams bounded valid
///    UTF-8 chunks on the dedicated `chunk_tx` channel without ever dropping bytes or evicting
///    lifecycle events.
async fn pump_lossy_lines<R: AsyncRead + Unpin>(
    mut stream: R,
    is_stderr: bool,
    log_path: PathBuf,
    entry: Arc<Mutex<JobEntry>>,
    job_id: String,
    session_id: Arc<RwLock<String>>,
    chunk_tx: Arc<RwLock<Option<broadcast::Sender<AgentEvent>>>>,
) {
    let mut log_opts = tokio::fs::OpenOptions::new();
    log_opts.create(true).append(true);
    #[cfg(unix)]
    {
        log_opts.mode(0o600);
    }
    let mut log_file = log_opts.open(&log_path).await.ok();
    let mut log_bytes = 0usize;

    let mut chunk = vec![0u8; 32 * 1024];
    let mut pending: Vec<u8> = Vec::with_capacity(1024);
    let mut utf8_carry: Vec<u8> = Vec::with_capacity(64);
    let mut batch_lines: Vec<String> = Vec::with_capacity(64);
    let stream_name = if is_stderr { "stderr" } else { "stdout" };

    let decode_preview_line = |raw: &[u8]| -> String {
        let slice = if raw.last() == Some(&b'\r') {
            &raw[..raw.len() - 1]
        } else {
            raw
        };
        if slice.len() > MAX_LINE_BYTES {
            let mut s = String::from_utf8_lossy(&slice[..MAX_LINE_BYTES]).into_owned();
            s.push_str("...[preview truncated]");
            s
        } else {
            String::from_utf8_lossy(slice).into_owned()
        }
    };

    loop {
        match stream.read(&mut chunk).await {
            Ok(0) => {
                if !utf8_carry.is_empty() {
                    let tail_text = drain_utf8_with_carry(&mut utf8_carry, true);
                    if !tail_text.is_empty() {
                        if let Some(ctx) = chunk_tx.read().await.clone() {
                            if ctx.receiver_count() > 0 {
                                let sid = session_id.read().await.clone();
                                let g = entry.lock().await;
                                if g.announced {
                                    emit_utf8_stream_chunks(&tail_text, &sid, &job_id, stream_name, &ctx);
                                }
                            }
                        }
                    }
                }
                if !pending.is_empty() {
                    batch_lines.push(decode_preview_line(&pending));
                    pending.clear();
                }
                flush_job_preview(&entry, is_stderr, &mut batch_lines, String::new()).await;
                break;
            }
            Ok(n) => {
                let data = &chunk[..n];
                // 1. Write exact unmodified raw bytes to disk log (no newline splicing, no truncation markers!).
                if let Some(f) = log_file.as_mut() {
                    if log_bytes < MAX_LOG_FILE_BYTES {
                        let avail = MAX_LOG_FILE_BYTES - log_bytes;
                        let to_write = &data[..data.len().min(avail)];
                        let _ = f.write_all(to_write).await;
                        let _ = f.flush().await;
                        log_bytes += to_write.len();
                    }
                }

                // 1b. Stream valid UTF-8 chunks on dedicated `chunk_tx` ONLY when an ACP v2
                // subscriber is attached AND the job is announced (holding `entry.lock()` while
                // sending so chunks are strictly ordered after `Started` and before `Exited`).
                if let Some(ctx) = chunk_tx.read().await.clone() {
                    if ctx.receiver_count() > 0 {
                        let sid = session_id.read().await.clone();
                        let g = entry.lock().await;
                        if g.announced {
                            utf8_carry.extend_from_slice(data);
                            let text = drain_utf8_with_carry(&mut utf8_carry, false);
                            if !text.is_empty() {
                                emit_utf8_stream_chunks(&text, &sid, &job_id, stream_name, &ctx);
                            }
                        }
                    } else if !utf8_carry.is_empty() {
                        utf8_carry.clear();
                    }
                }

                // 2. Split lines for bounded in-memory preview/matching ring buffer.
                let mut start = 0usize;
                for (i, &b) in data.iter().enumerate() {
                    if b == b'\n' {
                        if pending.is_empty() {
                            batch_lines.push(decode_preview_line(&data[start..i]));
                        } else {
                            if pending.len() <= MAX_LINE_BYTES {
                                let take = (MAX_LINE_BYTES + 1).saturating_sub(pending.len());
                                let seg = &data[start..i];
                                pending.extend_from_slice(&seg[..seg.len().min(take)]);
                            }
                            batch_lines.push(decode_preview_line(&pending));
                            pending.clear();
                        }
                        start = i + 1;
                    }
                }
                if start < data.len() {
                    if pending.len() <= MAX_LINE_BYTES {
                        let take = (MAX_LINE_BYTES + 1).saturating_sub(pending.len());
                        let rem = &data[start..];
                        pending.extend_from_slice(&rem[..rem.len().min(take)]);
                    }
                }
                let partial_preview = if pending.is_empty() {
                    String::new()
                } else {
                    decode_preview_line(&pending)
                };
                flush_job_preview(&entry, is_stderr, &mut batch_lines, partial_preview).await;
            }
            Err(_) => break,
        }
    }
    if let Some(mut f) = log_file {
        let _ = f.flush().await;
    }
}

async fn flush_job_preview(
    entry: &Arc<Mutex<JobEntry>>,
    is_stderr: bool,
    batch_lines: &mut Vec<String>,
    partial_preview: String,
) {
    let mut guard = entry.lock().await;
    let had_lines = !batch_lines.is_empty();
    for text in batch_lines.drain(..) {
        guard.total_lines += 1;
        let seq = guard.total_lines;
        let stream_line_no = if is_stderr {
            guard.stderr_lines_total += 1;
            guard.stderr_lines_total
        } else {
            guard.stdout_lines_total += 1;
            guard.stdout_lines_total
        };
        if guard.lines.len() >= MAX_BUFFERED_LINES {
            if let Some(evicted) = guard.lines.pop_front() {
                if evicted.is_stderr {
                    guard.evicted_err_lines += 1;
                } else {
                    guard.evicted_out_lines += 1;
                }
            }
        }
        guard.lines.push_back(JobLine {
            seq,
            stream_line_no,
            is_stderr,
            text,
        });
    }
    let partial_changed = if is_stderr {
        let changed = guard.partial_err != partial_preview;
        guard.partial_err = partial_preview;
        if had_lines {
            guard.matched_partial_err.clear();
        }
        changed
    } else {
        let changed = guard.partial_out != partial_preview;
        guard.partial_out = partial_preview;
        if had_lines {
            guard.matched_partial_out.clear();
        }
        changed
    };
    if had_lines || partial_changed {
        let total = guard.total_lines;
        let done = guard.is_done();
        guard.progress_tx.send_replace(JobProgress {
            total_lines: total,
            done,
        });
    }
}

pub async fn terminate_process_tree(pid: Option<u32>, child: &mut tokio::process::Child) {
    #[cfg(unix)]
    {
        if let Some(p) = pid {
            // Portable across Linux GNU/util-linux AND macOS/BSD `/bin/kill` (no `--` after `-SIGNAL`).
            let _ = Command::new("kill")
                .args(["-TERM", &format!("-{p}")])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
            let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
            // Always follow up with SIGKILL to the process group so grandchildren that
            // trapped/ignored SIGTERM are guaranteed terminated too!
            let _ = Command::new("kill")
                .args(["-KILL", &format!("-{p}")])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
    }
    #[cfg(windows)]
    {
        if let Some(p) = pid {
            let _ = Command::new("taskkill")
                .args(["/PID", &p.to_string(), "/T", "/F"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

fn shell_command_parts(command: &str, pty: bool) -> (&'static str, Vec<String>) {
    #[cfg(windows)]
    {
        let _ = pty;
        (
            "powershell",
            vec![
                "-NoProfile".to_string(),
                "-Command".to_string(),
                command.to_string(),
            ],
        )
    }
    #[cfg(not(windows))]
    {
        #[cfg(target_os = "linux")]
        if pty && Path::new("/usr/bin/script").is_file() {
            return (
                "/usr/bin/script",
                vec![
                    "-qefc".to_string(),
                    command.to_string(),
                    "/dev/null".to_string(),
                ],
            );
        }
        #[cfg(target_os = "macos")]
        if pty && Path::new("/usr/bin/script").is_file() {
            return (
                "/usr/bin/script",
                vec![
                    "-q".to_string(),
                    "/dev/null".to_string(),
                    "bash".to_string(),
                    "-c".to_string(),
                    command.to_string(),
                ],
            );
        }
        let _ = pty;
        // Use non-login `bash -c` so `/etc/profile` never wipes `DetectedEnv` PATH overrides.
        ("bash", vec!["-c".to_string(), command.to_string()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn run_command_returns_full_lossless_stdout_and_stderr_and_auto_reaps() {
        let sup = JobSupervisor::new(std::env::temp_dir());
        let out = sup
            .run_command("seq 1 120 && echo ERR_LINE >&2".into(), 5_000, None, false)
            .await
            .unwrap();
        assert!(out.completed);
        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout.lines().count(), 120);
        assert_eq!(out.stdout.lines().last(), Some("120"));
        assert_eq!(out.stderr.trim(), "ERR_LINE");
        // Completed ephemeral `run_command` auto-reaps instead of leaking into `jobs.list()`!
        assert!(sup.list().await.is_empty());
        sup.kill_all().await;
    }

    #[tokio::test]
    async fn relative_cwd_resolves_against_workspace_and_flushes_live_output() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("nested_sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("marker.txt"), "FOUND_IN_SUB").unwrap();

        let sup = JobSupervisor::new(dir.path().to_path_buf());
        let out = sup
            .run_command(
                "cat marker.txt && echo '' && sleep 2".into(),
                300,
                Some(Path::new("nested_sub")),
                false,
            )
            .await
            .unwrap();
        assert!(!out.completed);
        assert!(
            out.stdout.contains("FOUND_IN_SUB"),
            "expected flushed live stdout before exit, got: {:?}",
            out.stdout
        );
        sup.kill_all().await;
    }

    #[tokio::test]
    async fn reactive_wait_wakes_on_stderr_anchor_and_advances_cursor() {
        let sup = JobSupervisor::new(std::env::temp_dir());
        let snap = sup
            .spawn(
                "echo READY >&2; sleep 0.15; echo READY_2 >&2; sleep 0.2".into(),
                None,
            )
            .await
            .unwrap();

        let w1 = sup
            .wait(&[snap.id.clone()], 5_000, Some("^READY$"), false)
            .await
            .unwrap();
        assert_eq!(w1.triggered_by, "pattern");
        assert_eq!(w1.matched_line.as_deref(), Some("READY"));

        let w2 = sup
            .wait(&[snap.id.clone()], 5_000, Some("^READY_2$"), false)
            .await
            .unwrap();
        assert_eq!(w2.triggered_by, "pattern");
        assert_eq!(w2.matched_line.as_deref(), Some("READY_2"));
        sup.kill_all().await;
    }

    #[tokio::test]
    async fn fast_high_volume_job_drains_final_line_before_finished() {
        let sup = JobSupervisor::new(std::env::temp_dir());
        let snap = sup.spawn("seq 1 1500".into(), None).await.unwrap();
        let w = sup
            .wait(&[snap.id.clone()], 5_000, None, false)
            .await
            .unwrap();
        assert_eq!(w.triggered_by, "exited");
        assert!(
            w.jobs[0].recent_output.contains("1500"),
            "missing final line 1500 in: {}",
            w.jobs[0].recent_output
        );
        sup.kill_all().await;
    }

    #[tokio::test]
    async fn wait_all_with_regex_wakes_if_one_job_crashes_before_other_matches() {
        let sup = JobSupervisor::new(std::env::temp_dir());
        let j_crash = sup.spawn("exit 1".into(), None).await.unwrap();
        let j_ok = sup
            .spawn("sleep 0.15; echo READY_OK; sleep 2".into(), None)
            .await
            .unwrap();

        let w = sup
            .wait(&[j_crash.id, j_ok.id], 5_000, Some("READY_OK"), true)
            .await
            .unwrap();
        assert!(!w.timed_out, "wait_all hung after crash + match: {w:?}");
        sup.kill_all().await;
    }

    #[tokio::test]
    async fn late_wait_and_kill_on_already_finished_job_return_immediately() {
        let sup = JobSupervisor::new(std::env::temp_dir());
        let snap = sup.spawn("echo LATE_OK".into(), None).await.unwrap();
        // Wait with ZERO subscribers so the job exits before `wait()` or `kill()` subscribes!
        tokio::time::sleep(Duration::from_millis(250)).await;

        let started = Instant::now();
        let w = sup
            .wait(&[snap.id.clone()], 5_000, None, false)
            .await
            .unwrap();
        assert!(!w.timed_out, "late wait hung until timeout!");
        assert_eq!(w.triggered_by, "exited");
        assert!(started.elapsed() < Duration::from_secs(1));

        let k_start = Instant::now();
        let _ = sup.kill(&snap.id).await.unwrap();
        assert!(k_start.elapsed() < Duration::from_secs(1));
        sup.kill_all().await;
    }

    #[tokio::test]
    async fn job_output_is_byte_exact_for_200kb_single_line_and_matches_split_partial_writes() {
        let sup = JobSupervisor::new(std::env::temp_dir());
        // 1. 200KB single-line payload must come back byte-exact (no truncation markers, no spliced `\n`!)
        let out = sup
            .run_command(
                "python3 -c \"import sys; sys.stdout.write('A'*200000)\"".into(),
                5_000,
                None,
                false,
            )
            .await
            .unwrap();
        assert!(out.completed);
        assert_eq!(out.stdout.len(), 200_000);
        assert!(out.stdout.bytes().all(|b| b == b'A'));

        // 2. Two writes separated by a pause without `\n` must match `until="Server ready"`!
        let snap = sup
            .spawn(
                "python3 -c \"import sys, time; sys.stdout.write('Server '); sys.stdout.flush(); time.sleep(0.08); sys.stdout.write('ready'); sys.stdout.flush(); time.sleep(2)\"".into(),
                None,
            )
            .await
            .unwrap();
        let w = sup
            .wait(&[snap.id.clone()], 5_000, Some("Server ready"), false)
            .await
            .unwrap();
        assert!(!w.timed_out, "split partial write failed to wake wait(): {w:?}");
        assert_eq!(w.triggered_by, "pattern");

        // 3. Non-UTF-8 (Latin-1) output must decode lossily instead of returning empty ""!
        let latin = sup
            .run_command(
                "python3 -c \"import sys; sys.stdout.buffer.write(b'caf\\xe9_ok\\n')\"".into(),
                5_000,
                None,
                false,
            )
            .await
            .unwrap();
        assert!(latin.completed);
        assert!(
            latin.stdout.contains("caf") && latin.stdout.contains("_ok"),
            "non-UTF-8 output was dropped: {:?}",
            latin.stdout
        );
        sup.kill_all().await;
    }
}
