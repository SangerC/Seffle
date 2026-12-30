use crate::agent::{AgentEvent, AgentSession, TurnSummary};
use crate::config::{McpServerConfig, ReplMode, SeffleConfig};
use crate::context::{BlockKind, Checkpoint, ContextBlock, ContextSnapshot, ContextStats};
use crate::jobs::{JobSnapshot, JobSupervisor};
use crate::llm::{ContextItem, ImageAttachment, ModelClient, TokenUsage};
use crate::mcp::McpManager;
use crate::repl::EvalOutput;
use crate::subagents::{SubagentControlResult, SubagentSnapshot, SubagentSupervisor};
use crate::wait::SteerQueue;
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock, broadcast, mpsc, watch};

// ============================================================================
// Append-Only Session Journal (Enables ACP `loadSession` & CLI `--resume`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMeta {
    pub session_id: String,
    pub cwd: PathBuf,
    pub model: String,
    pub repl_mode: ReplMode,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub block_count: usize,
    #[serde(default)]
    pub preview: String,
    /// Byte length of the `.jsonl` file when this sidecar was written (detects stale sidecars).
    #[serde(default)]
    pub journal_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
enum JournalRecord {
    Created {
        meta: SessionMeta,
    },
    /// Marks the start of an active turn; if the process crashes before `BlocksAppended` or
    /// `Compacted` closes it, `load()` repairs the session by injecting an interrupted-turn notice.
    TurnStarted {
        started_at: DateTime<Utc>,
        preview: String,
    },
    /// O(1) incremental delta: appends ONLY newly added blocks from the turn (avoids O(N^2)
    /// re-serialization of prior turns and base64 images!).
    BlocksAppended {
        updated_at: DateTime<Utc>,
        #[serde(default)]
        cwd: Option<PathBuf>,
        model: String,
        repl_mode: ReplMode,
        preview: String,
        #[serde(default)]
        base_block_count: Option<usize>,
        blocks: Vec<ContextBlock>,
        checkpoints: BTreeMap<String, Checkpoint>,
        cumulative_usage: TokenUsage,
    },
    /// Non-destructive compaction/rewind marker: records the post-compaction active surface while
    /// preserving all prior raw events intact in the append-only `.jsonl` log.
    Compacted {
        updated_at: DateTime<Utc>,
        #[serde(default)]
        cwd: Option<PathBuf>,
        model: String,
        repl_mode: ReplMode,
        preview: String,
        snapshot: ContextSnapshot,
    },
    /// Legacy full-snapshot record (kept for backward-compatible loading of existing journals).
    Snapshot {
        updated_at: DateTime<Utc>,
        model: String,
        repl_mode: ReplMode,
        preview: String,
        snapshot: ContextSnapshot,
    },
}

#[derive(Debug, Clone)]
pub struct LoadedJournal {
    pub meta: SessionMeta,
    pub snapshot: ContextSnapshot,
    /// Number of blocks actually persisted on disk BEFORE any in-memory repair/restore blocks.
    pub on_disk_block_count: usize,
    /// True if the journal ended mid-turn (e.g. process crash / SIGKILL) and was repaired on load.
    pub repaired_interrupted_turn: bool,
}

#[derive(Clone)]
pub struct SessionJournal {
    dir: Option<PathBuf>,
}

impl SessionJournal {
    pub fn new(dir: Option<PathBuf>) -> Self {
        Self { dir }
    }

    fn safe_stem(session_id: &str) -> Option<String> {
        let safe: String = session_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        (!safe.is_empty()).then_some(safe)
    }

    fn path_for(&self, session_id: &str) -> Option<PathBuf> {
        let dir = self.dir.as_ref()?;
        Some(dir.join(format!("{}.jsonl", Self::safe_stem(session_id)?)))
    }

    fn meta_path_for(&self, session_id: &str) -> Option<PathBuf> {
        let dir = self.dir.as_ref()?;
        Some(dir.join(format!("{}.meta.json", Self::safe_stem(session_id)?)))
    }

    fn write_meta_sidecar(&self, meta: &SessionMeta) {
        let Some(path) = self.meta_path_for(&meta.session_id) else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let Ok(body) = serde_json::to_string(meta) else {
            return;
        };
        let tmp = path.with_extension("meta.tmp");
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(mut f) = opts.open(&tmp) {
            if f.write_all(body.as_bytes()).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }

    pub fn record_created(&self, meta: &SessionMeta) -> Result<()> {
        let journal_len = self.append(
            &meta.session_id,
            &JournalRecord::Created { meta: meta.clone() },
        )?;
        let mut sidecar = meta.clone();
        sidecar.journal_len = journal_len;
        self.write_meta_sidecar(&sidecar);
        Ok(())
    }

    pub fn record_turn_started(&self, session_id: &str, preview: &str) -> Result<()> {
        self.append(
            session_id,
            &JournalRecord::TurnStarted {
                started_at: Utc::now(),
                preview: preview.to_string(),
            },
        )?;
        Ok(())
    }

    /// Persist a completed turn using O(1) incremental `BlocksAppended` when no compaction/rewind
    /// occurred, or a `Compacted` marker when the suffix was collapsed.
    #[allow(clippy::too_many_arguments)]
    pub fn record_turn_delta(
        &self,
        session_id: &str,
        cwd: &Path,
        created_at: DateTime<Utc>,
        model: &str,
        repl_mode: ReplMode,
        preview: &str,
        persisted_block_count: usize,
        had_rewind: bool,
        snapshot: &ContextSnapshot,
    ) -> Result<()> {
        let now = Utc::now();
        let can_delta = !had_rewind && snapshot.blocks.len() >= persisted_block_count;
        let journal_len = if can_delta {
            let delta_blocks = snapshot.blocks[persisted_block_count..].to_vec();
            self.append(
                session_id,
                &JournalRecord::BlocksAppended {
                    updated_at: now,
                    cwd: Some(cwd.to_path_buf()),
                    model: model.to_string(),
                    repl_mode,
                    preview: preview.to_string(),
                    base_block_count: Some(persisted_block_count),
                    blocks: delta_blocks,
                    checkpoints: snapshot.checkpoints.clone(),
                    cumulative_usage: snapshot.cumulative_usage.clone(),
                },
            )?
        } else {
            self.append(
                session_id,
                &JournalRecord::Compacted {
                    updated_at: now,
                    cwd: Some(cwd.to_path_buf()),
                    model: model.to_string(),
                    repl_mode,
                    preview: preview.to_string(),
                    snapshot: snapshot.clone(),
                },
            )?
        };
        self.write_meta_sidecar(&SessionMeta {
            session_id: session_id.to_string(),
            cwd: cwd.to_path_buf(),
            model: model.to_string(),
            repl_mode,
            created_at,
            updated_at: now,
            block_count: snapshot.blocks.len(),
            preview: preview.to_string(),
            journal_len,
        });
        Ok(())
    }

    pub fn record_snapshot(
        &self,
        session_id: &str,
        model: &str,
        repl_mode: ReplMode,
        preview: &str,
        snapshot: &ContextSnapshot,
    ) -> Result<()> {
        self.append(
            session_id,
            &JournalRecord::Snapshot {
                updated_at: Utc::now(),
                model: model.to_string(),
                repl_mode,
                preview: preview.to_string(),
                snapshot: snapshot.clone(),
            },
        )?;
        Ok(())
    }

    /// Append one JSONL record in a single `write_all` call. If an earlier crash left a torn
    /// trailing line without `\n`, writes a separating `\n` first so the new record is never
    /// corrupted by joining onto invalid JSON. Returns the new file byte length.
    fn append(&self, session_id: &str, rec: &JournalRecord) -> Result<u64> {
        let Some(path) = self.path_for(session_id) else {
            return Ok(0);
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut opts = std::fs::OpenOptions::new();
        opts.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&path)
            .with_context(|| format!("failed opening session journal {}", path.display()))?;
        let mut prefix_nl = false;
        let len = f.seek(SeekFrom::End(0))?;
        if len > 0 {
            f.seek(SeekFrom::End(-1))?;
            let mut last = [0u8; 1];
            if f.read_exact(&mut last).is_ok() && last[0] != b'\n' {
                prefix_nl = true;
            }
            f.seek(SeekFrom::End(0))?;
        }
        let mut buf = Vec::with_capacity(256);
        if prefix_nl {
            buf.push(b'\n');
        }
        serde_json::to_writer(&mut buf, rec)?;
        buf.push(b'\n');
        f.write_all(&buf)?;
        Ok(len + buf.len() as u64)
    }

    pub fn load(&self, session_id: &str) -> Result<LoadedJournal> {
        let path = self
            .path_for(session_id)
            .ok_or_else(|| anyhow::anyhow!("session journaling is disabled"))?;
        // Read raw bytes so a torn trailing UTF-8 sequence from a mid-write crash never bricks load!
        let raw_bytes = std::fs::read(&path)
            .with_context(|| format!("session journal not found for '{session_id}'"))?;
        let journal_len = raw_bytes.len() as u64;
        let mut meta: Option<SessionMeta> = None;
        let mut snapshot = ContextSnapshot {
            blocks: Vec::new(),
            checkpoints: Default::default(),
            cumulative_usage: Default::default(),
        };
        let mut open_turn_preview: Option<String> = None;

        for line_bytes in raw_bytes.split(|&b| b == b'\n') {
            let trimmed = trim_ascii_bytes(line_bytes);
            if trimmed.is_empty() {
                continue;
            }
            let Ok(rec) = serde_json::from_slice::<JournalRecord>(trimmed) else {
                continue;
            };
            match rec {
                JournalRecord::Created { meta: m } => {
                    meta = Some(m);
                }
                JournalRecord::TurnStarted { preview, .. } => {
                    open_turn_preview = Some(preview);
                }
                JournalRecord::BlocksAppended {
                    updated_at,
                    cwd,
                    model,
                    repl_mode,
                    preview,
                    base_block_count,
                    blocks,
                    checkpoints,
                    cumulative_usage,
                } => {
                    open_turn_preview = None;
                    if let Some(base) = base_block_count {
                        if base < snapshot.blocks.len() {
                            snapshot.blocks.truncate(base);
                        }
                    }
                    for mut blk in blocks {
                        blk.index = snapshot.blocks.len();
                        snapshot.blocks.push(blk);
                    }
                    snapshot.checkpoints = checkpoints;
                    snapshot.cumulative_usage = cumulative_usage;
                    if let Some(m) = meta.as_mut() {
                        m.updated_at = updated_at;
                        if let Some(c) = cwd {
                            m.cwd = c;
                        }
                        m.model = model;
                        m.repl_mode = repl_mode;
                        m.block_count = snapshot.blocks.len();
                        if !preview.is_empty() {
                            m.preview = preview;
                        }
                    }
                }
                JournalRecord::Compacted {
                    updated_at,
                    cwd,
                    model,
                    repl_mode,
                    preview,
                    snapshot: snap,
                } => {
                    open_turn_preview = None;
                    if let Some(m) = meta.as_mut() {
                        m.updated_at = updated_at;
                        if let Some(c) = cwd {
                            m.cwd = c;
                        }
                        m.model = model;
                        m.repl_mode = repl_mode;
                        m.block_count = snap.blocks.len();
                        if !preview.is_empty() {
                            m.preview = preview;
                        }
                    }
                    snapshot = snap;
                }
                JournalRecord::Snapshot {
                    updated_at,
                    model,
                    repl_mode,
                    preview,
                    snapshot: snap,
                } => {
                    open_turn_preview = None;
                    if let Some(m) = meta.as_mut() {
                        m.updated_at = updated_at;
                        m.model = model;
                        m.repl_mode = repl_mode;
                        m.block_count = snap.blocks.len();
                        if !preview.is_empty() {
                            m.preview = preview;
                        }
                    }
                    snapshot = snap;
                }
            }
        }

        let mut meta = meta
            .ok_or_else(|| anyhow::anyhow!("corrupt session journal for '{session_id}'"))?;
        meta.journal_len = journal_len;
        let on_disk_block_count = snapshot.blocks.len();
        let repaired_interrupted_turn = if let Some(prev) = open_turn_preview {
            let note = format!(
                "[seffle:interrupted_turn] Previous turn ({prev:?}) terminated unexpectedly before completing; inspect workspace state before continuing."
            );
            let idx = snapshot.blocks.len();
            snapshot.blocks.push(ContextBlock {
                index: idx,
                kind: BlockKind::Handoff,
                label: "interrupted_turn_repair".to_string(),
                approx_tokens: (note.len() / 4).max(16),
                items: vec![ContextItem::developer_text(note)],
                created_at: Utc::now(),
            });
            meta.block_count = snapshot.blocks.len();
            true
        } else {
            false
        };
        Ok(LoadedJournal {
            meta,
            snapshot,
            on_disk_block_count,
            repaired_interrupted_turn,
        })
    }

    pub fn list(&self) -> Vec<SessionMeta> {
        let Some(dir) = &self.dir else {
            return Vec::new();
        };
        let Ok(rd) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let disk_len = p.metadata().map(|m| m.len()).unwrap_or(0);
            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                // Fast O(1) path: trust `.meta.json` sidecar ONLY when its recorded `journal_len`
                // matches the `.jsonl` file on disk (prevents stale sidecar drift).
                if let Some(mp) = self.meta_path_for(stem) {
                    if let Ok(raw) = std::fs::read_to_string(&mp) {
                        if let Ok(meta) = serde_json::from_str::<SessionMeta>(&raw) {
                            if meta.journal_len == disk_len && disk_len > 0 {
                                out.push(meta);
                                continue;
                            }
                        }
                    }
                }
                if let Ok(loaded) = self.load(stem) {
                    self.write_meta_sidecar(&loaded.meta);
                    out.push(loaded.meta);
                }
            }
        }
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        out
    }
}

fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

// ============================================================================
// Unified Daemon Core (`SessionManager`) — Shared by CLI, JSON-RPC, and ACP
// ============================================================================

struct ManagedSession {
    session: Arc<Mutex<AgentSession>>,
    created_at: DateTime<Utc>,
    /// Number of context blocks confirmed persisted on disk in `.jsonl`. Advanced ONLY after a
    /// successful journal write so restored/repaired synthetic blocks and failed writes never drift!
    persisted_block_count: Arc<std::sync::atomic::AtomicUsize>,
    /// Kept outside `session` mutex so `cancel` fires immediately during active LLM/REPL steps.
    cancel_tx: Arc<Mutex<Option<watch::Sender<bool>>>>,
    /// Number of prompts currently queued/waiting to acquire `session` mutex (prevents an idle
    /// `cancel()` from erroneously latching and killing a future prompt!).
    queued_prompts: Arc<std::sync::atomic::AtomicUsize>,
    /// Latches pipelined `session/cancel` arriving ONLY while a spawned `session/prompt` is queued.
    pending_cancel: Arc<std::sync::atomic::AtomicBool>,
    /// Kept outside `session` mutex so ACP `handle_prompt` reads REPL mode without blocking behind
    /// an active turn (preserving pipelined `active_prompts` refcounting and `session/cancel`!).
    repl_mode: Arc<RwLock<ReplMode>>,
    /// Kept outside `session` mutex so `steer` wakes parked `WakeMux` yields in <1ms without blocking!
    steer: SteerQueue,
    /// Kept outside `session` mutex so daemon/ACP clients can list/kill background jobs non-blockingly!
    jobs: JobSupervisor,
    /// Kept outside `session` mutex so daemon/ACP clients can list, steer, and cancel children
    /// scoped strictly to this owning session without waiting for the parent turn to finish!
    subagents: SubagentSupervisor,
    /// Session-scoped lifecycle broadcast channel so ACP clients receive job/subagent updates even
    /// between turns!
    lifecycle_tx: broadcast::Sender<AgentEvent>,
    /// Separate lossy broadcast channel for ACP v2 background-job output chunks (isolated from
    /// critical lifecycle transitions so output bursts never evict job/subagent events).
    chunk_tx: broadcast::Sender<AgentEvent>,
}

pub struct SessionInfo {
    pub session_id: String,
    pub model: String,
    pub repl_mode: ReplMode,
    pub cwd: PathBuf,
}

/// Single authoritative runtime core managing live sessions, persistent session journals,
/// per-session lazy MCP servers, non-blocking cancellation, and mid-turn steering.
pub struct SessionManager {
    base_config: SeffleConfig,
    model: Arc<dyn ModelClient>,
    journal: SessionJournal,
    sessions: Arc<Mutex<HashMap<String, Arc<ManagedSession>>>>,
    load_locks: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
}

impl SessionManager {
    pub fn new(base_config: SeffleConfig, model: Arc<dyn ModelClient>) -> Self {
        let journal = SessionJournal::new(base_config.journal_dir.clone());
        Self {
            base_config,
            model,
            journal,
            sessions: Arc::new(Mutex::new(HashMap::new())),
            load_locks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn base_config(&self) -> &SeffleConfig {
        &self.base_config
    }

    pub async fn create_session(&self, mut cfg: SeffleConfig) -> Result<SessionInfo> {
        cfg.cwd = crate::workspace::resolve_canonical_lexical(&cfg.cwd);
        // Each session owns its own lazy McpManager launched in `cfg.cwd` (zero startup cost + strict
        // workspace & sandbox isolation; child subagents share their parent session's McpManager).
        let mcp = McpManager::register_lazy_in_cwd_with_sandbox(
            &cfg.mcp_servers,
            Some(cfg.cwd.clone()),
            cfg.sandbox_mode,
        );
        let session = AgentSession::create_with_shared(cfg, self.model.clone(), mcp, 0).await?;
        let now = Utc::now();
        let info = SessionInfo {
            session_id: session.id.clone(),
            model: session.config.model.clone(),
            repl_mode: session.config.repl_mode,
            cwd: session.config.cwd.clone(),
        };
        let meta = SessionMeta {
            session_id: info.session_id.clone(),
            cwd: info.cwd.clone(),
            model: info.model.clone(),
            repl_mode: info.repl_mode,
            created_at: now,
            updated_at: now,
            block_count: 0,
            preview: String::new(),
            journal_len: 0,
        };
        let _ = self.journal.record_created(&meta);

        let steer = session.steer_queue();
        let jobs = session.jobs_handle();
        let subagents = session.subagents_handle();
        let lifecycle_tx = session.lifecycle_sender();
        let chunk_tx = session.chunk_sender();
        self.sessions.lock().await.insert(
            info.session_id.clone(),
            Arc::new(ManagedSession {
                session: Arc::new(Mutex::new(session)),
                created_at: now,
                persisted_block_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                cancel_tx: Arc::new(Mutex::new(None)),
                queued_prompts: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                pending_cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                repl_mode: Arc::new(RwLock::new(info.repl_mode)),
                steer,
                jobs,
                subagents,
                lifecycle_tx,
                chunk_tx,
            }),
        );
        Ok(info)
    }

    /// Rehydrate a session by ID: if already live in memory, return it; otherwise restore its
    /// `ContextSnapshot` and metadata from the append-only session journal on disk!
    pub async fn load_session(
        &self,
        session_id: &str,
        cwd_override: Option<PathBuf>,
        extra_mcp_servers: &[McpServerConfig],
    ) -> Result<SessionInfo> {
        // Per-session load lock prevents concurrent `session/load` calls from racing REPL startup
        // and spawning competing journal writers for the same session ID!
        let load_lock = {
            let mut locks = self.load_locks.lock().await;
            locks
                .entry(session_id.to_string())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let _load_guard = load_lock.lock().await;

        let existing = self.sessions.lock().await.get(session_id).cloned();
        if let Some(existing) = existing {
            let guard = existing.session.lock().await;
            return Ok(SessionInfo {
                session_id: guard.id.clone(),
                model: guard.config.model.clone(),
                repl_mode: guard.config.repl_mode,
                cwd: guard.config.cwd.clone(),
            });
        }

        let journal_for_load = self.journal.clone();
        let sid_for_load = session_id.to_string();
        let loaded = tokio::task::spawn_blocking(move || journal_for_load.load(&sid_for_load))
            .await
            .context("session journal load task panicked")??;
        let on_disk_block_count = loaded.on_disk_block_count;

        let mut cfg = self.base_config.clone();
        cfg.cwd = crate::workspace::resolve_canonical_lexical(
            &cwd_override.unwrap_or_else(|| loaded.meta.cwd.clone()),
        );
        cfg.model = loaded.meta.model.clone();
        cfg.context_limit_tokens = crate::config::model_context_limit(&cfg.model);
        cfg.repl_mode = loaded.meta.repl_mode;
        // Discover fresh MCP servers for the restored session's actual `cwd` (respecting repo trust!).
        cfg.mcp_servers = crate::config::discover_mcp_servers_opts(
            &cfg.cwd,
            cfg.explicit_mcp_config.as_deref(),
            cfg.trust_repo_mcp,
        );
        for s in extra_mcp_servers {
            cfg.mcp_servers.retain(|e| e.name != s.name);
            cfg.mcp_servers.push(s.clone());
        }

        let mcp = McpManager::register_lazy_in_cwd_with_sandbox(
            &cfg.mcp_servers,
            Some(cfg.cwd.clone()),
            cfg.sandbox_mode,
        );
        let session = AgentSession::restore_from_snapshot(
            loaded.meta.session_id.clone(),
            cfg,
            self.model.clone(),
            mcp,
            loaded.snapshot,
        )
        .await?;

        let info = SessionInfo {
            session_id: session.id.clone(),
            model: session.config.model.clone(),
            repl_mode: session.config.repl_mode,
            cwd: session.config.cwd.clone(),
        };
        let created_at = loaded.meta.created_at;
        let steer = session.steer_queue();
        let jobs = session.jobs_handle();
        let subagents = session.subagents_handle();
        let lifecycle_tx = session.lifecycle_sender();
        let chunk_tx = session.chunk_sender();
        self.sessions.lock().await.insert(
            info.session_id.clone(),
            Arc::new(ManagedSession {
                session: Arc::new(Mutex::new(session)),
                created_at,
                // Track the ON-DISK count (before synthetic repair/restore blocks) so the next
                // turn persists those synthetic blocks too and never shifts Checkpoint indices!
                persisted_block_count: Arc::new(std::sync::atomic::AtomicUsize::new(
                    on_disk_block_count,
                )),
                cancel_tx: Arc::new(Mutex::new(None)),
                queued_prompts: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                pending_cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                repl_mode: Arc::new(RwLock::new(info.repl_mode)),
                steer,
                jobs,
                subagents,
                lifecycle_tx,
                chunk_tx,
            }),
        );
        Ok(info)
    }

    pub async fn prompt(
        &self,
        session_id: &str,
        prompt: &str,
        event_tx: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<TurnSummary> {
        self.prompt_with_images(session_id, prompt, Vec::new(), event_tx)
            .await
    }

    pub async fn prompt_with_images(
        &self,
        session_id: &str,
        prompt: &str,
        images: Vec<ImageAttachment>,
        event_tx: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<TurnSummary> {
        let entry = self.get(session_id).await?;
        entry
            .queued_prompts
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // Acquire session lock FIRST so a concurrent `session/prompt` queues cleanly instead of
        // overwriting `cancel_tx` and silently aborting the in-flight turn!
        let mut guard = entry.session.lock().await;
        // Acquire `cancel_tx` lock BEFORE decrementing `queued_prompts` so there is NEVER a window
        // where `cancel()` sees both `cancel_tx == None` and `queued_prompts == 0`!
        let cancel_rx = {
            let mut cancel_slot = entry.cancel_tx.lock().await;
            entry
                .queued_prompts
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            let pre_cancelled = entry
                .pending_cancel
                .swap(false, std::sync::atomic::Ordering::SeqCst);
            let (cancel_tx, cancel_rx) = watch::channel(pre_cancelled);
            *cancel_slot = Some(cancel_tx);
            cancel_rx
        };

        // Record `TurnStarted` BEFORE execution so a crash/SIGKILL mid-turn is detected & repaired!
        let persisted_before = entry
            .persisted_block_count
            .load(std::sync::atomic::Ordering::SeqCst);
        let preview = prompt
            .lines()
            .next()
            .unwrap_or("")
            .chars()
            .take(80)
            .collect::<String>();
        {
            let j = self.journal.clone();
            let sid = guard.id.clone();
            let pv = preview.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let _ = j.record_turn_started(&sid, &pv);
            })
            .await;
        }

        let res = guard
            .run_prompt_with_images_cancellable(prompt, images, event_tx, Some(cancel_rx))
            .await;

        *entry.cancel_tx.lock().await = None;
        entry
            .pending_cancel
            .store(false, std::sync::atomic::Ordering::SeqCst);

        // Persist O(1) delta blocks (or `Compacted` marker if a rewind occurred) off Tokio workers!
        let had_rewind = res.as_ref().map(|s| s.rewinds > 0).unwrap_or(true);
        let snap = guard.context_snapshot().await;
        let new_block_count = snap.blocks.len();
        let sid_j = guard.id.clone();
        let cwd_j = guard.config.cwd.clone();
        let created_j = entry.created_at;
        let model_j = guard.config.model.clone();
        let mode_j = guard.config.repl_mode;
        let journal = self.journal.clone();
        let write_ok = tokio::task::spawn_blocking(move || {
            journal.record_turn_delta(
                &sid_j,
                &cwd_j,
                created_j,
                &model_j,
                mode_j,
                &preview,
                persisted_before,
                had_rewind,
                &snap,
            )
        })
        .await
        .map(|r| r.is_ok())
        .unwrap_or(false);
        if write_ok {
            entry
                .persisted_block_count
                .store(new_block_count, std::sync::atomic::Ordering::SeqCst);
        }
        res
    }

    pub async fn context_items(&self, session_id: &str) -> Result<Vec<ContextItem>> {
        let entry = self.get(session_id).await?;
        let guard = entry.session.lock().await;
        Ok(guard.context_items().await)
    }

    /// Fire cancellation immediately without acquiring the `AgentSession` mutex.
    /// Only latches `pending_cancel` if a prompt is already queued (calling cancel while idle is a no-op!).
    pub async fn cancel(&self, session_id: &str) -> bool {
        if let Ok(entry) = self.get(session_id).await {
            let guard = entry.cancel_tx.lock().await;
            if let Some(tx) = guard.as_ref() {
                let _ = tx.send(true);
                return true;
            }
            if entry
                .queued_prompts
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0
            {
                entry
                    .pending_cancel
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                return true;
            }
        }
        false
    }

    /// Inject a live user steering message into an active (or parked-yield) session without blocking!
    pub async fn steer(&self, session_id: &str, text: String) -> Result<()> {
        let entry = self.get(session_id).await?;
        entry.steer.push(text).await;
        Ok(())
    }

    /// List all background jobs belonging strictly to `session_id` (non-blocking, late-attach safe).
    pub async fn list_jobs(&self, session_id: &str) -> Result<Vec<JobSnapshot>> {
        let entry = self.get(session_id).await?;
        Ok(entry.jobs.list().await)
    }

    /// Kill a specific background job belonging strictly to `session_id` without blocking on turns.
    pub async fn kill_job(&self, session_id: &str, job_id: &str) -> Result<JobSnapshot> {
        let entry = self.get(session_id).await?;
        entry.jobs.kill(job_id).await
    }

    /// Snapshot active announced background jobs and running subagents for ACP v2 `state_update`.
    pub async fn active_background(
        &self,
        session_id: &str,
    ) -> Result<(Vec<JobSnapshot>, Vec<SubagentSnapshot>)> {
        let entry = self.get(session_id).await?;
        let jobs = entry.jobs.active_announced_snapshots().await;
        let agents = entry.subagents.active_snapshots().await;
        Ok((jobs, agents))
    }

    /// Subscribe to session-scoped lifecycle events (jobs and subagents) surviving across turns.
    pub async fn subscribe_session_events(
        &self,
        session_id: &str,
    ) -> Result<broadcast::Receiver<AgentEvent>> {
        let entry = self.get(session_id).await?;
        Ok(entry.lifecycle_tx.subscribe())
    }

    /// Subscribe to ACP v2 background-job output chunks (kept isolated from lifecycle events).
    pub async fn subscribe_session_chunks(
        &self,
        session_id: &str,
    ) -> Result<broadcast::Receiver<AgentEvent>> {
        let entry = self.get(session_id).await?;
        Ok(entry.chunk_tx.subscribe())
    }

    /// List all child subagents belonging strictly to `session_id` (non-blocking, late-attach safe).
    pub async fn list_subagents(&self, session_id: &str) -> Result<Vec<SubagentSnapshot>> {
        let entry = self.get(session_id).await?;
        Ok(entry.subagents.list().await)
    }

    /// Cancel a specific child subagent belonging strictly to `session_id` without blocking on the parent turn.
    pub async fn cancel_subagent(
        &self,
        session_id: &str,
        agent_id: &str,
    ) -> Result<SubagentControlResult> {
        let entry = self.get(session_id).await?;
        Ok(entry.subagents.cancel_child(agent_id).await)
    }

    /// Steer a specific child subagent belonging strictly to `session_id` without blocking on the parent turn.
    pub async fn steer_subagent(
        &self,
        session_id: &str,
        agent_id: &str,
        text: String,
    ) -> Result<SubagentControlResult> {
        let entry = self.get(session_id).await?;
        Ok(entry.subagents.steer_child(agent_id, text).await)
    }

    pub async fn eval_direct(
        &self,
        session_id: &str,
        code: &str,
        timeout_ms: Option<u64>,
    ) -> Result<EvalOutput> {
        let entry = self.get(session_id).await?;
        let mut guard = entry.session.lock().await;
        guard.eval_direct(code, timeout_ms).await
    }

    pub async fn context_stats(&self, session_id: &str) -> Result<ContextStats> {
        let entry = self.get(session_id).await?;
        let guard = entry.session.lock().await;
        Ok(guard.context_stats().await)
    }

    pub async fn repl_mode(&self, session_id: &str) -> Result<ReplMode> {
        let entry = self.get(session_id).await?;
        let mode = *entry.repl_mode.read().await;
        Ok(mode)
    }

    pub async fn set_model(&self, session_id: &str, model: &str) -> Result<SessionInfo> {
        let entry = self.get(session_id).await?;
        let mut guard = entry.session.lock().await;
        guard.set_model(model).await;
        Ok(SessionInfo {
            session_id: guard.id.clone(),
            model: guard.config.model.clone(),
            repl_mode: guard.config.repl_mode,
            cwd: guard.config.cwd.clone(),
        })
    }

    pub async fn set_repl_mode(&self, session_id: &str, mode: ReplMode) -> Result<SessionInfo> {
        let entry = self.get(session_id).await?;
        let mut guard = entry.session.lock().await;
        guard.set_repl_mode(mode).await?;
        *entry.repl_mode.write().await = guard.config.repl_mode;
        Ok(SessionInfo {
            session_id: guard.id.clone(),
            model: guard.config.model.clone(),
            repl_mode: guard.config.repl_mode,
            cwd: guard.config.cwd.clone(),
        })
    }

    pub async fn list_live_sessions(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.sessions.lock().await.keys().cloned().collect();
        ids.sort();
        ids
    }

    pub fn list_persisted_sessions(&self) -> Vec<SessionMeta> {
        self.journal.list()
    }

    pub async fn close_session(&self, session_id: &str) -> bool {
        let removed = self.sessions.lock().await.remove(session_id);
        if let Some(entry) = removed {
            if let Some(tx) = entry.cancel_tx.lock().await.as_ref() {
                let _ = tx.send(true);
            }
            entry.session.lock().await.shutdown().await;
            true
        } else {
            false
        }
    }

    pub async fn shutdown_all(&self) {
        let entries: Vec<Arc<ManagedSession>> = self.sessions.lock().await.drain().map(|(_, v)| v).collect();
        for entry in entries {
            if let Some(tx) = entry.cancel_tx.lock().await.as_ref() {
                let _ = tx.send(true);
            }
            entry.session.lock().await.shutdown().await;
        }
    }

    pub fn journal_dir(&self) -> Option<&Path> {
        self.journal.dir.as_deref()
    }

    async fn get(&self, session_id: &str) -> Result<Arc<ManagedSession>> {
        self.sessions
            .lock()
            .await
            .get(session_id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown session '{session_id}'"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{BlockKind, ContextManager};

    #[test]
    fn journal_delta_append_crash_repair_and_meta_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let journal = SessionJournal::new(Some(dir.path().to_path_buf()));
        let sid = "sess_delta_test";
        let cwd = dir.path().to_path_buf();
        let created_at = Utc::now();

        journal
            .record_created(&SessionMeta {
                session_id: sid.to_string(),
                cwd: cwd.clone(),
                model: "gpt-6.2-sol".to_string(),
                repl_mode: ReplMode::Python,
                created_at,
                updated_at: created_at,
                block_count: 0,
                preview: String::new(),
                journal_len: 0,
            })
            .unwrap();

        let mut ctx = ContextManager::new(128_000, 0.78, 0.90);
        // Turn 1: append 2 blocks
        journal.record_turn_started(sid, "turn one").unwrap();
        ctx.push_block(
            BlockKind::UserPrompt,
            "u1",
            vec![ContextItem::user_text("hello")],
        );
        ctx.push_block(
            BlockKind::AssistantTurn,
            "a1",
            vec![ContextItem::assistant_text("hi")],
        );
        let snap1 = ctx.snapshot();
        journal
            .record_turn_delta(
                sid,
                &cwd,
                created_at,
                "gpt-6.2-sol",
                ReplMode::Python,
                "turn one",
                0,
                false,
                &snap1,
            )
            .unwrap();

        // Turn 2: append 1 more block (delta must contain ONLY the 1 new block!)
        journal.record_turn_started(sid, "turn two").unwrap();
        ctx.push_block(
            BlockKind::UserPrompt,
            "u2",
            vec![ContextItem::user_text("second")],
        );
        let snap2 = ctx.snapshot();
        journal
            .record_turn_delta(
                sid,
                &cwd,
                created_at,
                "gpt-6.2-sol",
                ReplMode::Python,
                "turn two",
                2,
                false,
                &snap2,
            )
            .unwrap();

        // Verify .jsonl contains O(1) delta entries and .meta.json sidecar exists for O(1) list()
        let raw = std::fs::read_to_string(dir.path().join(format!("{sid}.jsonl"))).unwrap();
        assert!(raw.contains("\"blocks_appended\""));
        assert!(dir.path().join(format!("{sid}.meta.json")).is_file());
        let listed = journal.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].session_id, sid);
        assert_eq!(listed[0].block_count, 3);
        assert_eq!(listed[0].preview, "turn two");

        let loaded = journal.load(sid).unwrap();
        assert!(!loaded.repaired_interrupted_turn);
        assert_eq!(loaded.snapshot.blocks.len(), 3);

        // Simulate a hard crash (SIGKILL) right after Turn 3 started before committing!
        journal
            .record_turn_started(sid, "interrupted third turn")
            .unwrap();
        let repaired = journal.load(sid).unwrap();
        assert!(repaired.repaired_interrupted_turn);
        assert_eq!(repaired.snapshot.blocks.len(), 4);
        assert_eq!(
            repaired.snapshot.blocks.last().unwrap().label,
            "interrupted_turn_repair"
        );
        assert_eq!(repaired.on_disk_block_count, 3);

        // Simulate a torn trailing UTF-8 write without `\n` and verify both `load()` and a
        // subsequent `record_turn_delta()` recover cleanly AND persist the repair block!
        let jpath = dir.path().join(format!("{sid}.jsonl"));
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().append(true).open(&jpath).unwrap();
            f.write_all(&[b'{', b'"', 0xE2, 0x82]).unwrap(); // incomplete UTF-8 + no newline
        }
        let after_torn = journal.load(sid).unwrap();
        assert!(after_torn.repaired_interrupted_turn);
        assert_eq!(after_torn.on_disk_block_count, 3);

        // Next turn persists from `on_disk_block_count` (3), saving the repair block + new turn!
        let mut snap3 = after_torn.snapshot.clone();
        snap3.checkpoints.insert(
            "after_repair".to_string(),
            Checkpoint {
                name: "after_repair".to_string(),
                block_boundary: snap3.blocks.len(),
                created_at: Utc::now(),
            },
        );
        snap3.blocks.push(ContextBlock {
            index: snap3.blocks.len(),
            kind: BlockKind::UserPrompt,
            label: "u4".to_string(),
            items: vec![ContextItem::user_text("fourth")],
            approx_tokens: 8,
            created_at: Utc::now(),
        });
        let new_cwd = dir.path().join("moved_ws");
        journal
            .record_turn_delta(
                sid,
                &new_cwd,
                created_at,
                "gpt-6.2-sol",
                ReplMode::Python,
                "turn four",
                after_torn.on_disk_block_count,
                false,
                &snap3,
            )
            .unwrap();

        // Second reload MUST preserve the repair block, exact checkpoint boundary, and updated cwd!
        let reloaded2 = journal.load(sid).unwrap();
        assert!(!reloaded2.repaired_interrupted_turn);
        assert_eq!(reloaded2.on_disk_block_count, 5);
        assert_eq!(reloaded2.snapshot.blocks.len(), 5);
        assert_eq!(reloaded2.snapshot.blocks[3].label, "interrupted_turn_repair");
        assert_eq!(reloaded2.snapshot.checkpoints["after_repair"].block_boundary, 4);
        assert_eq!(reloaded2.meta.cwd, new_cwd);

        // Stale sidecar with mismatched `journal_len` must auto-rebuild in `list()`.
        std::fs::write(
            dir.path().join(format!("{sid}.meta.json")),
            r#"{"session_id":"sess_delta_test","cwd":"/stale","model":"old","repl_mode":"python","created_at":"2026-01-01T00:00:00Z","updated_at":"2026-01-01T00:00:00Z","block_count":1,"preview":"stale","journal_len":1}"#,
        )
        .unwrap();
        let listed2 = journal.list();
        assert_eq!(listed2[0].block_count, 5);
        assert_eq!(listed2[0].cwd, new_cwd);
    }
}
