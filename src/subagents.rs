use crate::agent::{AgentEvent, AgentSession, ForkedPrefix, StopReason};
use crate::config::{ReplMode, SeffleConfig, model_context_limit};
use crate::context::ContextManager;
use crate::llm::{ModelClient, TokenUsage};
use crate::mcp::McpManager;
use crate::wait::SteerQueue;
use crate::workspace::{PolicyAction, WorkspaceFs};
use anyhow::{Result, bail};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock, mpsc, watch};
use tokio::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentEventKind {
    Started,
    Steered,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentControlOutcome {
    Applied,
    AlreadyFinished,
    NotFound,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentControlResult {
    pub outcome: SubagentControlOutcome,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<SubagentSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentStatus {
    Running,
    Completed { stop_reason: StopReason },
    Failed { error: String },
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentSnapshot {
    pub id: String,
    #[serde(default)]
    pub parent_session_id: String,
    pub task: String,
    pub cwd: String,
    pub model: String,
    pub status: SubagentStatus,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    pub assistant_text: String,
    pub steps: usize,
    pub repl_calls: usize,
    pub usage: TokenUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentWaitResult {
    pub triggered_by: String,
    pub timed_out: bool,
    pub elapsed_ms: u64,
    pub agents: Vec<SubagentSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentYieldSpec {
    pub agent_ids: Vec<String>,
    pub timeout_ms: u64,
    pub wait_all: bool,
}

struct SubagentEntry {
    snap: SubagentSnapshot,
    cancel_tx: Option<watch::Sender<bool>>,
    steer: SteerQueue,
    usage_rolled_up: bool,
}

impl SubagentEntry {
    fn is_done(&self) -> bool {
        !matches!(self.snap.status, SubagentStatus::Running)
    }
}

/// Sub-Agents-as-Code supervisor: lets a parent REPL spawn clean-context child `AgentSession`s
/// in parallel, wait on them reactively (`wait` / `yield_until`), and synthesize their results
/// in Python/JS/Bash code. Also exposes owner-scoped lifecycle events, targeted steering, and
/// targeted cancellation for daemon/ACP clients.
#[derive(Clone)]
pub struct SubagentSupervisor {
    parent_session_id: String,
    base_config: Arc<RwLock<SeffleConfig>>,
    model: Arc<dyn ModelClient>,
    mcp: McpManager,
    workspace: WorkspaceFs,
    parent_context: Arc<Mutex<ContextManager>>,
    parent_cache_key: String,
    parent_instructions: Arc<RwLock<String>>,
    depth: usize,
    entries: Arc<RwLock<HashMap<String, Arc<Mutex<SubagentEntry>>>>>,
    state_tx: Arc<watch::Sender<u64>>,
    parent_event_tx: Arc<RwLock<Option<mpsc::UnboundedSender<AgentEvent>>>>,
    counter: Arc<std::sync::atomic::AtomicUsize>,
}

impl SubagentSupervisor {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        parent_session_id: String,
        base_config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        workspace: WorkspaceFs,
        parent_context: Arc<Mutex<ContextManager>>,
        parent_cache_key: String,
        parent_instructions: String,
        depth: usize,
    ) -> Self {
        let (state_tx, _) = watch::channel(0u64);
        Self {
            parent_session_id,
            base_config: Arc::new(RwLock::new(base_config)),
            model,
            mcp,
            workspace,
            parent_context,
            parent_cache_key,
            parent_instructions: Arc::new(RwLock::new(parent_instructions)),
            depth,
            entries: Arc::new(RwLock::new(HashMap::new())),
            state_tx: Arc::new(state_tx),
            parent_event_tx: Arc::new(RwLock::new(None)),
            counter: Arc::new(std::sync::atomic::AtomicUsize::new(1)),
        }
    }

    pub async fn set_event_tx(&self, tx: Option<mpsc::UnboundedSender<AgentEvent>>) {
        *self.parent_event_tx.write().await = tx;
    }

    async fn emit_event(&self, kind: SubagentEventKind, snapshot: SubagentSnapshot) {
        if let Some(tx) = self.parent_event_tx.read().await.as_ref() {
            let _ = tx.send(AgentEvent::SubagentEvent {
                parent_session_id: self.parent_session_id.clone(),
                kind,
                snapshot,
            });
        }
    }

    pub async fn update_parent_state(&self, config: SeffleConfig, instructions: String) {
        *self.base_config.write().await = config;
        *self.parent_instructions.write().await = instructions;
    }

    pub async fn spawn(
        &self,
        task: String,
        cwd: Option<PathBuf>,
        model_override: Option<String>,
        mode_override: Option<ReplMode>,
        max_steps: Option<usize>,
        inherit_prefix: bool,
    ) -> Result<SubagentSnapshot> {
        let base_cfg = self.base_config.read().await.clone();
        if self.depth >= base_cfg.max_subagent_depth {
            bail!(
                "subagent depth limit reached (depth={}, max={})",
                self.depth,
                base_cfg.max_subagent_depth
            );
        }
        self.workspace.check_policy(&PolicyAction::SpawnSubagent {
            task: task.clone(),
        })?;

        let id = format!(
            "agent_{}",
            self.counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        );
        let mut child_cfg = base_cfg.clone();
        if let Some(c) = cwd {
            let candidate = if c.is_absolute() {
                c
            } else {
                base_cfg.cwd.join(c)
            };
            let resolved = crate::workspace::resolve_canonical_lexical(&candidate);
            if base_cfg.sandbox_mode.is_confined() {
                let root = base_cfg
                    .cwd
                    .canonicalize()
                    .unwrap_or_else(|_| base_cfg.cwd.clone());
                if !resolved.starts_with(&root) {
                    bail!(
                        "sandbox policy denied subagent cwd outside workspace root ({}): {}",
                        root.display(),
                        resolved.display()
                    );
                }
            }
            // Store the verified canonical path so a later symlink swap cannot escalate confinement.
            child_cfg.cwd = resolved;
        }
        if let Some(m) = model_override {
            child_cfg.context_limit_tokens = model_context_limit(&m);
            child_cfg.model = m;
        }
        if let Some(mode) = mode_override {
            child_cfg.repl_mode = mode;
        }
        child_cfg.max_steps_per_turn = max_steps.unwrap_or(24).min(base_cfg.max_steps_per_turn);
        child_cfg.journal_dir = None; // Subagents are ephemeral scratch sessions
        child_cfg.trajectory_path = None;

        // Prefix-Cached Forking: capture parent's exact warm prefix BEFORE the spawning cell commits!
        let fork = if inherit_prefix {
            let snap = self.parent_context.lock().await.snapshot();
            let same_cache_profile = child_cfg.cwd == base_cfg.cwd
                && child_cfg.model == base_cfg.model
                && child_cfg.repl_mode == base_cfg.repl_mode;
            let parent_instr = self.parent_instructions.read().await.clone();
            Some(ForkedPrefix {
                snapshot: snap,
                prompt_cache_key: same_cache_profile.then(|| self.parent_cache_key.clone()),
                instructions: same_cache_profile.then_some(parent_instr),
            })
        } else {
            None
        };

        let (cancel_tx, cancel_rx) = watch::channel(false);
        let child_steer = SteerQueue::new();
        let snap = SubagentSnapshot {
            id: id.clone(),
            parent_session_id: self.parent_session_id.clone(),
            task: task.clone(),
            cwd: child_cfg.cwd.display().to_string(),
            model: child_cfg.model.clone(),
            status: SubagentStatus::Running,
            started_at: Utc::now(),
            finished_at: None,
            assistant_text: String::new(),
            steps: 0,
            repl_calls: 0,
            usage: TokenUsage::default(),
        };

        let entry = Arc::new(Mutex::new(SubagentEntry {
            snap: snap.clone(),
            cancel_tx: Some(cancel_tx),
            steer: child_steer.clone(),
            usage_rolled_up: false,
        }));
        self.entries.write().await.insert(id.clone(), entry.clone());
        self.emit_event(SubagentEventKind::Started, snap.clone()).await;

        let model = self.model.clone();
        let mcp = self.mcp.clone();
        let state_tx = self.state_tx.clone();
        let parent_event_tx = self.parent_event_tx.clone();
        let parent_sid = self.parent_session_id.clone();
        let child_depth = self.depth + 1;

        tokio::spawn(async move {
            let run_res = async {
                let mut sess = match fork {
                    Some(f) => {
                        AgentSession::create_forked_with_steer(
                            child_cfg,
                            model,
                            mcp,
                            child_depth,
                            f,
                            child_steer,
                        )
                        .await?
                    }
                    None => {
                        AgentSession::create_with_shared_steer(
                            child_cfg,
                            model,
                            mcp,
                            child_depth,
                            child_steer,
                        )
                        .await?
                    }
                };
                let summary = sess
                    .run_prompt_cancellable(&task, None, Some(cancel_rx))
                    .await;
                sess.shutdown().await;
                summary
            }
            .await;

            let (ev_kind, final_snap) = {
                let mut guard = entry.lock().await;
                guard.snap.finished_at = Some(Utc::now());
                guard.cancel_tx = None;
                let kind = match run_res {
                    Ok(summary) => {
                        guard.snap.assistant_text = summary.assistant_text;
                        guard.snap.steps = summary.steps;
                        guard.snap.repl_calls = summary.repl_calls;
                        guard.snap.usage = summary.turn_usage;
                        if summary.stop_reason == StopReason::Cancelled {
                            guard.snap.status = SubagentStatus::Cancelled;
                            SubagentEventKind::Cancelled
                        } else {
                            guard.snap.status = SubagentStatus::Completed {
                                stop_reason: summary.stop_reason,
                            };
                            SubagentEventKind::Completed
                        }
                    }
                    Err(e) => {
                        guard.snap.status = SubagentStatus::Failed {
                            error: format!("{e:#}"),
                        };
                        SubagentEventKind::Failed
                    }
                };
                (kind, guard.snap.clone())
            };
            if let Some(tx) = parent_event_tx.read().await.as_ref() {
                let _ = tx.send(AgentEvent::SubagentEvent {
                    parent_session_id: parent_sid,
                    kind: ev_kind,
                    snapshot: final_snap,
                });
            }
            let next = *state_tx.borrow() + 1;
            // Use `send_replace` so state transitions are never dropped when 0 receivers exist!
            state_tx.send_replace(next);
        });

        Ok(snap)
    }

    pub async fn list(&self) -> Vec<SubagentSnapshot> {
        let vals: Vec<Arc<Mutex<SubagentEntry>>> = self.entries.read().await.values().cloned().collect();
        let mut out = Vec::with_capacity(vals.len());
        for e in vals {
            out.push(e.lock().await.snap.clone());
        }
        out.sort_by(|a, b| a.started_at.cmp(&b.started_at));
        out
    }

    pub async fn status(&self, id: &str) -> Result<SubagentSnapshot> {
        let entry = self
            .entries
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown subagent '{id}'"))?;
        let snap = entry.lock().await.snap.clone();
        Ok(snap)
    }

    pub fn subscribe_state(&self) -> watch::Receiver<u64> {
        self.state_tx.subscribe()
    }

    pub async fn exists(&self, id: &str) -> bool {
        self.entries.read().await.contains_key(id)
    }

    pub async fn is_done(&self, id: &str) -> bool {
        let Some(entry) = self.entries.read().await.get(id).cloned() else {
            return true;
        };
        entry.lock().await.is_done()
    }

    pub async fn snapshot_many(&self, ids: &[String]) -> Vec<SubagentSnapshot> {
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Ok(s) = self.status(id).await {
                out.push(s);
            }
        }
        out
    }

    pub async fn cancel_child(&self, id: &str) -> SubagentControlResult {
        let Some(entry) = self.entries.read().await.get(id).cloned() else {
            return SubagentControlResult {
                outcome: SubagentControlOutcome::NotFound,
                message: format!("unknown subagent '{id}' in session '{}'", self.parent_session_id),
                snapshot: None,
            };
        };
        let already_done = {
            let guard = entry.lock().await;
            if guard.is_done() {
                Some(guard.snap.clone())
            } else {
                None
            }
        };
        if let Some(snap) = already_done {
            return SubagentControlResult {
                outcome: SubagentControlOutcome::AlreadyFinished,
                message: format!("subagent '{id}' has already finished"),
                snapshot: Some(snap),
            };
        }
        match self.cancel(id).await {
            Ok(snap) => SubagentControlResult {
                outcome: SubagentControlOutcome::Applied,
                message: format!("cancelled subagent '{id}'"),
                snapshot: Some(snap),
            },
            Err(e) => SubagentControlResult {
                outcome: SubagentControlOutcome::NotFound,
                message: format!("{e:#}"),
                snapshot: None,
            },
        }
    }

    pub async fn steer_child(&self, id: &str, text: String) -> SubagentControlResult {
        let Some(entry) = self.entries.read().await.get(id).cloned() else {
            return SubagentControlResult {
                outcome: SubagentControlOutcome::NotFound,
                message: format!("unknown subagent '{id}' in session '{}'", self.parent_session_id),
                snapshot: None,
            };
        };
        let (steer_queue, snap, done) = {
            let guard = entry.lock().await;
            (guard.steer.clone(), guard.snap.clone(), guard.is_done())
        };
        if done {
            return SubagentControlResult {
                outcome: SubagentControlOutcome::AlreadyFinished,
                message: format!("subagent '{id}' has already finished"),
                snapshot: Some(snap),
            };
        }
        steer_queue.push(text).await;
        self.emit_event(SubagentEventKind::Steered, snap.clone()).await;
        SubagentControlResult {
            outcome: SubagentControlOutcome::Applied,
            message: format!("queued steering for subagent '{id}'"),
            snapshot: Some(snap),
        }
    }

    pub async fn cancel(&self, id: &str) -> Result<SubagentSnapshot> {
        let entry = self
            .entries
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown subagent '{id}'"))?;
        let mut rx = self.state_tx.subscribe();
        {
            let mut guard = entry.lock().await;
            if let Some(tx) = guard.cancel_tx.take() {
                let _ = tx.send(true);
            }
        }
        // Wait briefly for child `shutdown()` so callers get accurate final status (not stale `Running`).
        let deadline = Instant::now() + Duration::from_secs(2);
        while !entry.lock().await.is_done() {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            if tokio::time::timeout(deadline - now, rx.changed())
                .await
                .is_err()
            {
                break;
            }
        }
        let snap = entry.lock().await.snap.clone();
        Ok(snap)
    }

    pub async fn cancel_all(&self) {
        let ids: Vec<String> = self.entries.read().await.keys().cloned().collect();
        let futs = ids.into_iter().map(|id| async move {
            let _ = self.cancel(&id).await;
        });
        futures_util::future::join_all(futs).await;
    }

    /// Collect token usage from all finished/failed/cancelled subagents that hasn't yet been
    /// rolled up into the parent's `turn_usage` & `cumulative_usage` (exactly once per child).
    pub async fn take_unaccounted_usage(&self) -> TokenUsage {
        let mut total = TokenUsage::default();
        let entries: Vec<Arc<Mutex<SubagentEntry>>> =
            self.entries.read().await.values().cloned().collect();
        for entry in entries {
            let mut guard = entry.lock().await;
            if guard.is_done() && !guard.usage_rolled_up {
                total.add_assign(&guard.snap.usage);
                guard.usage_rolled_up = true;
            }
        }
        total
    }

    pub async fn wait(
        &self,
        agent_ids: &[String],
        timeout_ms: u64,
        wait_all: bool,
    ) -> Result<SubagentWaitResult> {
        if agent_ids.is_empty() {
            bail!("agents.wait requires at least one agent id");
        }
        let watched: Vec<(String, Arc<Mutex<SubagentEntry>>)> = {
            let map = self.entries.read().await;
            let mut v = Vec::with_capacity(agent_ids.len());
            for id in agent_ids {
                let e = map
                    .get(id)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("unknown subagent id '{id}'"))?;
                v.push((id.clone(), e));
            }
            v
        };

        let start = Instant::now();
        let mut rx = self.state_tx.subscribe();

        if let Some(res) = check_agents_done(&watched, wait_all, start).await {
            return Ok(res);
        }

        let deadline = start + Duration::from_millis(timeout_ms);
        loop {
            let now = Instant::now();
            if now >= deadline {
                return Ok(SubagentWaitResult {
                    triggered_by: "timeout".to_string(),
                    timed_out: true,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    agents: snap_agents(&watched).await,
                });
            }
            match tokio::time::timeout(deadline - now, rx.changed()).await {
                Ok(Ok(())) => {
                    if let Some(res) = check_agents_done(&watched, wait_all, start).await {
                        return Ok(res);
                    }
                }
                _ => {
                    return Ok(SubagentWaitResult {
                        triggered_by: "timeout".to_string(),
                        timed_out: true,
                        elapsed_ms: start.elapsed().as_millis() as u64,
                        agents: snap_agents(&watched).await,
                    });
                }
            }
        }
    }

    /// Canonical `agents.*` HostBridge dispatcher (`agents.wait` & `agents.yield_until` route via `WakeMux`).
    pub async fn dispatch_bridge(&self, method: &str, params: &Value) -> Result<Value> {
        match method {
            "agents.spawn" => {
                let task = params
                    .get("task")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("agents.spawn requires 'task'"))?
                    .to_string();
                let cwd = params
                    .get("cwd")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from);
                let model = params
                    .get("model")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let mode = match params
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    Some(m) => Some(m.parse::<ReplMode>().map_err(anyhow::Error::msg)?),
                    None => None,
                };
                let max_steps = params
                    .get("max_steps")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize);
                let inherit_prefix = params
                    .get("inherit_prefix")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Ok(serde_json::to_value(
                    self.spawn(task, cwd, model, mode, max_steps, inherit_prefix)
                        .await?,
                )?)
            }
            "agents.status" => {
                let id = params
                    .get("id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("agents.status requires 'id'"))?;
                Ok(serde_json::to_value(self.status(id).await?)?)
            }
            "agents.list" => Ok(serde_json::to_value(self.list().await)?),
            "agents.cancel" => {
                let id = params
                    .get("id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("agents.cancel requires 'id'"))?;
                Ok(serde_json::to_value(self.cancel(id).await?)?)
            }
            other => bail!("unknown agents bridge method '{other}'"),
        }
    }
}

async fn check_agents_done(
    watched: &[(String, Arc<Mutex<SubagentEntry>>)],
    wait_all: bool,
    start: Instant,
) -> Option<SubagentWaitResult> {
    let mut done_count = 0usize;
    for (_, e) in watched {
        if e.lock().await.is_done() {
            done_count += 1;
        }
    }
    let ready = if wait_all {
        done_count == watched.len()
    } else {
        done_count > 0
    };
    if ready {
        Some(SubagentWaitResult {
            triggered_by: if wait_all {
                "all_completed".to_string()
            } else {
                "completed".to_string()
            },
            timed_out: false,
            elapsed_ms: start.elapsed().as_millis() as u64,
            agents: snap_agents(watched).await,
        })
    } else {
        None
    }
}

async fn snap_agents(watched: &[(String, Arc<Mutex<SubagentEntry>>)]) -> Vec<SubagentSnapshot> {
    let mut out = Vec::with_capacity(watched.len());
    for (_, e) in watched {
        out.push(e.lock().await.snap.clone());
    }
    out
}
