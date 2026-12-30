use crate::config::{ReplMode, SeffleConfig, model_context_limit};
use crate::context::{
    BlockKind, ContextManager, ContextSnapshot, ContextStats, RewindReport, RewindTarget,
};
use crate::jobs::{JobEventKind, JobSnapshot, JobSupervisor};
use crate::llm::{
    ContextItem, ImageAttachment, ModelClient, ModelRequest, ModelStreamEvent, ModelTurnOutput,
    TokenUsage,
};
use crate::mcp::McpManager;
use crate::prompt::{build_instructions, format_wake_event, truncate_label};
use crate::repl::{EvalOutput, HostBridge, OutputFormatMetrics, ReplBackend, spawn_repl_with_sandbox};
use crate::sandbox::SandboxMode;
use crate::subagents::{SubagentEventKind, SubagentSnapshot, SubagentSupervisor};
use crate::wait::{SteerQueue, WaitSpec, WakeMux, WakeResult};
use crate::workspace::{
    AllowAllPolicy, PolicyEngine, ReadOnlyPolicy, WorkspaceBoundaryPolicy, WorkspaceFs,
};
use anyhow::{Result, bail};
use async_trait::async_trait;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{Mutex, RwLock, broadcast, mpsc, watch};

/// Maximum private JSON size stored by opt-in `ctx.save_vars(names)` per session (256 KiB).
const MAX_SAVED_VARS_BYTES: usize = 256 * 1024;
const MAX_SAVED_VARS_COUNT: usize = 64;
const MAX_DETAILED_CELL_OPS: usize = 24;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservedCellOp {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub duration_ms: u64,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CellOpsSummary {
    pub total_ops: usize,
    pub operations: Vec<ObservedCellOp>,
    pub counts_by_kind: BTreeMap<String, usize>,
    pub truncated_ops: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionKind {
    ExplicitRewind,
    ExplicitCompact,
    AutoHardCompact,
    OverflowRecovery,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionEvent {
    pub kind: CompactionKind,
    pub step: usize,
    pub target_label: String,
    pub collapsed_blocks: usize,
    pub estimated_tokens_freed: isize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff_usage: Option<TokenUsage>,
    pub handoff_latency_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_request_input_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_request_cached_input_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_request_uncached_input_tokens: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OutputTruncationStats {
    pub repl_cells_total: usize,
    pub truncated_cells: usize,
    pub raw_output_bytes: usize,
    pub sent_output_bytes: usize,
    pub truncated_bytes: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TimingBreakdown {
    pub llm_requests: usize,
    pub llm_total_ms: u64,
    /// Sum of time-to-first-streamed-content (ms) across requests that emitted stream deltas.
    pub llm_ttft_total_ms: u64,
    pub llm_ttft_samples: usize,
    /// Sum of `(request_ms - ttft_ms)` across requests with TTFT.
    pub llm_stream_body_ms: u64,
    /// Total time spent executing REPL cells (kept separate from model request time).
    pub repl_exec_total_ms: u64,
    /// Number of tool-calling inspection/execution rounds in the turn.
    pub inspection_rounds: usize,
}

impl TimingBreakdown {
    pub fn record_llm_request(&mut self, request_ms: u64, ttft_ms: Option<u64>) {
        self.llm_requests += 1;
        self.llm_total_ms += request_ms;
        if let Some(t) = ttft_ms {
            let clamped = t.min(request_ms);
            self.llm_ttft_total_ms += clamped;
            self.llm_ttft_samples += 1;
            self.llm_stream_body_ms += request_ms.saturating_sub(clamped);
        }
    }
}

impl OutputTruncationStats {
    pub fn record(&mut self, m: &OutputFormatMetrics) {
        self.repl_cells_total += 1;
        if m.was_truncated {
            self.truncated_cells += 1;
        }
        self.raw_output_bytes += m.raw_bytes;
        self.sent_output_bytes += m.sent_bytes;
        self.truncated_bytes += m.truncated_bytes;
    }
}

struct CellOpCollector {
    call_id: String,
    step: usize,
    summary: CellOpsSummary,
    event_tx: Option<mpsc::UnboundedSender<AgentEvent>>,
}

impl CellOpCollector {
    fn new(
        call_id: String,
        step: usize,
        event_tx: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Self {
        Self {
            call_id,
            step,
            summary: CellOpsSummary::default(),
            event_tx,
        }
    }

    fn record(&mut self, op: ObservedCellOp) {
        self.summary.total_ops += 1;
        *self
            .summary
            .counts_by_kind
            .entry(op.kind.clone())
            .or_insert(0) += 1;
        if self.summary.operations.len() < MAX_DETAILED_CELL_OPS {
            self.summary.operations.push(op.clone());
            if let Some(tx) = &self.event_tx {
                let _ = tx.send(AgentEvent::ReplOpObserved {
                    call_id: self.call_id.clone(),
                    step: self.step,
                    op,
                });
            }
        } else {
            self.summary.truncated_ops += 1;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    MaxSteps,
    Cancelled,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CellTelemetry {
    pub output_metrics: OutputFormatMetrics,
    /// Estimated tokens in the output shown to the model (~sent_bytes / 4; labeled as estimate).
    pub estimated_sent_tokens: usize,
    /// Estimated remaining context headroom (labeled as estimate).
    pub estimated_context_remaining_tokens: usize,
    pub context_limit_tokens: usize,
    pub context_utilization: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TextDelta { delta: String },
    ReasoningDelta { delta: String },
    /// Emitted when a transient mid-stream failure triggers a retry so consumers clear partial output.
    StreamReset,
    ReplStarted { call_id: String, step: usize, code: String },
    /// Structured host-observed operation inside a batched REPL cell (zero tokens added to model).
    ReplOpObserved { call_id: String, step: usize, op: ObservedCellOp },
    ReplFinished {
        call_id: String,
        step: usize,
        output: EvalOutput,
        #[serde(default)]
        ops: CellOpsSummary,
        #[serde(default)]
        telemetry: CellTelemetry,
    },
    ContextRewound { report: RewindReport },
    YieldWaiting { spec: WaitSpec },
    YieldWoke { result: WakeResult },
    SteeringInjected { text: String },
    JobEvent {
        session_id: String,
        kind: JobEventKind,
        snapshot: JobSnapshot,
    },
    /// Streamed output chunk for an announced background job (consumed by ACP v2 clients).
    JobOutputChunk {
        session_id: String,
        job_id: String,
        stream: String,
        data: String,
    },
    SubagentEvent {
        parent_session_id: String,
        kind: SubagentEventKind,
        snapshot: SubagentSnapshot,
    },
    TurnCompleted { summary: TurnSummary },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnSummary {
    pub session_id: String,
    pub stop_reason: StopReason,
    pub assistant_text: String,
    pub steps: usize,
    pub repl_calls: usize,
    pub rewinds: usize,
    pub duration_ms: u64,
    pub turn_usage: TokenUsage,
    pub cumulative_usage: TokenUsage,
    #[serde(default)]
    pub compaction_events: Vec<CompactionEvent>,
    #[serde(default)]
    pub truncation_stats: OutputTruncationStats,
    #[serde(default)]
    pub timing: TimingBreakdown,
}

/// Thin prefix router delegating each capability family to its owning module.
/// Offloads synchronous filesystem I/O onto `spawn_blocking`, threads cooperative `cancel_rx`,
/// handles opt-in bounded JSON var persistence, and observes host-bridge ops for ACP clients.
struct SessionBridge {
    session_id: String,
    journal_dir: Option<PathBuf>,
    workspace: WorkspaceFs,
    context: Arc<Mutex<ContextManager>>,
    jobs: JobSupervisor,
    subagents: SubagentSupervisor,
    wake_mux: WakeMux,
    mcp: McpManager,
    active_cancel: Arc<RwLock<Option<watch::Receiver<bool>>>>,
    cell_observer: Arc<Mutex<Option<CellOpCollector>>>,
}

#[async_trait]
impl HostBridge for SessionBridge {
    async fn call(&self, method: &str, params: Value) -> Result<Value> {
        let t0 = Instant::now();
        let cancel_rx = self.active_cancel.read().await.clone();
        let res = if method.starts_with("fs.") {
            let ws = self.workspace.clone();
            let m = method.to_string();
            let p = params.clone();
            tokio::task::spawn_blocking(move || ws.dispatch_bridge(&m, &p))
                .await
                .map_err(|e| anyhow::anyhow!("fs bridge join error: {e}"))?
        } else if method == "ctx.save_vars" {
            save_selected_vars(self.journal_dir.as_deref(), &self.session_id, &params)
        } else if method == "ctx.saved_vars" {
            list_saved_vars(self.journal_dir.as_deref(), &self.session_id)
        } else if method.starts_with("ctx.") {
            self.context.lock().await.dispatch_bridge(method, &params)
        } else if matches!(
            method,
            "wait.wait"
                | "wait.yield_until"
                | "jobs.wait"
                | "jobs.yield_until"
                | "agents.wait"
                | "agents.yield_until"
        ) {
            self.wake_mux
                .dispatch_bridge(method, &params, cancel_rx)
                .await
        } else if method.starts_with("jobs.") {
            self.jobs.dispatch_bridge(method, &params, cancel_rx).await
        } else if method.starts_with("agents.") {
            self.subagents.dispatch_bridge(method, &params).await
        } else if method.starts_with("mcp.") {
            self.mcp
                .dispatch_bridge(method, &params, &self.workspace)
                .await
        } else {
            bail!("unknown host bridge method '{method}'")
        };

        if let Some(obs) = build_observed_op(method, &params, &res, t0.elapsed().as_millis() as u64)
        {
            if let Some(collector) = self.cell_observer.lock().await.as_mut() {
                collector.record(obs);
            }
        }
        res
    }
}

fn build_observed_op(
    method: &str,
    params: &Value,
    res: &Result<Value>,
    duration_ms: u64,
) -> Option<ObservedCellOp> {
    // Only record meaningful observable actions (exclude noisy wait polling internals).
    let (kind, paths, mut detail) = match method {
        "fs.read" => (
            "read",
            params
                .get("path")
                .and_then(|v| v.as_str())
                .map(|s| vec![s.to_string()])
                .unwrap_or_default(),
            None,
        ),
        "fs.write" => (
            "write",
            params
                .get("path")
                .and_then(|v| v.as_str())
                .map(|s| vec![s.to_string()])
                .unwrap_or_default(),
            None,
        ),
        "fs.edit" => (
            "edit",
            params
                .get("path")
                .and_then(|v| v.as_str())
                .map(|s| vec![s.to_string()])
                .unwrap_or_default(),
            None,
        ),
        "fs.apply_patch" => {
            let patch = params.get("patch").and_then(|v| v.as_str()).unwrap_or("");
            ("apply_patch", extract_patch_paths(patch), None)
        }
        "fs.grep" => (
            "grep",
            params
                .get("path")
                .and_then(|v| v.as_str())
                .map(|s| vec![s.to_string()])
                .unwrap_or_default(),
            params
                .get("pattern")
                .and_then(|v| v.as_str())
                .map(|p| truncate_label(p, 64)),
        ),
        "fs.glob" => (
            "glob",
            params
                .get("path")
                .and_then(|v| v.as_str())
                .map(|s| vec![s.to_string()])
                .unwrap_or_default(),
            params
                .get("pattern")
                .and_then(|v| v.as_str())
                .map(|p| truncate_label(p, 64)),
        ),
        "jobs.run" => (
            "run",
            params
                .get("cwd")
                .and_then(|v| v.as_str())
                .map(|s| vec![s.to_string()])
                .unwrap_or_default(),
            params
                .get("command")
                .and_then(|v| v.as_str())
                .map(|c| truncate_label(c, 80)),
        ),
        "jobs.spawn" => (
            "job_spawn",
            params
                .get("cwd")
                .and_then(|v| v.as_str())
                .map(|s| vec![s.to_string()])
                .unwrap_or_default(),
            params
                .get("command")
                .and_then(|v| v.as_str())
                .map(|c| truncate_label(c, 80)),
        ),
        "agents.spawn" => (
            "agent_spawn",
            Vec::new(),
            params
                .get("task")
                .and_then(|v| v.as_str())
                .map(|t| truncate_label(t, 80)),
        ),
        "mcp.call" => {
            let srv = params.get("server").and_then(|v| v.as_str()).unwrap_or("?");
            let tool = params.get("tool").and_then(|v| v.as_str()).unwrap_or("?");
            ("mcp_call", Vec::new(), Some(format!("{srv}.{tool}")))
        }
        "mcp.spawn" => {
            let srv = params.get("server").and_then(|v| v.as_str()).unwrap_or("?");
            let tool = params.get("tool").and_then(|v| v.as_str()).unwrap_or("?");
            ("mcp_spawn", Vec::new(), Some(format!("{srv}.{tool}")))
        }
        _ => return None,
    };

    let (ok, error) = match res {
        Ok(val) => {
            if method == "jobs.run" {
                let completed = val.get("completed").and_then(|v| v.as_bool()).unwrap_or(false);
                let code = val.get("exit_code").and_then(|v| v.as_i64());
                let running = val.get("running").and_then(|v| v.as_bool()).unwrap_or(false);
                if completed {
                    if code == Some(0) {
                        (true, None)
                    } else {
                        let code_str = code
                            .map(|c| format!("exit code {c}"))
                            .unwrap_or_else(|| "non-zero exit".to_string());
                        if let Some(d) = detail.as_mut() {
                            d.push_str(&format!(" ({code_str})"));
                        }
                        (false, Some(code_str))
                    }
                } else if running {
                    if let Some(d) = detail.as_mut() {
                        d.push_str(" (still running)");
                    }
                    (true, None)
                } else {
                    (false, Some("killed/timed out".to_string()))
                }
            } else {
                (true, None)
            }
        }
        Err(e) => (false, Some(truncate_label(&format!("{e:#}"), 120))),
    };

    Some(ObservedCellOp {
        kind: kind.to_string(),
        paths,
        detail,
        duration_ms,
        ok,
        error,
    })
}

fn extract_patch_paths(patch: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in patch.lines() {
        let p = line
            .strip_prefix("*** Update File: ")
            .or_else(|| line.strip_prefix("*** Add File: "))
            .or_else(|| line.strip_prefix("*** Delete File: "))
            .or_else(|| line.strip_prefix("*** Move to: "));
        if let Some(raw) = p {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && !paths.iter().any(|x| x == trimmed) {
                paths.push(trimmed.to_string());
            }
        }
    }
    paths
}

fn vars_file_path(journal_dir: Option<&Path>, session_id: &str) -> Option<PathBuf> {
    let dir = journal_dir?;
    let safe: String = session_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    if safe.is_empty() {
        return None;
    }
    Some(dir.join(format!("{safe}.vars.json")))
}

fn save_selected_vars(
    journal_dir: Option<&Path>,
    session_id: &str,
    params: &Value,
) -> Result<Value> {
    let Some(path) = vars_file_path(journal_dir, session_id) else {
        bail!("ctx.save_vars requires persistent session journaling (not disabled via --no-journal)");
    };
    let incoming = params
        .get("vars")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let mut skipped: Vec<String> = params
        .get("skipped")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    // Load existing saved vars map so incremental `ctx.save_vars(["idx"])` merges cleanly.
    let mut merged: serde_json::Map<String, Value> = std::fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.get("vars").and_then(|m| m.as_object()).cloned())
        .unwrap_or_default();

    let mut saved = Vec::new();
    for (k, v) in incoming {
        if merged.len() >= MAX_SAVED_VARS_COUNT && !merged.contains_key(&k) {
            skipped.push(format!("{k} (max {MAX_SAVED_VARS_COUNT} saved vars reached)"));
            continue;
        }
        let mut candidate = merged.clone();
        candidate.insert(k.clone(), v.clone());
        let doc = json!({
            "version": 1,
            "updated_at": Utc::now().to_rfc3339(),
            "vars": candidate,
        });
        let encoded = serde_json::to_vec(&doc)?;
        if encoded.len() > MAX_SAVED_VARS_BYTES {
            skipped.push(format!("{k} (exceeds {MAX_SAVED_VARS_BYTES}-byte saved vars cap)"));
            continue;
        }
        merged.insert(k.clone(), v);
        saved.push(k);
    }

    let final_doc = json!({
        "version": 1,
        "updated_at": Utc::now().to_rfc3339(),
        "vars": merged,
    });
    let bytes = serde_json::to_vec(&final_doc)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("vars.tmp");
    crate::sandbox::write_file_nofollow(&tmp, &bytes)?;
    std::fs::rename(&tmp, &path)?;

    saved.sort();
    skipped.sort();
    Ok(json!({
        "saved": saved,
        "skipped": skipped,
        "total_saved_vars": merged.len(),
        "bytes": bytes.len(),
        "max_bytes": MAX_SAVED_VARS_BYTES,
    }))
}

fn list_saved_vars(journal_dir: Option<&Path>, session_id: &str) -> Result<Value> {
    let Some(path) = vars_file_path(journal_dir, session_id) else {
        return Ok(json!({ "enabled": false, "names": [], "bytes": 0 }));
    };
    let Ok(raw) = std::fs::read(&path) else {
        return Ok(json!({ "enabled": true, "names": [], "bytes": 0 }));
    };
    let bytes = raw.len();
    match serde_json::from_slice::<Value>(&raw) {
        Ok(val) => {
            let mut names: Vec<String> = val
                .get("vars")
                .and_then(|v| v.as_object())
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default();
            names.sort();
            Ok(json!({
                "enabled": true,
                "names": names,
                "bytes": bytes,
                "updated_at": val.get("updated_at"),
            }))
        }
        Err(_) => Ok(json!({
            "enabled": true,
            "names": [],
            "bytes": bytes,
            "corrupt": true,
        })),
    }
}

/// Warm KV-cache prefix inherited by a forked child sub-agent (`agents.spawn(..., inherit_prefix=True)`).
pub struct ForkedPrefix {
    pub snapshot: ContextSnapshot,
    /// Shared OpenAI `prompt_cache_key` (parent's key) so forked children route to the same GPU replica.
    pub prompt_cache_key: Option<String>,
    /// Verbatim parent system instructions so the shared prefix stays byte-identical.
    pub instructions: Option<String>,
}

pub struct AgentSession {
    pub id: String,
    prompt_cache_key: String,
    pub config: SeffleConfig,
    model: Arc<dyn ModelClient>,
    workspace: WorkspaceFs,
    context: Arc<Mutex<ContextManager>>,
    jobs: JobSupervisor,
    subagents: SubagentSupervisor,
    wake_mux: WakeMux,
    mcp: McpManager,
    repl: Box<dyn ReplBackend>,
    instructions: String,
    steer: SteerQueue,
    lifecycle_tx: broadcast::Sender<AgentEvent>,
    chunk_tx: broadcast::Sender<AgentEvent>,
    active_cancel: Arc<RwLock<Option<watch::Receiver<bool>>>>,
    cell_observer: Arc<Mutex<Option<CellOpCollector>>>,
}

impl AgentSession {
    pub async fn create(config: SeffleConfig, model: Arc<dyn ModelClient>) -> Result<Self> {
        let mcp = McpManager::register_lazy_in_cwd_with_sandbox(
            &config.mcp_servers,
            Some(config.cwd.clone()),
            config.sandbox_mode,
        );
        Self::create_with_shared(config, model, mcp, 0).await
    }

    pub async fn create_with_shared(
        config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        depth: usize,
    ) -> Result<Self> {
        Self::create_with_shared_steer(config, model, mcp, depth, SteerQueue::new()).await
    }

    pub async fn create_with_shared_steer(
        config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        depth: usize,
        steer: SteerQueue,
    ) -> Result<Self> {
        let id = format!("sess_{}", uuid::Uuid::new_v4().simple());
        Self::build_internal(id, config, model, mcp, depth, None, None, steer).await
    }

    pub async fn create_forked(
        config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        depth: usize,
        fork: ForkedPrefix,
    ) -> Result<Self> {
        Self::create_forked_with_steer(config, model, mcp, depth, fork, SteerQueue::new()).await
    }

    pub async fn create_forked_with_steer(
        config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        depth: usize,
        fork: ForkedPrefix,
        steer: SteerQueue,
    ) -> Result<Self> {
        let id = format!("sess_{}", uuid::Uuid::new_v4().simple());
        Self::build_internal(id, config, model, mcp, depth, None, Some(fork), steer).await
    }

    pub async fn restore_from_snapshot(
        id: String,
        config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        snapshot: ContextSnapshot,
    ) -> Result<Self> {
        Self::build_internal(id, config, model, mcp, 0, Some(snapshot), None, SteerQueue::new())
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_internal(
        id: String,
        mut config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        depth: usize,
        snapshot: Option<ContextSnapshot>,
        fork: Option<ForkedPrefix>,
        steer: SteerQueue,
    ) -> Result<Self> {
        // Normalize `cwd` to a canonical absolute path once so relative `--cwd .` never breaks
        // WorkspaceBoundaryPolicy, Landlock/Seatbelt, git-root discovery, or journal replay.
        config.cwd = crate::workspace::resolve_canonical_lexical(&config.cwd);
        if let Some(root) = &config.instruction_root {
            let validated = crate::prompt::resolve_instruction_root(&config.cwd, Some(root))?;
            config.instruction_root = Some(validated);
        }
        if !config.mcp_servers.is_empty() {
            mcp.register_more(&config.mcp_servers).await;
        }
        let policy: Arc<dyn PolicyEngine> = match config.sandbox_mode {
            SandboxMode::ReadOnly => Arc::new(ReadOnlyPolicy),
            SandboxMode::WorkspaceWrite => {
                Arc::new(WorkspaceBoundaryPolicy::new(config.cwd.clone()))
            }
            SandboxMode::DangerFullAccess => {
                if config.sandbox_writes_to_cwd {
                    Arc::new(WorkspaceBoundaryPolicy::new(config.cwd.clone()))
                } else {
                    Arc::new(AllowAllPolicy)
                }
            }
        };
        let workspace = WorkspaceFs::new_with_trust(
            config.cwd.clone(),
            policy,
            config.trust_repo_env,
        );
        let jobs = JobSupervisor::with_workspace(workspace.clone())
            .with_sandbox(config.sandbox_mode);
        let mut repl = spawn_repl_with_sandbox(
            config.repl_mode,
            &config.cwd,
            config.trust_repo_env,
            config.sandbox_mode,
        )
        .await?;
        let mut ctx_mgr = ContextManager::new(
            config.context_limit_tokens,
            config.soft_compact_ratio,
            config.hard_compact_ratio,
        );

        let mut prompt_cache_key = id.clone();
        let mut inherited_instructions: Option<String> = None;

        if let Some(f) = fork {
            let mut snap = f.snapshot;
            snap.cumulative_usage = TokenUsage::default();
            let had_prefix = !snap.blocks.is_empty();
            ctx_mgr.restore_snapshot(snap);
            if had_prefix {
                ctx_mgr.checkpoint("fork_boundary");
                ctx_mgr.push_block(
                    BlockKind::Handoff,
                    "forked_subagent",
                    vec![ContextItem::developer_text(
                        "[seffle:forked_subagent] Forked from parent session's warm KV-cache prefix. Your REPL process starts fresh (parent in-memory variables and `out[n]` are not inherited). Focus strictly on your assigned subtask.",
                    )],
                );
            }
            if let Some(key) = f.prompt_cache_key {
                prompt_cache_key = key;
            }
            inherited_instructions = f.instructions;
        } else if let Some(snap) = snapshot {
            let had_history = !snap.blocks.is_empty();
            let already_marked = snap
                .blocks
                .last()
                .is_some_and(|b| b.label == "session_restored");
            ctx_mgr.restore_snapshot(snap);

            // Opt-in recovery of explicitly saved JSON REPL vars (never fails transcript restore!).
            let vars_note = if let Some(vpath) =
                vars_file_path(config.journal_dir.as_deref(), &id).filter(|p| p.is_file())
            {
                match std::fs::read(&vpath)
                    .ok()
                    .filter(|b| b.len() <= MAX_SAVED_VARS_BYTES)
                    .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                    .and_then(|v| v.get("vars").and_then(|m| m.as_object()).cloned())
                {
                    Some(map) if !map.is_empty() => match repl.restore_vars(&map).await {
                        Ok(rep) => {
                            let mut parts = Vec::new();
                            if !rep.restored.is_empty() {
                                parts.push(format!(
                                    "restored saved JSON vars: [{}]",
                                    rep.restored.join(", ")
                                ));
                            }
                            if !rep.skipped.is_empty() {
                                parts.push(format!("skipped: [{}]", rep.skipped.join(", ")));
                            }
                            if parts.is_empty() {
                                String::new()
                            } else {
                                format!(" Opt-in REPL state: {}.", parts.join("; "))
                            }
                        }
                        Err(e) => format!(
                            " Opt-in saved REPL vars skipped (restore failed: {}).",
                            truncate_label(&format!("{e:#}"), 80)
                        ),
                    },
                    Some(_) => String::new(),
                    None => " Saved REPL vars file was corrupt or oversized and was skipped; transcript recovery is intact.".to_string(),
                }
            } else {
                String::new()
            };

            if had_history && !already_marked {
                ctx_mgr.push_block(
                    BlockKind::Handoff,
                    "session_restored",
                    vec![ContextItem::developer_text(format!(
                        "[seffle:session_restored] Conversation history was restored from the session journal; the REPL process restarted cleanly so prior in-memory variables and `out[n]` were cleared.{vars_note}"
                    ))],
                );
            }
        }

        let context = Arc::new(Mutex::new(ctx_mgr));
        let (lifecycle_tx, _) = broadcast::channel(512);
        let (chunk_tx, _) = broadcast::channel(256);
        jobs.set_session_context(id.clone(), lifecycle_tx.clone(), chunk_tx.clone())
            .await;
        let mcp_names = mcp.configured_server_names().await;
        let instructions = inherited_instructions
            .unwrap_or_else(|| build_instructions(&config, &workspace, &mcp_names));
        let subagents = SubagentSupervisor::new(
            id.clone(),
            config.clone(),
            model.clone(),
            mcp.clone(),
            workspace.clone(),
            context.clone(),
            prompt_cache_key.clone(),
            instructions.clone(),
            depth,
        );
        subagents.set_lifecycle_tx(lifecycle_tx.clone()).await;
        let wake_mux = WakeMux::new(jobs.clone(), subagents.clone(), mcp.clone(), steer.clone());

        Ok(Self {
            id,
            prompt_cache_key,
            config,
            model,
            workspace,
            context,
            jobs,
            subagents,
            wake_mux,
            mcp,
            repl,
            instructions,
            steer,
            lifecycle_tx,
            chunk_tx,
            active_cancel: Arc::new(RwLock::new(None)),
            cell_observer: Arc::new(Mutex::new(None)),
        })
    }

    pub fn steer_queue(&self) -> SteerQueue {
        self.steer.clone()
    }

    pub fn jobs_handle(&self) -> JobSupervisor {
        self.jobs.clone()
    }

    pub fn subagents_handle(&self) -> SubagentSupervisor {
        self.subagents.clone()
    }

    pub fn lifecycle_sender(&self) -> broadcast::Sender<AgentEvent> {
        self.lifecycle_tx.clone()
    }

    pub fn chunk_sender(&self) -> broadcast::Sender<AgentEvent> {
        self.chunk_tx.clone()
    }

    pub fn subscribe_lifecycle(&self) -> broadcast::Receiver<AgentEvent> {
        self.lifecycle_tx.subscribe()
    }

    pub fn instructions(&self) -> &str {
        &self.instructions
    }

    pub async fn context_stats(&self) -> ContextStats {
        self.context.lock().await.stats()
    }

    pub async fn context_snapshot(&self) -> ContextSnapshot {
        self.context.lock().await.snapshot()
    }

    pub async fn context_items(&self) -> Vec<ContextItem> {
        self.context.lock().await.to_items()
    }

    pub async fn set_model(&mut self, model: impl Into<String>) {
        self.config.model = model.into();
        let limit = model_context_limit(&self.config.model);
        self.config.context_limit_tokens = limit;
        self.context.lock().await.set_context_limit(limit);
        self.subagents
            .update_parent_state(self.config.clone(), self.instructions.clone())
            .await;
    }

    pub async fn set_repl_mode(&mut self, mode: ReplMode) -> Result<()> {
        if self.config.repl_mode == mode {
            return Ok(());
        }
        self.repl = spawn_repl_with_sandbox(
            mode,
            &self.config.cwd,
            self.config.trust_repo_env,
            self.config.sandbox_mode,
        )
        .await?;
        self.config.repl_mode = mode;
        let mcp_names = self.mcp.configured_server_names().await;
        self.instructions = build_instructions(&self.config, &self.workspace, &mcp_names);
        self.subagents
            .update_parent_state(self.config.clone(), self.instructions.clone())
            .await;
        Ok(())
    }

    pub async fn shutdown(&mut self) {
        self.subagents.cancel_all().await;
        self.mcp.cancel_all_tasks().await;
        self.jobs.kill_all().await;
        self.repl.shutdown().await;
    }

    fn make_bridge(&self) -> Arc<dyn HostBridge> {
        Arc::new(SessionBridge {
            session_id: self.id.clone(),
            journal_dir: self.config.journal_dir.clone(),
            workspace: self.workspace.clone(),
            context: self.context.clone(),
            jobs: self.jobs.clone(),
            subagents: self.subagents.clone(),
            wake_mux: self.wake_mux.clone(),
            mcp: self.mcp.clone(),
            active_cancel: self.active_cancel.clone(),
            cell_observer: self.cell_observer.clone(),
        })
    }

    pub async fn eval_direct(&mut self, code: &str, timeout_ms: Option<u64>) -> Result<EvalOutput> {
        let bridge = self.make_bridge();
        let out = self
            .repl
            .eval(
                code,
                timeout_ms.unwrap_or(self.config.default_eval_timeout_ms),
                bridge,
            )
            .await?;
        self.context.lock().await.clear_pending_op();
        self.wake_mux.clear_pending_yield().await;
        Ok(out)
    }

    pub async fn run_prompt(
        &mut self,
        prompt: &str,
        event_tx: Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<TurnSummary> {
        self.run_prompt_with_images_cancellable(prompt, Vec::new(), event_tx, None)
            .await
    }

    pub async fn run_prompt_cancellable(
        &mut self,
        prompt: &str,
        event_tx: Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel_rx: Option<watch::Receiver<bool>>,
    ) -> Result<TurnSummary> {
        self.run_prompt_with_images_cancellable(prompt, Vec::new(), event_tx, cancel_rx)
            .await
    }

    /// Core agent loop: lean, readable, cooperatively cancellable, steerable, cache-aware.
    pub async fn run_prompt_with_images_cancellable(
        &mut self,
        prompt: &str,
        images: Vec<ImageAttachment>,
        event_tx: Option<mpsc::UnboundedSender<AgentEvent>>,
        mut cancel_rx: Option<watch::Receiver<bool>>,
    ) -> Result<TurnSummary> {
        let started = Instant::now();
        *self.active_cancel.write().await = cancel_rx.clone();
        self.jobs.set_turn_event_tx(event_tx.clone()).await;
        self.subagents.set_event_tx(event_tx.clone()).await;
        self.push_initial_prompt(prompt, images).await;
        let bridge = self.make_bridge();

        let mut steps = 0usize;
        let mut repl_calls = 0usize;
        let mut rewinds = 0usize;
        let mut turn_usage = TokenUsage::default();
        let mut compaction_events: Vec<CompactionEvent> = Vec::new();
        let mut pending_next_req_compactions: Vec<usize> = Vec::new();
        let mut truncation_stats = OutputTruncationStats::default();
        let mut timing = TimingBreakdown::default();
        let mut final_text = String::new();
        let mut stop_reason = StopReason::MaxSteps;
        let mut turn_state: Option<String> = None;

        let loop_res: Result<()> = async {
            for step in 0..self.config.max_steps_per_turn {
                if is_cancelled(&cancel_rx) {
                    stop_reason = StopReason::Cancelled;
                    break;
                }
                // Run hard-budget compaction BEFORE draining fresh steering so live user
                // redirects are never collapsed before the model sees them!
                if let Some(ev) = self
                    .maybe_hard_compact(step, &mut turn_usage, &event_tx, &mut cancel_rx)
                    .await
                {
                    rewinds += 1;
                    turn_state = None;
                    pending_next_req_compactions.push(compaction_events.len());
                    compaction_events.push(ev);
                }
                if self.drain_steering(&event_tx).await > 0 {
                    turn_state = None;
                }

                steps += 1;
                let mut step_started = Instant::now();
                let model_res = self
                    .request_model_step(&turn_state, &event_tx, &mut cancel_rx, true)
                    .await;
                let (opt_out, ttft_ms) = match model_res {
                    Ok(pair) => pair,
                    Err(e) if is_context_overflow_error(&e) => {
                        let ov_start = Instant::now();
                        let manifest = self.repl.memory_manifest(&[]).await.unwrap_or_default();
                        let compacted = self.context.lock().await.force_overflow_compact(&manifest);
                        if let Some(report) = compacted {
                            rewinds += 1;
                            turn_state = None;
                            pending_next_req_compactions.push(compaction_events.len());
                            compaction_events.push(CompactionEvent {
                                kind: CompactionKind::OverflowRecovery,
                                step,
                                target_label: report.target_label.clone(),
                                collapsed_blocks: report.collapsed_blocks,
                                estimated_tokens_freed: report.net_tokens_freed,
                                handoff_usage: None,
                                handoff_latency_ms: ov_start.elapsed().as_millis() as u64,
                                next_request_input_tokens: None,
                                next_request_cached_input_tokens: None,
                                next_request_uncached_input_tokens: None,
                            });
                            if let Some(tx) = &event_tx {
                                let _ = tx.send(AgentEvent::ContextRewound { report });
                            }
                            step_started = Instant::now();
                            self.request_model_step(&turn_state, &event_tx, &mut cancel_rx, true)
                                .await?
                        } else {
                            return Err(e);
                        }
                    }
                    Err(e) => return Err(e),
                };
                let Some(model_out) = opt_out else {
                    stop_reason = StopReason::Cancelled;
                    break;
                };
                let llm_ms = step_started.elapsed().as_millis() as u64;
                timing.record_llm_request(llm_ms, ttft_ms);
                let stream_body_ms = ttft_ms.map(|t| llm_ms.saturating_sub(t.min(llm_ms)));
                turn_state = model_out.turn_state.clone();
                turn_usage.add_assign(&model_out.usage);
                self.context.lock().await.record_usage(&model_out.usage);

                // Backfill observed next-request cache/input stats for any compaction that preceded this call.
                for idx in pending_next_req_compactions.drain(..) {
                    if let Some(ev) = compaction_events.get_mut(idx) {
                        ev.next_request_input_tokens = Some(model_out.usage.input_tokens);
                        ev.next_request_cached_input_tokens =
                            Some(model_out.usage.cached_input_tokens);
                        ev.next_request_uncached_input_tokens =
                            Some(model_out.usage.uncached_input_tokens());
                    }
                }

                if model_out.tool_calls.is_empty() {
                    final_text = model_out.assistant_text.clone();
                    if !model_out.output_items.is_empty() {
                        self.context.lock().await.push_block(
                            BlockKind::AssistantTurn,
                            format!("assistant_step_{step}"),
                            model_out.output_items,
                        );
                    }
                    self.log_trajectory(json!({
                        "ts": Utc::now().to_rfc3339(), "session_id": self.id, "step": step,
                        "kind": "final", "llm_ms": llm_ms, "ttft_ms": ttft_ms,
                        "stream_body_ms": stream_body_ms, "usage": model_out.usage,
                        "uncached_input": model_out.usage.uncached_input_tokens(),
                        "assistant_chars": final_text.len(),
                        "compaction_events": &compaction_events,
                        "truncation_stats": &truncation_stats,
                        "timing": &timing,
                    }))
                    .await;
                    if self.drain_steering(&event_tx).await > 0 {
                        final_text.clear();
                        turn_state = None;
                        continue;
                    }
                    stop_reason = StopReason::EndTurn;
                    break;
                }

                timing.inspection_rounds += 1;
                let repl_round_started = Instant::now();
                let Some((tool_outputs, step_logs, any_failed)) = self
                    .execute_tool_calls(
                        step,
                        &model_out,
                        &bridge,
                        &event_tx,
                        &mut cancel_rx,
                        &mut truncation_stats,
                    )
                    .await
                else {
                    timing.repl_exec_total_ms += repl_round_started.elapsed().as_millis() as u64;
                    let _ = self.repl.reset().await;
                    let surviving_jobs = self.jobs.active_summary().await;
                    let jobs_note = if surviving_jobs.is_empty() {
                        String::new()
                    } else {
                        format!(" Surviving background jobs: {}.", surviving_jobs.join(", "))
                    };
                    let interrupted_preview = model_out
                        .tool_calls
                        .first()
                        .map(|c| {
                            format!(
                                " Interrupted cell preview (filesystem/external side effects may have already run): `{}`.",
                                truncate_label(&c.code, 120)
                            )
                        })
                        .unwrap_or_default();
                    self.context.lock().await.push_block(
                        BlockKind::Handoff,
                        "repl_reset",
                        vec![ContextItem::developer_text(format!(
                            "[seffle:repl_reset] REPL worker was restarted after cancellation; prior in-memory variables and `out[n]` were cleared.{interrupted_preview}{jobs_note}"
                        ))],
                    );
                    stop_reason = StopReason::Cancelled;
                    break;
                };
                let repl_round_ms = repl_round_started.elapsed().as_millis() as u64;
                timing.repl_exec_total_ms += repl_round_ms;
                repl_calls += model_out.tool_calls.len();
                self.rollup_subagent_usage(&mut turn_usage).await;

                let (rewound_report, rewound_ev) = self
                    .commit_turn_or_rewind(
                        step,
                        model_out.output_items,
                        tool_outputs,
                        any_failed,
                        &event_tx,
                    )
                    .await?;
                if let Some(ev) = rewound_ev {
                    rewinds += 1;
                    turn_state = None;
                    pending_next_req_compactions.push(compaction_events.len());
                    compaction_events.push(ev);
                }

                self.log_trajectory(json!({
                    "ts": Utc::now().to_rfc3339(), "session_id": self.id, "step": step,
                    "kind": "tool_step", "llm_ms": llm_ms, "ttft_ms": ttft_ms,
                    "stream_body_ms": stream_body_ms, "repl_round_ms": repl_round_ms,
                    "usage": model_out.usage,
                    "uncached_input": model_out.usage.uncached_input_tokens(),
                    "repl_calls": step_logs, "rewind": rewound_report,
                    "truncation_stats": &truncation_stats,
                }))
                .await;

                if !self.handle_reactive_yield(&event_tx, &cancel_rx).await? {
                    stop_reason = StopReason::Cancelled;
                    break;
                }
                self.rollup_subagent_usage(&mut turn_usage).await;
            }

            if is_cancelled(&cancel_rx) {
                stop_reason = StopReason::Cancelled;
            }

            // If we hit `max_steps_per_turn` without a final answer (and at least one step ran),
            // spend ONE tool-free summary turn on the warm cached prefix so capped agents/subagents
            // never return empty text! Only commit the `[seffle:step_cap]` request block on success
            // so cancelled/failed summaries never leave a dangling developer prompt in history.
            if steps > 0
                && stop_reason == StopReason::MaxSteps
                && final_text.trim().is_empty()
                && !is_cancelled(&cancel_rx)
            {
                let cap_prompt = ContextItem::developer_text(
                    "[seffle:step_cap] Step limit reached; tools are disabled for this final response. Summarize concisely what was accomplished, files modified, verification results, and any remaining items.",
                );
                let sum_started = Instant::now();
                match self
                    .request_model_step_with_extra(
                        &turn_state,
                        &event_tx,
                        &mut cancel_rx,
                        false,
                        Some(cap_prompt.clone()),
                    )
                    .await
                {
                    Ok((Some(sum_out), sum_ttft)) => {
                        let sum_llm_ms = sum_started.elapsed().as_millis() as u64;
                        timing.record_llm_request(sum_llm_ms, sum_ttft);
                        let sum_stream_body_ms =
                            sum_ttft.map(|t| sum_llm_ms.saturating_sub(t.min(sum_llm_ms)));
                        turn_usage.add_assign(&sum_out.usage);
                        self.context.lock().await.record_usage(&sum_out.usage);
                        for idx in pending_next_req_compactions.drain(..) {
                            if let Some(ev) = compaction_events.get_mut(idx) {
                                ev.next_request_input_tokens = Some(sum_out.usage.input_tokens);
                                ev.next_request_cached_input_tokens =
                                    Some(sum_out.usage.cached_input_tokens);
                                ev.next_request_uncached_input_tokens =
                                    Some(sum_out.usage.uncached_input_tokens());
                            }
                        }
                        final_text = sum_out.assistant_text.clone();
                        {
                            let mut ctx = self.context.lock().await;
                            ctx.push_block(
                                BlockKind::Handoff,
                                "step_cap_summary_request",
                                vec![cap_prompt],
                            );
                            if !sum_out.output_items.is_empty() {
                                ctx.push_block(
                                    BlockKind::AssistantTurn,
                                    "step_cap_summary",
                                    sum_out.output_items,
                                );
                            }
                        }
                        self.log_trajectory(json!({
                            "ts": Utc::now().to_rfc3339(), "session_id": self.id, "step": steps,
                            "kind": "final", "step_cap_summary": true,
                            "llm_ms": sum_llm_ms, "ttft_ms": sum_ttft,
                            "stream_body_ms": sum_stream_body_ms, "usage": sum_out.usage,
                            "uncached_input": sum_out.usage.uncached_input_tokens(),
                            "assistant_chars": final_text.len(),
                            "compaction_events": &compaction_events,
                            "truncation_stats": &truncation_stats,
                            "timing": &timing,
                        }))
                        .await;
                    }
                    Ok((None, _)) => {
                        stop_reason = StopReason::Cancelled;
                    }
                    Err(_) => {}
                }
            }
            Ok(())
        }
        .await;

        // Unified cancellation tree: propagate parent cancel immediately to all running subagents!
        if stop_reason == StopReason::Cancelled {
            self.subagents.cancel_all().await;
        }
        self.rollup_subagent_usage(&mut turn_usage).await;
        self.jobs.set_turn_event_tx(None).await;
        self.subagents.set_event_tx(None).await;
        *self.active_cancel.write().await = None;
        loop_res?;

        let summary = TurnSummary {
            session_id: self.id.clone(),
            stop_reason,
            assistant_text: final_text,
            steps,
            repl_calls,
            rewinds,
            duration_ms: started.elapsed().as_millis() as u64,
            turn_usage,
            cumulative_usage: self.context.lock().await.cumulative_usage().clone(),
            compaction_events,
            truncation_stats,
            timing,
        };
        if let Some(tx) = &event_tx {
            let _ = tx.send(AgentEvent::TurnCompleted {
                summary: summary.clone(),
            });
        }
        Ok(summary)
    }

    async fn push_initial_prompt(&self, prompt: &str, images: Vec<ImageAttachment>) {
        let mut ctx = self.context.lock().await;
        ctx.clear_pending_op();
        let mut user_items = Vec::with_capacity(1 + images.len());
        if !prompt.is_empty() || images.is_empty() {
            user_items.push(ContextItem::user_text(prompt));
        }
        for img in images {
            user_items.push(ContextItem::user_image(img.mime_type, img.data_base64));
        }
        ctx.push_block(
            BlockKind::UserPrompt,
            truncate_label(prompt, 48),
            user_items,
        );
        drop(ctx);
        self.wake_mux.clear_pending_yield().await;
    }

    async fn inject_steering_messages(
        &self,
        msgs: Vec<String>,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> usize {
        let mut injected = 0usize;
        for msg in msgs {
            let trimmed = msg.trim();
            if trimmed.is_empty() {
                continue;
            }
            self.context.lock().await.push_block(
                BlockKind::Steering,
                format!("steer: {}", truncate_label(trimmed, 40)),
                vec![ContextItem::user_text(trimmed)],
            );
            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::SteeringInjected {
                    text: trimmed.to_string(),
                });
            }
            injected += 1;
        }
        injected
    }

    async fn drain_steering(&self, event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>) -> usize {
        let msgs = self.steer.drain().await;
        self.inject_steering_messages(msgs, event_tx).await
    }

    async fn rollup_subagent_usage(&self, turn_usage: &mut TokenUsage) {
        let sub_usage = self.subagents.take_unaccounted_usage().await;
        if sub_usage.total_tokens > 0 || sub_usage.input_tokens > 0 || sub_usage.output_tokens > 0 {
            turn_usage.add_assign(&sub_usage);
            self.context.lock().await.record_extra_usage(&sub_usage);
        }
    }

    async fn maybe_hard_compact(
        &mut self,
        step: usize,
        turn_usage: &mut TokenUsage,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel_rx: &mut Option<watch::Receiver<bool>>,
    ) -> Option<CompactionEvent> {
        let should_compact = {
            let ctx = self.context.lock().await;
            let stats = ctx.stats();
            stats.hard_compact_required && stats.block_count > 2 && ctx.has_collapsible_history()
        };
        if !should_compact {
            return None;
        }
        let started = Instant::now();
        let manifest = self.repl.memory_manifest(&[]).await.unwrap_or_default();

        // Spend ONE cache-warm, tool-free model turn to write a lossless handoff summary
        // (decisions, modified files, constraints, next steps) instead of losing state to
        // mechanical block labels! Falls back cleanly if the model call fails or returns empty.
        let (model_summary, handoff_usage) = self
            .generate_compaction_handoff(&manifest, turn_usage, cancel_rx)
            .await;

        // Never destructively compact history if the user cancelled during handoff generation!
        if is_cancelled(cancel_rx) {
            return None;
        }

        let report = match model_summary {
            Some(summary) => self
                .context
                .lock()
                .await
                .apply_hard_compact_with_summary(summary, &manifest),
            None => self.context.lock().await.maybe_hard_compact(&manifest),
        };
        if let Some(report) = report {
            let ev = CompactionEvent {
                kind: CompactionKind::AutoHardCompact,
                step,
                target_label: report.target_label.clone(),
                collapsed_blocks: report.collapsed_blocks,
                estimated_tokens_freed: report.net_tokens_freed,
                handoff_usage,
                handoff_latency_ms: started.elapsed().as_millis() as u64,
                next_request_input_tokens: None,
                next_request_cached_input_tokens: None,
                next_request_uncached_input_tokens: None,
            };
            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::ContextRewound { report });
            }
            return Some(ev);
        }
        None
    }

    async fn generate_compaction_handoff(
        &self,
        repl_manifest: &str,
        turn_usage: &mut TokenUsage,
        cancel_rx: &mut Option<watch::Receiver<bool>>,
    ) -> (Option<String>, Option<TokenUsage>) {
        let (mut input_items, cache_breakpoint_indices) =
            self.context.lock().await.to_items_with_breakpoints();
        input_items.push(ContextItem::developer_text(format!(
            "[seffle:hard_compact_handoff] Context window is nearly full. Write a concise, lossless handoff summary so work can continue seamlessly after older steps are collapsed. Include:\n1. Key findings, decisions, and user/steering constraints\n2. Files read, modified, or created and their exact state\n3. Active jobs/subagents and remaining next steps\nLive REPL variables that will persist:\n{repl_manifest}\nDo NOT call tools."
        )));

        // Keep identical `reasoning_effort`, `verbosity`, `instructions`, and `tools` schema
        // (with `tool_choice: none`) so this request hits 100% of the warm KV-cache prefix!
        let req = ModelRequest {
            session_id: self.id.clone(),
            prompt_cache_key: Some(self.prompt_cache_key.clone()),
            model: self.config.model.clone(),
            instructions: self.instructions.clone(),
            input: input_items,
            cache_breakpoint_indices,
            tool_format: self.config.tool_format,
            repl_mode: self.config.repl_mode,
            reasoning_effort: self.config.reasoning_effort.clone(),
            verbosity: self.config.verbosity.clone(),
            turn_state: None,
            allow_tools: false,
        };
        match wait_cancellable(self.model.complete(req, None), cancel_rx).await {
            Some(Ok(out)) => {
                turn_usage.add_assign(&out.usage);
                self.context.lock().await.record_extra_usage(&out.usage);
                let trimmed = out.assistant_text.trim().to_string();
                let summary = (!trimmed.is_empty()).then_some(trimmed);
                (summary, Some(out.usage))
            }
            _ => (None, None),
        }
    }

    async fn request_model_step(
        &self,
        turn_state: &Option<String>,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel_rx: &mut Option<watch::Receiver<bool>>,
        allow_tools: bool,
    ) -> Result<(Option<ModelTurnOutput>, Option<u64>)> {
        self.request_model_step_with_extra(turn_state, event_tx, cancel_rx, allow_tools, None)
            .await
    }

    async fn request_model_step_with_extra(
        &self,
        turn_state: &Option<String>,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel_rx: &mut Option<watch::Receiver<bool>>,
        allow_tools: bool,
        extra_item: Option<ContextItem>,
    ) -> Result<(Option<ModelTurnOutput>, Option<u64>)> {
        let req_started = Instant::now();
        let (mut input_items, cache_breakpoint_indices) =
            self.context.lock().await.to_items_with_breakpoints();
        if let Some(extra) = extra_item {
            input_items.push(extra);
        }
        let (m_tx, mut m_rx) = mpsc::unbounded_channel();
        let ev_clone = event_tx.clone();
        let forward_task = tokio::spawn(async move {
            let mut first_stream_ms: Option<u64> = None;
            while let Some(ev) = m_rx.recv().await {
                match ev {
                    ModelStreamEvent::TextDelta(delta) => {
                        if first_stream_ms.is_none() && !delta.is_empty() {
                            first_stream_ms = Some(req_started.elapsed().as_millis() as u64);
                        }
                        if let Some(tx) = &ev_clone {
                            let _ = tx.send(AgentEvent::TextDelta { delta });
                        }
                    }
                    ModelStreamEvent::ReasoningDelta(delta) => {
                        if first_stream_ms.is_none() && !delta.is_empty() {
                            first_stream_ms = Some(req_started.elapsed().as_millis() as u64);
                        }
                        if let Some(tx) = &ev_clone {
                            let _ = tx.send(AgentEvent::ReasoningDelta { delta });
                        }
                    }
                    ModelStreamEvent::StreamReset => {
                        first_stream_ms = None;
                        if let Some(tx) = &ev_clone {
                            let _ = tx.send(AgentEvent::StreamReset);
                        }
                    }
                    ModelStreamEvent::ToolCallDelta { .. } => {
                        if first_stream_ms.is_none() {
                            first_stream_ms = Some(req_started.elapsed().as_millis() as u64);
                        }
                    }
                }
            }
            first_stream_ms
        });

        let req = ModelRequest {
            session_id: self.id.clone(),
            prompt_cache_key: Some(self.prompt_cache_key.clone()),
            model: self.config.model.clone(),
            instructions: self.instructions.clone(),
            input: input_items,
            cache_breakpoint_indices,
            tool_format: self.config.tool_format,
            repl_mode: self.config.repl_mode,
            reasoning_effort: self.config.reasoning_effort.clone(),
            verbosity: self.config.verbosity.clone(),
            turn_state: turn_state.clone(),
            allow_tools,
        };

        let out = match wait_cancellable(self.model.complete(req, Some(m_tx)), cancel_rx).await {
            Some(res) => Some(res?),
            None => {
                forward_task.abort();
                None
            }
        };
        let ttft_ms = forward_task.await.ok().flatten();
        Ok((out, ttft_ms))
    }

    async fn execute_tool_calls(
        &mut self,
        step: usize,
        model_out: &ModelTurnOutput,
        bridge: &Arc<dyn HostBridge>,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel_rx: &mut Option<watch::Receiver<bool>>,
        truncation_stats: &mut OutputTruncationStats,
    ) -> Option<(Vec<ContextItem>, Vec<Value>, bool)> {
        let mut outputs = Vec::new();
        let mut logs = Vec::new();
        let mut any_failed = false;

        for call in &model_out.tool_calls {
            if is_cancelled(cancel_rx) {
                return None;
            }
            if let Some(parse_err) = &call.parse_error {
                any_failed = true;
                outputs.push(ContextItem::tool_result(
                    &call.call_id,
                    format!("[tool_call_error]\n{parse_err}"),
                    call.is_custom,
                ));
                logs.push(json!({ "call_id": call.call_id, "parse_error": parse_err }));
                continue;
            }

            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::ReplStarted {
                    call_id: call.call_id.clone(),
                    step,
                    code: call.code.clone(),
                });
            }

            // Install a fresh per-cell observer so ACP/daemon clients get structured progress for
            // every host-observed operation inside this batched REPL cell!
            *self.cell_observer.lock().await = Some(CellOpCollector::new(
                call.call_id.clone(),
                step,
                event_tx.clone(),
            ));

            let timeout_ms = call
                .timeout_ms
                .unwrap_or(self.config.default_eval_timeout_ms);
            let eval_res = match wait_cancellable(
                self.repl.eval(&call.code, timeout_ms, bridge.clone()),
                cancel_rx,
            )
            .await
            {
                Some(Ok(out)) => out,
                Some(Err(e)) => {
                    let _ = self.repl.reset().await;
                    EvalOutput {
                        cell_index: 0,
                        stdout: String::new(),
                        stderr: String::new(),
                        value: None,
                        error: Some(format!("REPL execution error: {e:#}")),
                        duration_ms: 0,
                        timed_out: false,
                        state_lost: true,
                    }
                }
                None => {
                    *self.cell_observer.lock().await = None;
                    return None;
                }
            };

            let ops_summary = self
                .cell_observer
                .lock()
                .await
                .take()
                .map(|c| c.summary)
                .unwrap_or_default();

            if eval_res.error.is_some() || eval_res.timed_out || eval_res.state_lost {
                any_failed = true;
            }

            let (warn, ctx_stats) = {
                let ctx = self.context.lock().await;
                (ctx.budget_warning(), ctx.stats())
            };
            let (formatted, fmt_metrics) = eval_res.format_for_model_with_metrics(
                self.config.repl_mode,
                self.config.max_output_chars,
                warn.as_deref(),
            );
            truncation_stats.record(&fmt_metrics);
            let estimated_sent_tokens = fmt_metrics.sent_bytes.div_ceil(4);
            let estimated_context_remaining_tokens = ctx_stats
                .context_limit_tokens
                .saturating_sub(ctx_stats.estimated_context_tokens);
            let telemetry = CellTelemetry {
                output_metrics: fmt_metrics.clone(),
                estimated_sent_tokens,
                estimated_context_remaining_tokens,
                context_limit_tokens: ctx_stats.context_limit_tokens,
                context_utilization: ctx_stats.utilization_ratio as f64,
            };
            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::ReplFinished {
                    call_id: call.call_id.clone(),
                    step,
                    output: eval_res.clone(),
                    ops: ops_summary.clone(),
                    telemetry,
                });
            }
            logs.push(json!({
                "call_id": call.call_id, "cell_index": eval_res.cell_index,
                "code_chars": call.code.len(), "code": call.code,
                "output_chars": formatted.len(),
                "raw_output_bytes": fmt_metrics.raw_bytes,
                "sent_output_bytes": fmt_metrics.sent_bytes,
                "truncated_bytes": fmt_metrics.truncated_bytes,
                "was_truncated": fmt_metrics.was_truncated,
                "duration_ms": eval_res.duration_ms,
                "timed_out": eval_res.timed_out, "state_lost": eval_res.state_lost,
                "has_error": eval_res.error.is_some(),
                "ops_count": ops_summary.total_ops,
            }));
            outputs.push(ContextItem::tool_result(
                &call.call_id,
                formatted,
                call.is_custom,
            ));
        }
        Some((outputs, logs, any_failed))
    }

    async fn collect_step_footers(&self, step: usize) -> Vec<String> {
        let mut footers = Vec::new();
        // Passive `[seffle:bg_done]` footer: surface newly completed background jobs, subagents,
        // and async MCP tasks once per foreground step (skipped when `yield_until` is staged so
        // `WakeMux` delivers the wake event without duplicates; strictly append-only for KV cache).
        if !self.wake_mux.has_pending_yield().await {
            let mut bg_notices = self.jobs.drain_newly_finished_notices().await;
            bg_notices.extend(self.subagents.drain_newly_finished_notices().await);
            bg_notices.extend(self.mcp.drain_newly_finished_notices().await);
            if !bg_notices.is_empty() {
                footers.push(format!("[seffle:bg_done] {}", bg_notices.join(" · ")));
            }
        }
        // Turn-local late step-budget warning (append-only so KV-cache prefixes stay immutable;
        // counts model steps once even with multi-call steps).
        let remaining_tool_steps = self.config.max_steps_per_turn.saturating_sub(step + 1);
        let warn_step_budget = (remaining_tool_steps == 4 && self.config.max_steps_per_turn > 4)
            || (remaining_tool_steps == 1 && self.config.max_steps_per_turn >= 2);
        if warn_step_budget {
            let plural = if remaining_tool_steps == 1 {
                "step"
            } else {
                "steps"
            };
            footers.push(format!(
                "[seffle:step_budget] {remaining_tool_steps} tool {plural} remaining in this turn; prioritize final verification or wrap up."
            ));
        }
        footers
    }

    async fn commit_turn_or_rewind(
        &mut self,
        step: usize,
        mut model_items: Vec<ContextItem>,
        mut tool_outputs: Vec<ContextItem>,
        any_failed: bool,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<(Option<RewindReport>, Option<CompactionEvent>)> {
        if any_failed {
            let discarded_ctx = self.context.lock().await.take_pending_op().is_some();
            let discarded_yield = self.wake_mux.take_pending_yield().await.is_some();
            if discarded_ctx || discarded_yield {
                let mut notes = Vec::new();
                if discarded_ctx {
                    notes.push("staged ctx.rewind/compact");
                }
                if discarded_yield {
                    notes.push("staged yield_until");
                }
                if let Some(ContextItem::ToolResult { output, .. }) = tool_outputs.last_mut() {
                    output.push_str(&format!(
                        "\n[seffle:notice] {} was discarded because this cell raised an error.",
                        notes.join(" and ")
                    ));
                }
            }
        }
        let step_footers = self.collect_step_footers(step).await;
        let pending_op = self.context.lock().await.take_pending_op();
        if let Some(op) = pending_op {
            let started = Instant::now();
            let comp_kind = match op.target {
                RewindTarget::CompactAll => CompactionKind::ExplicitCompact,
                _ => CompactionKind::ExplicitRewind,
            };
            let mut manifest = self
                .repl
                .memory_manifest(&op.keep_vars)
                .await
                .unwrap_or_default();
            let active_jobs = self.jobs.active_summary().await;
            if !active_jobs.is_empty() {
                manifest.push_str("\n- active background jobs: ");
                manifest.push_str(&active_jobs.join(", "));
            }
            for f in &step_footers {
                manifest.push('\n');
                manifest.push_str(f);
            }
            let report = self.context.lock().await.apply_rewind(op, &manifest)?;
            let ev = CompactionEvent {
                kind: comp_kind,
                step,
                target_label: report.target_label.clone(),
                collapsed_blocks: report.collapsed_blocks,
                estimated_tokens_freed: report.net_tokens_freed,
                handoff_usage: None,
                handoff_latency_ms: started.elapsed().as_millis() as u64,
                next_request_input_tokens: None,
                next_request_cached_input_tokens: None,
                next_request_uncached_input_tokens: None,
            };
            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::ContextRewound {
                    report: report.clone(),
                });
            }
            Ok((Some(report), Some(ev)))
        } else {
            if !step_footers.is_empty() {
                if let Some(ContextItem::ToolResult { output, .. }) = tool_outputs.last_mut() {
                    for f in &step_footers {
                        output.push('\n');
                        output.push_str(f);
                    }
                }
            }
            model_items.extend(tool_outputs);
            self.context.lock().await.push_block(
                BlockKind::ToolExchange,
                format!("repl_step_{step}"),
                model_items,
            );
            Ok((None, None))
        }
    }

    /// Unified reactive yield across jobs, subagents, timer, live user steering, and cancel.
    /// Returns `Ok(false)` if cancelled while parked.
    async fn handle_reactive_yield(
        &self,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel_rx: &Option<watch::Receiver<bool>>,
    ) -> Result<bool> {
        let Some(spec) = self.wake_mux.take_pending_yield().await else {
            return Ok(true);
        };
        if let Some(tx) = event_tx {
            let _ = tx.send(AgentEvent::YieldWaiting { spec: spec.clone() });
        }
        let wake_res = self.wake_mux.wait(&spec, cancel_rx.clone(), true).await?;
        // Always emit `YieldWoke` (including on cancel) so ACP/CLI close open `wait:<seq>` rows cleanly!
        if let Some(tx) = event_tx {
            let _ = tx.send(AgentEvent::YieldWoke {
                result: wake_res.clone(),
            });
        }
        if wake_res.cancelled {
            return Ok(false);
        }
        self.context.lock().await.push_block(
            BlockKind::JobEvent,
            format!("wake({})", wake_res.triggered_by),
            vec![ContextItem::developer_text(format_wake_event(
                &wake_res,
                self.config.max_output_chars,
            ))],
        );
        if !wake_res.steering_messages.is_empty() {
            self.inject_steering_messages(wake_res.steering_messages, event_tx)
                .await;
        }
        Ok(true)
    }

    async fn log_trajectory(&self, entry: Value) {
        let Some(path) = self.config.trajectory_path.clone() else {
            return;
        };
        let _ = tokio::task::spawn_blocking(move || {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                if let Ok(line) = serde_json::to_string(&entry) {
                    let _ = writeln!(f, "{line}");
                }
            }
        })
        .await;
    }
}

fn is_cancelled(rx: &Option<watch::Receiver<bool>>) -> bool {
    rx.as_ref().is_some_and(|r| *r.borrow())
}

fn is_context_overflow_error(err: &anyhow::Error) -> bool {
    let s = format!("{err:#}").to_ascii_lowercase();
    s.contains("context_length_exceeded")
        || s.contains("maximum context length")
        || s.contains("prompt is too long")
        || s.contains("input is too long")
        || s.contains("context window")
}

async fn wait_cancellable<F, T>(fut: F, cancel_rx: &mut Option<watch::Receiver<bool>>) -> Option<T>
where
    F: std::future::Future<Output = T>,
{
    let Some(rx) = cancel_rx.as_mut() else {
        return Some(fut.await);
    };
    if *rx.borrow() {
        return None;
    }
    tokio::pin!(fut);
    loop {
        tokio::select! {
            res = &mut fut => return Some(res),
            changed = rx.changed() => {
                if changed.is_err() || *rx.borrow() {
                    return None;
                }
            }
        }
    }
}
