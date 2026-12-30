use crate::agent::{AgentEvent, CellTelemetry, StopReason};
use crate::config::{ReplMode, SeffleConfig, parse_mcp_servers_value};
use crate::daemon::SessionManager;
use crate::jobs::{JobEventKind, JobSnapshot, JobStatus};
use crate::llm::{ContextItem, ImageAttachment, ModelClient};
use crate::prompt::truncate_label;
use crate::subagents::{SubagentEventKind, SubagentSnapshot, SubagentStatus};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, broadcast, mpsc, oneshot};
use tokio::task::JoinHandle;

#[derive(Debug, Deserialize)]
struct AcpRequest {
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

/// Per-session serialized ACP state:
/// - `active_prompts` refcount guarantees pipelined prompts never prematurely emit `idle`.
/// - `wait_seq` stays strictly monotonic across all turns in a session (never collides `wait:1`).
/// - Holding this mutex around `active_prompts` + `build_background_roster` + `send_session_update`
///   strictly serializes all ACP v2 `state_update` frames so `running` can NEVER arrive after `idle`
///   and stale `background` rosters can NEVER overwrite newer completions!
#[derive(Default)]
struct SessionAcpState {
    active_prompts: usize,
    wait_seq: u64,
}

struct SessionWatcher {
    handle: JoinHandle<()>,
    flush_tx: mpsc::UnboundedSender<oneshot::Sender<()>>,
}

/// Per-prompt tracker for open `wait:<seq>` tool calls and streamed text deltas.
struct AcpTurnTracker {
    saw_text_delta: AtomicBool,
    session_state: Arc<Mutex<SessionAcpState>>,
    open_wait_id: Mutex<Option<String>>,
}

impl AcpTurnTracker {
    fn new(session_state: Arc<Mutex<SessionAcpState>>) -> Self {
        Self {
            saw_text_delta: AtomicBool::new(false),
            session_state,
            open_wait_id: Mutex::new(None),
        }
    }

    async fn next_wait_id(&self) -> String {
        let mut st = self.session_state.lock().await;
        st.wait_seq += 1;
        format!("wait:{}", st.wait_seq)
    }

    async fn open_wait(&self) -> String {
        let id = self.next_wait_id().await;
        *self.open_wait_id.lock().await = Some(id.clone());
        id
    }

    async fn take_open_wait(&self) -> Option<String> {
        self.open_wait_id.lock().await.take()
    }
}

/// Thin Agent Client Protocol (ACP) JSON-RPC 2.0 stdio/stream adapter over Seffle's unified
/// `SessionManager` daemon core (supports `loadSession`, non-blocking `session/cancel`,
/// mid-turn `session/steer`, lazy MCP pooling, dynamic model/REPL-mode switching, ACP v1
/// `tool_call` progress for jobs/waits/subagents, and negotiated ACP v2 `state_update` /
/// `terminal_update` / `terminal_output_chunk`).
pub struct AcpServer {
    manager: Arc<SessionManager>,
    protocol_version: Arc<AtomicU8>,
    session_states: Arc<Mutex<HashMap<String, Arc<Mutex<SessionAcpState>>>>>,
    session_watchers: Arc<Mutex<HashMap<String, SessionWatcher>>>,
}

impl AcpServer {
    pub fn new(base_config: SeffleConfig, model: Arc<dyn ModelClient>) -> Self {
        Self::from_manager(Arc::new(SessionManager::new(base_config, model)))
    }

    pub fn from_manager(manager: Arc<SessionManager>) -> Self {
        Self {
            manager,
            protocol_version: Arc::new(AtomicU8::new(1)),
            session_states: Arc::new(Mutex::new(HashMap::new())),
            session_watchers: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn protocol_version(&self) -> u8 {
        self.protocol_version.load(Ordering::SeqCst)
    }

    async fn session_state(&self, session_id: &str) -> Arc<Mutex<SessionAcpState>> {
        let mut map = self.session_states.lock().await;
        map.entry(session_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(SessionAcpState::default())))
            .clone()
    }

    async fn flush_session_watcher(&self, session_id: &str) {
        let flush_tx = {
            let watchers = self.session_watchers.lock().await;
            watchers.get(session_id).map(|w| w.flush_tx.clone())
        };
        if let Some(tx) = flush_tx {
            let (ack_tx, ack_rx) = oneshot::channel();
            if tx.send(ack_tx).is_ok() {
                let _ = tokio::time::timeout(std::time::Duration::from_millis(500), ack_rx).await;
            }
        }
    }

    pub async fn serve_stdio(self: Arc<Self>) -> Result<()> {
        self.serve_stream(tokio::io::stdin(), tokio::io::stdout())
            .await
    }

    /// Serve ACP JSON-RPC 2.0 over any async reader/writer pair (used by both stdio and tests).
    pub async fn serve_stream<R, W>(self: Arc<Self>, reader: R, writer: W) -> Result<()>
    where
        R: AsyncRead + Unpin,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let writer = Arc::new(Mutex::new(writer));
        let mut lines = BufReader::new(reader).lines();

        while let Ok(Some(line)) = lines.next_line().await {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let req: AcpRequest = match serde_json::from_str(trimmed) {
                Ok(r) => r,
                Err(e) => {
                    send_json(
                        &writer,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": null,
                            "error": { "code": -32700, "message": format!("parse error: {e}") }
                        }),
                    )
                    .await?;
                    continue;
                }
            };

            // Keep the read loop strictly lock-free & I/O-free: only `initialize`, `authenticate`,
            // `session/cancel`, and `session/steer` run inline; `session/list` and all
            // session-locking RPCs spawn asynchronously so cancel/steer NEVER stall!
            let is_fast_inline = matches!(
                req.method.as_str(),
                "initialize" | "authenticate" | "session/cancel" | "session/steer"
            );
            if !is_fast_inline {
                let server = self.clone();
                let writer_c = writer.clone();
                tokio::spawn(async move {
                    let res = if req.method == "session/prompt" {
                        server.handle_prompt(req.params, writer_c.clone()).await
                    } else {
                        server.handle_sync(&req.method, req.params, &writer_c).await
                    };
                    if let Some(id) = req.id {
                        let payload = match res {
                            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
                            Err(e) => json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": { "code": -32000, "message": format!("{e:#}") }
                            }),
                        };
                        let _ = send_json(&writer_c, &payload).await;
                    }
                });
                continue;
            }

            let res = self.handle_sync(&req.method, req.params, &writer).await;
            if let Some(id) = req.id {
                let payload = match res {
                    Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32000, "message": format!("{e:#}") }
                    }),
                };
                send_json(&writer, &payload).await?;
            }
        }

        // Stop all session-scoped lifecycle forwarders cleanly before shutting down sessions.
        {
            let mut watchers = self.session_watchers.lock().await;
            for (_, w) in watchers.drain() {
                w.handle.abort();
            }
        }
        self.manager.shutdown_all().await;
        Ok(())
    }

    /// Attach a long-lived session-scoped lifecycle event forwarder so background jobs and
    /// subagents emit ACP updates cleanly BOTH during AND between turns!
    /// Subscribes to `chunk_tx` ONLY when ACP v2 is negotiated so output bursts never evict
    /// critical lifecycle transitions or add overhead to v1 clients.
    /// When `seed_active` is true (e.g. `session/load` onto a live session), subscribes FIRST,
    /// emits initial `Started` (+ v2 `terminal_update`/`state_update`) frames for any already-active
    /// jobs/subagents, and pre-populates `open_jobs`/`open_agents` BEFORE starting the watcher loop
    /// so `Started` is never duplicated and `Exited` can never overtake `Started`.
    async fn ensure_session_subscription<W: AsyncWrite + Unpin + Send + 'static>(
        &self,
        session_id: &str,
        writer: &Arc<Mutex<W>>,
        seed_active: bool,
    ) {
        let mut watchers = self.session_watchers.lock().await;
        if let Some(existing) = watchers.get(session_id) {
            if !existing.handle.is_finished() {
                return;
            }
        }
        let Ok(mut lifecycle_rx) = self.manager.subscribe_session_events(session_id).await else {
            return;
        };
        let v2_initial = self.protocol_version() >= 2;
        let mut chunk_rx = if v2_initial {
            self.manager.subscribe_session_chunks(session_id).await.ok()
        } else {
            None
        };

        let mut open_jobs: HashSet<String> = HashSet::new();
        let mut open_agents: HashSet<String> = HashSet::new();
        let session_state = self.session_state(session_id).await;

        if seed_active {
            if let Ok((active_jobs, active_agents)) =
                self.manager.active_background(session_id).await
            {
                for j in &active_jobs {
                    if open_jobs.insert(j.id.clone()) {
                        if v2_initial {
                            let _ = send_session_update(
                                writer,
                                session_id,
                                job_to_terminal_update(j, JobEventKind::Started),
                            )
                            .await;
                        }
                        let _ = send_session_update(
                            writer,
                            session_id,
                            job_event_to_acp_tool_update(JobEventKind::Started, j, v2_initial),
                        )
                        .await;
                    }
                }
                for a in &active_agents {
                    if open_agents.insert(a.id.clone()) {
                        let _ = send_session_update(
                            writer,
                            session_id,
                            subagent_event_to_acp_tool_update(
                                session_id,
                                SubagentEventKind::Started,
                                a,
                            ),
                        )
                        .await;
                    }
                }
                if v2_initial && (!active_jobs.is_empty() || !active_agents.is_empty()) {
                    let st_guard = session_state.lock().await;
                    emit_state_update_locked(
                        &st_guard,
                        &self.manager,
                        writer,
                        session_id,
                        None,
                        None,
                    )
                    .await;
                }
            }
        }

        let sid = session_id.to_string();
        let writer_c = writer.clone();
        let proto = self.protocol_version.clone();
        let manager = self.manager.clone();
        let (flush_tx, mut flush_rx) = mpsc::unbounded_channel::<oneshot::Sender<()>>();

        let handle = tokio::spawn(async move {
            let mut pending_chunks: HashMap<String, Vec<(String, String)>> = HashMap::new();

            loop {
                tokio::select! {
                    biased;
                    ev_res = lifecycle_rx.recv() => {
                        match ev_res {
                            Ok(ev) => {
                                let v2 = proto.load(Ordering::SeqCst) >= 2;
                                handle_lifecycle_event(
                                    ev,
                                    &sid,
                                    v2,
                                    &writer_c,
                                    &manager,
                                    &session_state,
                                    &mut open_jobs,
                                    &mut open_agents,
                                    &mut chunk_rx,
                                    &mut pending_chunks,
                                )
                                .await;
                            }
                            Err(broadcast::error::RecvError::Lagged(_)) => {
                                let v2 = proto.load(Ordering::SeqCst) >= 2;
                                reconcile_after_lag(
                                    &sid,
                                    v2,
                                    &writer_c,
                                    &manager,
                                    &session_state,
                                    &mut open_jobs,
                                    &mut open_agents,
                                )
                                .await;
                            }
                            Err(broadcast::error::RecvError::Closed) => break,
                        }
                    }
                    chunk_res = recv_optional_broadcast(&mut chunk_rx) => {
                        match chunk_res {
                            Some(Ok(AgentEvent::JobOutputChunk { job_id, stream, data, .. })) => {
                                if proto.load(Ordering::SeqCst) >= 2 {
                                    emit_or_stash_chunk(
                                        &writer_c,
                                        &sid,
                                        &job_id,
                                        stream,
                                        data,
                                        &open_jobs,
                                        &mut pending_chunks,
                                    )
                                    .await;
                                }
                            }
                            Some(Ok(_)) | Some(Err(broadcast::error::RecvError::Lagged(_))) => {}
                            Some(Err(broadcast::error::RecvError::Closed)) => {
                                chunk_rx = None;
                            }
                            None => {}
                        }
                    }
                    Some(ack) = flush_rx.recv() => {
                        // Drain all queued lifecycle AND chunk events (handling `Lagged` cleanly!)
                        // before acknowledging the barrier.
                        loop {
                            match lifecycle_rx.try_recv() {
                                Ok(ev) => {
                                    let v2 = proto.load(Ordering::SeqCst) >= 2;
                                    handle_lifecycle_event(
                                        ev,
                                        &sid,
                                        v2,
                                        &writer_c,
                                        &manager,
                                        &session_state,
                                        &mut open_jobs,
                                        &mut open_agents,
                                        &mut chunk_rx,
                                        &mut pending_chunks,
                                    )
                                    .await;
                                }
                                Err(broadcast::error::TryRecvError::Lagged(_)) => {
                                    let v2 = proto.load(Ordering::SeqCst) >= 2;
                                    reconcile_after_lag(
                                        &sid,
                                        v2,
                                        &writer_c,
                                        &manager,
                                        &session_state,
                                        &mut open_jobs,
                                        &mut open_agents,
                                    )
                                    .await;
                                }
                                Err(
                                    broadcast::error::TryRecvError::Empty
                                    | broadcast::error::TryRecvError::Closed,
                                ) => break,
                            }
                        }
                        let v2 = proto.load(Ordering::SeqCst) >= 2;
                        drain_pending_chunk_rx(
                            &mut chunk_rx,
                            v2,
                            &writer_c,
                            &sid,
                            &open_jobs,
                            &mut pending_chunks,
                        )
                        .await;
                        let _ = ack.send(());
                    }
                }
            }
        });
        watchers.insert(session_id.to_string(), SessionWatcher { handle, flush_tx });
    }

    async fn handle_sync<W: AsyncWrite + Unpin + Send + 'static>(
        &self,
        method: &str,
        params: Value,
        writer: &Arc<Mutex<W>>,
    ) -> Result<Value> {
        match method {
            "initialize" => {
                let requested = params
                    .get("protocolVersion")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1);
                let negotiated = requested.clamp(1, 2) as u8;
                self.protocol_version.store(negotiated, Ordering::SeqCst);
                Ok(json!({
                    "protocolVersion": negotiated,
                    "agentCapabilities": {
                        "loadSession": true,
                        "promptCapabilities": {
                            "image": true,
                            "audio": false,
                            "embeddedContext": true
                        },
                        "mcpCapabilities": {
                            "http": true,
                            "sse": true
                        },
                        "_meta": {
                            "seffle": {
                                "cellOperations": true,
                                "cellTelemetry": true,
                                "jobControl": true,
                                "subagentControl": true,
                                "replVarRecovery": true,
                                "acpV2": negotiated >= 2
                            }
                        }
                    },
                    "agentInfo": {
                        "name": "seffle",
                        "title": "Seffle REPL Agent",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "authMethods": []
                }))
            }
            "authenticate" => Ok(json!({})),
            "session/new" => {
                let mut cfg = self.manager.base_config().clone();
                if let Some(cwd) = params.get("cwd").and_then(|v| v.as_str()) {
                    cfg.cwd = normalize_cwd(cwd);
                }
                // Discover MCP servers strictly for this session's `cwd` (respecting repo trust!).
                cfg.mcp_servers = crate::config::discover_mcp_servers_opts(
                    &cfg.cwd,
                    cfg.explicit_mcp_config.as_deref(),
                    cfg.trust_repo_mcp,
                );
                if let Some(mcp_val) = params.get("mcpServers") {
                    for srv in parse_mcp_servers_value(mcp_val) {
                        cfg.mcp_servers.retain(|existing| existing.name != srv.name);
                        cfg.mcp_servers.push(srv);
                    }
                }
                let info = self.manager.create_session(cfg).await?;
                self.ensure_session_subscription(&info.session_id, writer, false)
                    .await;
                Ok(session_descriptor_json(
                    &info.session_id,
                    &info.model,
                    info.repl_mode.as_str(),
                ))
            }
            "session/load" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let cwd_override = params
                    .get("cwd")
                    .and_then(|v| v.as_str())
                    .map(normalize_cwd);
                let extra_mcp = params
                    .get("mcpServers")
                    .map(parse_mcp_servers_value)
                    .unwrap_or_default();
                let info = self
                    .manager
                    .load_session(session_id, cwd_override, &extra_mcp)
                    .await?;
                // 1. Replay historical user/assistant messages FIRST so live background events
                //    cannot interleave with replayed transcript history.
                if let Ok(history) = self.manager.context_items(&info.session_id).await {
                    for item in history {
                        let update = match item {
                            ContextItem::UserText { text } => Some(json!({
                                "sessionUpdate": "user_message_chunk",
                                "content": { "type": "text", "text": text }
                            })),
                            ContextItem::UserImage {
                                mime_type,
                                data_base64,
                            } => Some(json!({
                                "sessionUpdate": "user_message_chunk",
                                "content": {
                                    "type": "image",
                                    "mimeType": mime_type,
                                    "data": data_base64
                                }
                            })),
                            ContextItem::AssistantText { text } => Some(json!({
                                "sessionUpdate": "agent_message_chunk",
                                "content": { "type": "text", "text": text }
                            })),
                            _ => None,
                        };
                        if let Some(u) = update {
                            let _ = send_session_update(writer, &info.session_id, u).await;
                        }
                    }
                }
                // 2. Attach lifecycle subscription AFTER history replay, atomically seeding any
                //    already-active background jobs/subagents before starting the watcher loop.
                self.ensure_session_subscription(&info.session_id, writer, true)
                    .await;
                Ok(session_descriptor_json(
                    &info.session_id,
                    &info.model,
                    info.repl_mode.as_str(),
                ))
            }
            "session/list" => {
                let live = self.manager.list_live_sessions().await;
                let persisted = self.manager.list_persisted_sessions();
                Ok(json!({
                    "liveSessions": live,
                    "sessions": persisted
                }))
            }
            "session/set_model" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let model_id = params
                    .get("modelId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing modelId"))?;
                self.manager.set_model(session_id, model_id).await?;
                Ok(json!({}))
            }
            "session/set_mode" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let mode_id = params
                    .get("modeId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing modeId"))?;
                let mode: ReplMode = mode_id.parse().map_err(anyhow::Error::msg)?;
                self.manager.set_repl_mode(session_id, mode).await?;
                Ok(json!({}))
            }
            "session/set_config_option" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let config_id = params
                    .get("configId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing configId"))?;
                let value = params
                    .get("value")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing value"))?;
                let info = match config_id {
                    "model" => self.manager.set_model(session_id, value).await?,
                    "mode" => {
                        let mode: ReplMode = value.parse().map_err(anyhow::Error::msg)?;
                        self.manager.set_repl_mode(session_id, mode).await?
                    }
                    other => anyhow::bail!("unknown configId '{other}'"),
                };
                Ok(json!({
                    "configOptions": build_config_options(&info.model, info.repl_mode.as_str())
                }))
            }
            "session/cancel" => {
                if let Some(session_id) = params.get("sessionId").and_then(|v| v.as_str()) {
                    self.manager.cancel(session_id).await;
                }
                Ok(json!({}))
            }
            "session/steer" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let text = params
                    .get("text")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| extract_acp_prompt(&params).0);
                self.manager.steer(session_id, text).await?;
                Ok(json!({ "queued": true }))
            }
            "_seffle/jobs/list" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let jobs = self.manager.list_jobs(session_id).await?;
                Ok(json!({
                    "sessionId": session_id,
                    "jobs": jobs
                }))
            }
            "_seffle/jobs/kill" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let job_id = params
                    .get("jobId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing jobId"))?;
                let snap = self.manager.kill_job(session_id, job_id).await?;
                Ok(serde_json::to_value(snap)?)
            }
            "_seffle/subagents/list" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let children = self.manager.list_subagents(session_id).await?;
                Ok(json!({
                    "sessionId": session_id,
                    "subagents": children
                }))
            }
            "_seffle/subagents/cancel" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let agent_id = params
                    .get("agentId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing agentId"))?;
                let res = self.manager.cancel_subagent(session_id, agent_id).await?;
                Ok(serde_json::to_value(res)?)
            }
            "_seffle/subagents/steer" => {
                let session_id = params
                    .get("sessionId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?;
                let agent_id = params
                    .get("agentId")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing agentId"))?;
                let text = params
                    .get("text")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing text"))?
                    .to_string();
                let res = self
                    .manager
                    .steer_subagent(session_id, agent_id, text)
                    .await?;
                Ok(serde_json::to_value(res)?)
            }
            other => anyhow::bail!("unsupported ACP method '{other}'"),
        }
    }

    async fn handle_prompt<W: AsyncWrite + Unpin + Send + 'static>(
        &self,
        params: Value,
        writer: Arc<Mutex<W>>,
    ) -> Result<Value> {
        let session_id = params
            .get("sessionId")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?
            .to_string();
        // Fail fast on unknown session IDs BEFORE mutating session state or emitting any updates!
        let repl_mode = self.manager.repl_mode(&session_id).await?;
        self.ensure_session_subscription(&session_id, &writer, false)
            .await;
        let (prompt_text, images) = extract_acp_prompt(&params);
        let v2 = self.protocol_version() >= 2;
        let session_state = self.session_state(&session_id).await;

        {
            let mut st = session_state.lock().await;
            let was_idle = st.active_prompts == 0;
            st.active_prompts += 1;
            if v2 && was_idle {
                emit_state_update_locked(&st, &self.manager, &writer, &session_id, None, None)
                    .await;
            }
        }

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
        let w_clone = writer.clone();
        let sid_clone = session_id.clone();

        let tracker = Arc::new(AcpTurnTracker::new(session_state.clone()));
        let tracker_c = tracker.clone();

        let pump = tokio::spawn(async move {
            while let Some(ev) = ev_rx.recv().await {
                // JobEvent, JobOutputChunk, and SubagentEvent are forwarded by the session-scoped
                // lifecycle subscription so they work cleanly both during AND between turns without
                // duplicate emission!
                if matches!(
                    ev,
                    AgentEvent::JobEvent { .. }
                        | AgentEvent::JobOutputChunk { .. }
                        | AgentEvent::SubagentEvent { .. }
                ) {
                    continue;
                }
                let update = match ev {
                    AgentEvent::YieldWaiting { spec } => {
                        let wait_id = tracker_c.open_wait().await;
                        Some(wait_started_to_acp_tool_call(&wait_id, &spec))
                    }
                    AgentEvent::YieldWoke { result } => {
                        let wait_id = match tracker_c.take_open_wait().await {
                            Some(id) => id,
                            None => tracker_c.next_wait_id().await,
                        };
                        Some(wait_finished_to_acp_tool_update(&wait_id, &result))
                    }
                    other => {
                        agent_event_to_acp_update(other, repl_mode, &tracker_c.saw_text_delta)
                    }
                };
                if let Some(u) = update {
                    let _ = send_session_update(&w_clone, &sid_clone, u).await;
                }
            }
        });

        let summary_res = self
            .manager
            .prompt_with_images(&session_id, &prompt_text, images, Some(ev_tx))
            .await;
        let _ = pump.await;

        // Guarantee any open `wait:<seq>` row closes cleanly even on error/cancellation!
        if let Some(dangling_wait_id) = tracker.take_open_wait().await {
            let _ = send_session_update(
                &writer,
                &session_id,
                json!({
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": dangling_wait_id,
                    "status": "failed",
                    "content": [{
                        "type": "content",
                        "content": { "type": "text", "text": "wait cancelled" }
                    }],
                    "_meta": {
                        "seffle": {
                            "wait": { "cancelled": true }
                        }
                    }
                }),
            )
            .await;
        }

        // Flush any queued job/subagent lifecycle events from this turn BEFORE emitting `idle` and
        // returning the `session/prompt` response!
        self.flush_session_watcher(&session_id).await;

        let summary = match summary_res {
            Ok(s) => s,
            Err(e) => {
                let mut st = session_state.lock().await;
                st.active_prompts = st.active_prompts.saturating_sub(1);
                if v2 && st.active_prompts == 0 {
                    emit_state_update_locked(
                        &st,
                        &self.manager,
                        &writer,
                        &session_id,
                        Some("error"),
                        None,
                    )
                    .await;
                }
                return Err(e);
            }
        };

        if !summary.assistant_text.is_empty()
            && !tracker.saw_text_delta.load(Ordering::SeqCst)
        {
            let _ = send_session_update(
                &writer,
                &session_id,
                json!({
                    "sessionUpdate": "agent_message_chunk",
                    "content": { "type": "text", "text": summary.assistant_text }
                }),
            )
            .await;
        }

        let stop_reason = match summary.stop_reason {
            StopReason::EndTurn => "end_turn",
            StopReason::MaxSteps => "max_turn_requests",
            StopReason::Cancelled => "cancelled",
        };
        let usage = json!({
            "inputTokens": summary.turn_usage.input_tokens,
            "outputTokens": summary.turn_usage.output_tokens,
            "cachedReadTokens": summary.turn_usage.cached_input_tokens,
            "thoughtTokens": summary.turn_usage.reasoning_tokens,
            "totalTokens": summary.turn_usage.total_tokens
        });

        {
            let mut st = session_state.lock().await;
            st.active_prompts = st.active_prompts.saturating_sub(1);
            if v2 && st.active_prompts == 0 {
                emit_state_update_locked(
                    &st,
                    &self.manager,
                    &writer,
                    &session_id,
                    Some(stop_reason),
                    Some(&usage),
                )
                .await;
            }
        }

        Ok(json!({
            "stopReason": stop_reason,
            "usage": usage
        }))
    }
}

async fn recv_optional_broadcast(
    rx: &mut Option<broadcast::Receiver<AgentEvent>>,
) -> Option<std::result::Result<AgentEvent, broadcast::error::RecvError>> {
    match rx {
        Some(r) => Some(r.recv().await),
        None => std::future::pending().await,
    }
}

const MAX_STASHED_CHUNKS_PER_JOB: usize = 64;

async fn emit_or_stash_chunk<W: AsyncWrite + Unpin>(
    writer: &Arc<Mutex<W>>,
    sid: &str,
    job_id: &str,
    stream: String,
    data: String,
    open_jobs: &HashSet<String>,
    pending_chunks: &mut HashMap<String, Vec<(String, String)>>,
) {
    if open_jobs.contains(job_id) {
        let _ = send_session_update(
            writer,
            sid,
            json!({
                "sessionUpdate": "terminal_output_chunk",
                "terminalId": format!("job:{job_id}"),
                "stream": stream,
                "data": data
            }),
        )
        .await;
    } else {
        let buf = pending_chunks.entry(job_id.to_string()).or_default();
        if buf.len() < MAX_STASHED_CHUNKS_PER_JOB {
            buf.push((stream, data));
        }
    }
}

async fn drain_pending_chunk_rx<W: AsyncWrite + Unpin>(
    chunk_rx: &mut Option<broadcast::Receiver<AgentEvent>>,
    v2: bool,
    writer: &Arc<Mutex<W>>,
    sid: &str,
    open_jobs: &HashSet<String>,
    pending_chunks: &mut HashMap<String, Vec<(String, String)>>,
) {
    let Some(crx) = chunk_rx.as_mut() else {
        return;
    };
    // Bound draining to at most one channel capacity snapshot (256 frames) so a noisy concurrent
    // job flooding `chunk_tx` can NEVER livelock `Exited`/`SubagentEvent` delivery or `flush_rx`!
    let max_drain = crx.len().min(256);
    for _ in 0..max_drain {
        match crx.try_recv() {
            Ok(AgentEvent::JobOutputChunk {
                job_id,
                stream,
                data,
                ..
            }) => {
                if v2 {
                    emit_or_stash_chunk(
                        writer,
                        sid,
                        &job_id,
                        stream,
                        data,
                        open_jobs,
                        pending_chunks,
                    )
                    .await;
                }
            }
            Ok(_) | Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
            Err(broadcast::error::TryRecvError::Empty) => break,
            Err(broadcast::error::TryRecvError::Closed) => {
                *chunk_rx = None;
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_lifecycle_event<W: AsyncWrite + Unpin>(
    ev: AgentEvent,
    sid: &str,
    v2: bool,
    writer: &Arc<Mutex<W>>,
    manager: &SessionManager,
    session_state: &Arc<Mutex<SessionAcpState>>,
    open_jobs: &mut HashSet<String>,
    open_agents: &mut HashSet<String>,
    chunk_rx: &mut Option<broadcast::Receiver<AgentEvent>>,
    pending_chunks: &mut HashMap<String, Vec<(String, String)>>,
) {
    match ev {
        AgentEvent::JobEvent { kind, snapshot, .. } => {
            match kind {
                JobEventKind::Started => {
                    // Deduplicate against `session/load` active seeding!
                    if !open_jobs.insert(snapshot.id.clone()) {
                        return;
                    }
                    if v2 {
                        let term_update = job_to_terminal_update(&snapshot, kind);
                        let _ = send_session_update(writer, sid, term_update).await;
                    }
                    let tool_update = job_event_to_acp_tool_update(kind, &snapshot, v2);
                    let _ = send_session_update(writer, sid, tool_update).await;
                    if v2 {
                        if let Some(stashed) = pending_chunks.remove(&snapshot.id) {
                            for (stream, data) in stashed {
                                let _ = send_session_update(
                                    writer,
                                    sid,
                                    json!({
                                        "sessionUpdate": "terminal_output_chunk",
                                        "terminalId": format!("job:{}", snapshot.id),
                                        "stream": stream,
                                        "data": data
                                    }),
                                )
                                .await;
                            }
                        }
                        let st = session_state.lock().await;
                        emit_state_update_locked(&st, manager, writer, sid, None, None).await;
                    }
                }
                JobEventKind::Exited | JobEventKind::Killed => {
                    // Drain any already-queued output chunks for open jobs BEFORE emitting terminal
                    // `Exited`/`Killed` so `terminal_output_chunk` NEVER arrives after `running: false`!
                    drain_pending_chunk_rx(chunk_rx, v2, writer, sid, open_jobs, pending_chunks)
                        .await;
                    open_jobs.remove(&snapshot.id);
                    pending_chunks.remove(&snapshot.id);
                    if v2 {
                        let term_update = job_to_terminal_update(&snapshot, kind);
                        let _ = send_session_update(writer, sid, term_update).await;
                    }
                    let tool_update = job_event_to_acp_tool_update(kind, &snapshot, v2);
                    let _ = send_session_update(writer, sid, tool_update).await;
                    if v2 {
                        let st = session_state.lock().await;
                        emit_state_update_locked(&st, manager, writer, sid, None, None).await;
                    }
                }
            }
        }
        AgentEvent::SubagentEvent {
            parent_session_id,
            kind,
            snapshot,
        } => {
            match kind {
                SubagentEventKind::Started => {
                    if !open_agents.insert(snapshot.id.clone()) {
                        return;
                    }
                }
                SubagentEventKind::Completed
                | SubagentEventKind::Failed
                | SubagentEventKind::Cancelled => {
                    open_agents.remove(&snapshot.id);
                }
                SubagentEventKind::Steered => {}
            }
            let update = subagent_event_to_acp_tool_update(&parent_session_id, kind, &snapshot);
            let _ = send_session_update(writer, sid, update).await;
            if v2 && !matches!(kind, SubagentEventKind::Steered) {
                let st = session_state.lock().await;
                emit_state_update_locked(&st, manager, writer, sid, None, None).await;
            }
        }
        _ => {}
    }
}

async fn reconcile_after_lag<W: AsyncWrite + Unpin>(
    sid: &str,
    v2: bool,
    writer: &Arc<Mutex<W>>,
    manager: &SessionManager,
    session_state: &Arc<Mutex<SessionAcpState>>,
    open_jobs: &mut HashSet<String>,
    open_agents: &mut HashSet<String>,
) {
    if let Ok(jobs) = manager.list_jobs(sid).await {
        for j in jobs {
            let is_running = matches!(j.status, JobStatus::Running);
            if !is_running && open_jobs.remove(&j.id) {
                let kind = match j.status {
                    JobStatus::Killed => JobEventKind::Killed,
                    _ => JobEventKind::Exited,
                };
                if v2 {
                    let _ =
                        send_session_update(writer, sid, job_to_terminal_update(&j, kind)).await;
                }
                let _ = send_session_update(
                    writer,
                    sid,
                    job_event_to_acp_tool_update(kind, &j, v2),
                )
                .await;
            } else if is_running && open_jobs.insert(j.id.clone()) {
                if v2 {
                    let _ = send_session_update(
                        writer,
                        sid,
                        job_to_terminal_update(&j, JobEventKind::Started),
                    )
                    .await;
                }
                let _ = send_session_update(
                    writer,
                    sid,
                    job_event_to_acp_tool_update(JobEventKind::Started, &j, v2),
                )
                .await;
            }
        }
    }
    if let Ok(agents) = manager.list_subagents(sid).await {
        for a in agents {
            let is_running = matches!(a.status, SubagentStatus::Running);
            if !is_running && open_agents.remove(&a.id) {
                let kind = match a.status {
                    SubagentStatus::Completed { .. } => SubagentEventKind::Completed,
                    SubagentStatus::Failed { .. } => SubagentEventKind::Failed,
                    SubagentStatus::Cancelled => SubagentEventKind::Cancelled,
                    SubagentStatus::Running => continue,
                };
                let _ = send_session_update(
                    writer,
                    sid,
                    subagent_event_to_acp_tool_update(sid, kind, &a),
                )
                .await;
            } else if is_running && open_agents.insert(a.id.clone()) {
                let _ = send_session_update(
                    writer,
                    sid,
                    subagent_event_to_acp_tool_update(sid, SubagentEventKind::Started, &a),
                )
                .await;
            }
        }
    }
    if v2 {
        let st = session_state.lock().await;
        emit_state_update_locked(&st, manager, writer, sid, None, None).await;
    }
}

async fn emit_state_update_locked<W: AsyncWrite + Unpin>(
    st: &SessionAcpState,
    manager: &SessionManager,
    writer: &Arc<Mutex<W>>,
    session_id: &str,
    stop_reason: Option<&str>,
    usage: Option<&Value>,
) {
    let state = if st.active_prompts > 0 {
        "running"
    } else {
        "idle"
    };
    let bg = build_background_roster(manager, session_id).await;
    let mut su = json!({
        "sessionUpdate": "state_update",
        "state": state,
        "background": bg
    });
    if let Some(sr) = stop_reason {
        su["stopReason"] = Value::String(sr.to_string());
    }
    if let Some(u) = usage {
        su["usage"] = u.clone();
    }
    let _ = send_session_update(writer, session_id, su).await;
}

async fn build_background_roster(manager: &SessionManager, session_id: &str) -> Vec<Value> {
    let Ok((jobs, agents)) = manager.active_background(session_id).await else {
        return Vec::new();
    };
    let mut items = Vec::with_capacity(jobs.len() + agents.len());
    for j in jobs {
        items.push(json!({
            "type": "terminal",
            "terminalId": format!("job:{}", j.id),
            "command": j.command,
            "cwd": j.cwd
        }));
    }
    for a in agents {
        items.push(json!({
            "type": "subagent",
            "agentId": a.id,
            "toolCallId": format!("agent:{}", a.id),
            "task": truncate_label(&a.task, 80)
        }));
    }
    items
}

fn job_to_terminal_update(snapshot: &JobSnapshot, kind: JobEventKind) -> Value {
    let terminal_id = format!("job:{}", snapshot.id);
    let running =
        matches!(kind, JobEventKind::Started) && matches!(snapshot.status, JobStatus::Running);
    let exit_status = match snapshot.status {
        JobStatus::Running => Value::Null,
        JobStatus::Exited { code } => json!({ "exitCode": code, "signal": null }),
        JobStatus::Killed => json!({ "exitCode": null, "signal": "SIGKILL" }),
    };
    let tail = bound_utf8_tail(&snapshot.recent_output, 4000);
    let mut u = json!({
        "sessionUpdate": "terminal_update",
        "terminalId": terminal_id,
        "command": snapshot.command,
        "cwd": snapshot.cwd,
        "running": running,
        "output": tail
    });
    if !exit_status.is_null() {
        u["exitStatus"] = exit_status;
    }
    u
}

fn job_event_to_acp_tool_update(
    kind: JobEventKind,
    snapshot: &JobSnapshot,
    include_v2_terminal: bool,
) -> Value {
    let tool_call_id = format!("job:{}", snapshot.id);
    let title = format!("bg: {}", truncate_label(&snapshot.command, 72));
    match kind {
        JobEventKind::Started => {
            let mut u = json!({
                "sessionUpdate": "tool_call",
                "toolCallId": tool_call_id,
                "title": title,
                "kind": "execute",
                "status": "in_progress",
                "rawInput": {
                    "command": snapshot.command,
                    "cwd": snapshot.cwd,
                    "pty": snapshot.pty
                },
                "_meta": {
                    "seffle": {
                        "job": snapshot
                    }
                }
            });
            if include_v2_terminal {
                u["content"] = json!([{
                    "type": "terminal",
                    "terminalId": format!("job:{}", snapshot.id)
                }]);
            }
            u
        }
        JobEventKind::Exited | JobEventKind::Killed => {
            let ok = matches!(snapshot.status, JobStatus::Exited { code: Some(0) });
            let tail = bound_utf8_tail(&snapshot.recent_output, 4000);
            let text = if tail.is_empty() {
                match snapshot.status {
                    JobStatus::Exited { code: Some(c) } => format!("exited with code {c}"),
                    JobStatus::Exited { code: None } => "exited (signal)".to_string(),
                    JobStatus::Killed => "killed".to_string(),
                    JobStatus::Running => "running".to_string(),
                }
            } else {
                tail
            };
            let mut content = Vec::new();
            if include_v2_terminal {
                content.push(json!({
                    "type": "terminal",
                    "terminalId": tool_call_id
                }));
            }
            content.push(json!({
                "type": "content",
                "content": { "type": "text", "text": text }
            }));
            json!({
                "sessionUpdate": "tool_call_update",
                "toolCallId": tool_call_id,
                "title": title,
                "status": if ok { "completed" } else { "failed" },
                "content": content,
                "rawOutput": snapshot,
                "_meta": {
                    "seffle": {
                        "job": snapshot
                    }
                }
            })
        }
    }
}

fn wait_started_to_acp_tool_call(wait_id: &str, spec: &crate::wait::WaitSpec) -> Value {
    let mut targets = Vec::new();
    targets.extend(spec.job_ids.iter().cloned());
    targets.extend(spec.agent_ids.iter().cloned());
    targets.extend(spec.mcp_ids.iter().cloned());
    let mut title = if targets.is_empty() {
        format!("wait: timer ({}ms)", spec.timeout_ms)
    } else {
        format!("wait: {}", targets.join(", "))
    };
    if let Some(pat) = &spec.until_regex {
        title.push_str(&format!(" until /{}/", truncate_label(pat, 32)));
    }
    json!({
        "sessionUpdate": "tool_call",
        "toolCallId": wait_id,
        "title": title,
        "kind": "other",
        "status": "in_progress",
        "rawInput": spec,
        "_meta": {
            "seffle": {
                "wait": {
                    "spec": spec
                }
            }
        }
    })
}

fn wait_finished_to_acp_tool_update(wait_id: &str, result: &crate::wait::WakeResult) -> Value {
    let failed = result.cancelled || result.timed_out;
    let mut summary = format!(
        "woke via {} in {}ms",
        result.triggered_by, result.elapsed_ms
    );
    if let Some(job) = &result.matched_job {
        summary.push_str(&format!(" ({job})"));
    }
    if let Some(line) = &result.matched_line {
        summary.push_str(&format!(": {}", truncate_label(line, 120)));
    }
    json!({
        "sessionUpdate": "tool_call_update",
        "toolCallId": wait_id,
        "status": if failed { "failed" } else { "completed" },
        "content": [{
            "type": "content",
            "content": { "type": "text", "text": summary }
        }],
        "rawOutput": result,
        "_meta": {
            "seffle": {
                "wait": {
                    "result": result
                }
            }
        }
    })
}

fn subagent_event_to_acp_tool_update(
    parent_session_id: &str,
    kind: SubagentEventKind,
    snapshot: &SubagentSnapshot,
) -> Value {
    let tool_call_id = format!("agent:{}", snapshot.id);
    let title = format!("agent: {}", truncate_label(&snapshot.task, 72));
    let meta = json!({
        "seffle": {
            "subagent": {
                "parentSessionId": parent_session_id,
                "event": kind,
                "snapshot": snapshot
            }
        }
    });
    match kind {
        SubagentEventKind::Started => json!({
            "sessionUpdate": "tool_call",
            "toolCallId": tool_call_id,
            "title": title,
            "kind": "other",
            "status": "in_progress",
            "rawInput": {
                "task": snapshot.task,
                "cwd": snapshot.cwd,
                "model": snapshot.model
            },
            "_meta": meta
        }),
        SubagentEventKind::Steered => json!({
            "sessionUpdate": "tool_call_update",
            "toolCallId": tool_call_id,
            "title": title,
            "status": "in_progress",
            "_meta": meta
        }),
        SubagentEventKind::Completed => json!({
            "sessionUpdate": "tool_call_update",
            "toolCallId": tool_call_id,
            "title": title,
            "status": "completed",
            "content": [{
                "type": "content",
                "content": { "type": "text", "text": bound_utf8_tail(&snapshot.assistant_text, 4000) }
            }],
            "rawOutput": snapshot,
            "_meta": meta
        }),
        SubagentEventKind::Failed | SubagentEventKind::Cancelled => {
            let msg = match &snapshot.status {
                SubagentStatus::Failed { error } => error.clone(),
                SubagentStatus::Cancelled => "cancelled".to_string(),
                _ => format!("{kind:?}"),
            };
            json!({
                "sessionUpdate": "tool_call_update",
                "toolCallId": tool_call_id,
                "title": title,
                "status": "failed",
                "content": [{
                    "type": "content",
                    "content": { "type": "text", "text": msg }
                }],
                "rawOutput": snapshot,
                "_meta": meta
            })
        }
    }
}

fn format_compact_tokens(tokens: usize) -> String {
    if tokens >= 10_000 {
        format!("~{}k", tokens / 1000)
    } else if tokens >= 1_000 {
        format!("~{:.1}k", tokens as f64 / 1000.0)
    } else {
        format!("~{tokens}")
    }
}

fn format_cell_telemetry_summary(cell_index: usize, duration_ms: u64, t: &CellTelemetry) -> String {
    let sent_tok = format_compact_tokens(t.estimated_sent_tokens);
    let rem_tok = format_compact_tokens(t.estimated_context_remaining_tokens);
    let mut parts = vec![
        format!("cell {cell_index}"),
        format!("{duration_ms} ms"),
        format!("{sent_tok} output tokens shown (est)"),
    ];
    if t.output_metrics.was_truncated {
        parts.push("truncated".to_string());
    }
    if t.context_limit_tokens > 0 {
        parts.push(format!("{rem_tok} context remaining (est)"));
    }
    parts.join(" · ")
}

fn bound_utf8_tail(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut start = s.len().saturating_sub(max_bytes);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    format!("...{}", &s[start..])
}

fn session_descriptor_json(session_id: &str, model: &str, mode: &str) -> Value {
    json!({
        "sessionId": session_id,
        "models": {
            "currentModelId": model,
            "availableModels": available_models(model)
        },
        "modes": {
            "currentModeId": mode,
            "availableModes": available_modes()
        },
        "configOptions": build_config_options(model, mode)
    })
}

/// When running inside WSL Linux but invoked by a Windows host (like T3 Code), translate
/// `C:\foo\bar` or `C:/foo/bar` workspace paths into `/mnt/c/foo/bar`.
pub fn normalize_cwd(raw: &str) -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        let bytes = raw.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes[2] == b'\\' || bytes[2] == b'/')
        {
            let drive = (bytes[0] as char).to_ascii_lowercase();
            let rest = raw[3..].replace('\\', "/");
            let candidate = PathBuf::from(format!("/mnt/{drive}/{rest}"));
            if candidate.exists() {
                return candidate;
            }
        }
    }
    PathBuf::from(raw)
}

fn model_catalog(current: &str) -> Vec<(String, String)> {
    let mut models = vec![
        ("gpt-6.2-sol".to_string(), "GPT-6.2 Sol".to_string()),
        ("gpt-6.3-astra".to_string(), "GPT-6.3 Astra".to_string()),
        ("gpt-5.4".to_string(), "GPT-5.4".to_string()),
    ];
    if std::env::var("ANTHROPIC_API_KEY")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
    {
        models.push((
            "claude-sonnet-4-6".to_string(),
            "Claude Sonnet 4.6 (Anthropic)".to_string(),
        ));
        models.push((
            "claude-opus-4-6".to_string(),
            "Claude Opus 4.6 (Anthropic)".to_string(),
        ));
    }
    if !models.iter().any(|(id, _)| id == current) {
        models.insert(0, (current.to_string(), current.to_string()));
    }
    models
}

fn available_models(current: &str) -> Vec<Value> {
    model_catalog(current)
        .into_iter()
        .map(|(id, name)| json!({ "modelId": id, "name": name }))
        .collect()
}

fn available_modes() -> Vec<Value> {
    vec![
        json!({ "id": "python", "name": "Python REPL", "description": "Persistent Python 3 REPL with Rust workspace fs, apply_patch, ctx, jobs, agents, mcp" }),
        json!({ "id": "js", "name": "JS/Node REPL", "description": "Persistent Node.js async REPL with Rust workspace fs, apply_patch, ctx, jobs, agents, mcp" }),
        json!({ "id": "bash", "name": "Bash REPL", "description": "Persistent Bash shell REPL with bridged apply_patch, ctx, jobs, agents, mcp" }),
    ]
}

fn build_config_options(current_model: &str, current_mode: &str) -> Vec<Value> {
    let model_opts: Vec<Value> = model_catalog(current_model)
        .into_iter()
        .map(|(id, name)| json!({ "value": id, "name": name }))
        .collect();
    vec![
        json!({
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": current_model,
            "options": model_opts
        }),
        json!({
            "id": "mode",
            "name": "REPL Mode",
            "category": "mode",
            "type": "select",
            "currentValue": current_mode,
            "options": [
                { "value": "python", "name": "Python REPL" },
                { "value": "js", "name": "JS/Node REPL" },
                { "value": "bash", "name": "Bash REPL" }
            ]
        }),
    ]
}

fn extract_acp_prompt(params: &Value) -> (String, Vec<ImageAttachment>) {
    let blocks = params
        .get("prompt")
        .and_then(|p| p.as_array().or_else(|| p.get("content").and_then(|c| c.as_array())));
    if let Some(arr) = blocks {
        let mut parts = Vec::new();
        let mut images = Vec::new();
        for b in arr {
            let btype = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if btype == "image" {
                let data = b.get("data").and_then(|v| v.as_str()).unwrap_or("");
                let mime = b
                    .get("mimeType")
                    .or_else(|| b.get("mime_type"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("image/png");
                if !data.is_empty() {
                    images.push(ImageAttachment {
                        mime_type: mime.to_string(),
                        data_base64: data.to_string(),
                    });
                }
            } else if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                parts.push(t.to_string());
            } else if btype == "resource_link" {
                let uri = b.get("uri").and_then(|v| v.as_str()).unwrap_or("");
                let name = b.get("name").and_then(|v| v.as_str()).unwrap_or(uri);
                if !uri.is_empty() {
                    parts.push(format!("[resource: {name} ({uri})]"));
                }
            } else if let Some(res) = b.get("resource") {
                if let Some(t) = res.get("text").and_then(|v| v.as_str()) {
                    if let Some(uri) = res.get("uri").and_then(|v| v.as_str()) {
                        parts.push(format!("[resource {uri}]\n{t}"));
                    } else {
                        parts.push(t.to_string());
                    }
                } else if let Some(uri) = res.get("uri").and_then(|v| v.as_str()) {
                    parts.push(format!("[resource: {uri}]"));
                }
            }
        }
        return (parts.join("\n"), images);
    }
    let text = params
        .get("prompt")
        .and_then(|p| p.as_str())
        .unwrap_or_default()
        .to_string();
    (text, Vec::new())
}

async fn send_session_update<W: AsyncWrite + Unpin>(
    writer: &Arc<Mutex<W>>,
    session_id: &str,
    update: Value,
) -> Result<()> {
    send_json(
        writer,
        &json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": update
            }
        }),
    )
    .await
}

async fn send_json<W: AsyncWrite + Unpin>(writer: &Arc<Mutex<W>>, val: &Value) -> Result<()> {
    let mut line = serde_json::to_string(val)?;
    line.push('\n');
    let mut guard = writer.lock().await;
    guard.write_all(line.as_bytes()).await?;
    guard.flush().await?;
    Ok(())
}

/// Convert an internal `AgentEvent` to an ACP v1 `session/update` payload.
/// Backwards-compatible with standard ACP clients while attaching structured host-observed cell
/// operations (`_meta.seffle.op` / `_meta.seffle.operations`), per-cell output cost & context
/// headroom telemetry (`_meta.seffle.telemetry`), and standard `tool_call` / `tool_call_update`
/// rows for background jobs, waits, and child subagents without adding any tokens to model context.
pub fn agent_event_to_acp_update(
    ev: AgentEvent,
    repl_mode: ReplMode,
    saw_text_delta: &AtomicBool,
) -> Option<Value> {
    match ev {
        AgentEvent::TextDelta { delta } => {
            saw_text_delta.store(true, Ordering::SeqCst);
            Some(json!({
                "sessionUpdate": "agent_message_chunk",
                "content": { "type": "text", "text": delta }
            }))
        }
        AgentEvent::ReasoningDelta { delta } => Some(json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": { "type": "text", "text": delta }
        })),
        AgentEvent::StreamReset => {
            saw_text_delta.store(false, Ordering::SeqCst);
            Some(json!({
                "sessionUpdate": "agent_thought_chunk",
                "content": { "type": "text", "text": "\n[stream interrupted — retrying]\n" }
            }))
        }
        AgentEvent::ReplStarted { call_id, code, .. } => Some(json!({
            "sessionUpdate": "tool_call",
            "toolCallId": call_id,
            "title": "repl",
            "kind": "execute",
            "status": "in_progress",
            "rawInput": { "code": code }
        })),
        AgentEvent::ReplOpObserved { call_id, op, .. } => {
            let locations: Vec<Value> = op
                .paths
                .iter()
                .map(|p| json!({ "path": p }))
                .collect();
            let mut update = json!({
                "sessionUpdate": "tool_call_update",
                "toolCallId": call_id,
                "status": "in_progress",
                "_meta": {
                    "seffle": {
                        "op": op
                    }
                }
            });
            if !locations.is_empty() {
                update["locations"] = Value::Array(locations);
            }
            Some(update)
        }
        AgentEvent::ReplFinished {
            call_id,
            output,
            ops,
            telemetry,
            ..
        } => {
            let failed = output.error.is_some() || output.timed_out || output.state_lost;
            let rendered = output.format_for_model(repl_mode, 4000, None);
            let mut seen_paths = HashSet::new();
            let mut locations = Vec::new();
            for op in &ops.operations {
                for p in &op.paths {
                    if seen_paths.insert(p.clone()) {
                        locations.push(json!({ "path": p }));
                    }
                }
            }
            let summary =
                format_cell_telemetry_summary(output.cell_index, output.duration_ms, &telemetry);
            let mut update = json!({
                "sessionUpdate": "tool_call_update",
                "toolCallId": call_id,
                "status": if failed { "failed" } else { "completed" },
                "content": [{
                    "type": "content",
                    "content": { "type": "text", "text": rendered }
                }],
                "rawOutput": output,
                "_meta": {
                    "seffle": {
                        "operations": ops,
                        "telemetry": {
                            "cellIndex": output.cell_index,
                            "durationMs": output.duration_ms,
                            "rawOutputBytes": telemetry.output_metrics.raw_bytes,
                            "sentOutputBytes": telemetry.output_metrics.sent_bytes,
                            "truncatedBytes": telemetry.output_metrics.truncated_bytes,
                            "wasTruncated": telemetry.output_metrics.was_truncated,
                            "estimatedSentTokens": telemetry.estimated_sent_tokens,
                            "estimatedContextRemainingTokens": telemetry.estimated_context_remaining_tokens,
                            "contextLimitTokens": telemetry.context_limit_tokens,
                            "contextUtilization": telemetry.context_utilization,
                            "summary": summary
                        }
                    }
                }
            });
            if !locations.is_empty() {
                update["locations"] = Value::Array(locations);
            }
            Some(update)
        }
        AgentEvent::ContextRewound { report } => Some(json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": {
                "type": "text",
                "text": format!(
                    "\n[ctx.rewind -> {}: kept {} prefix blocks, collapsed {}, net freed ~{} tokens]\n",
                    report.target_label,
                    report.preserved_prefix_blocks,
                    report.collapsed_blocks,
                    report.net_tokens_freed
                )
            }
        })),
        AgentEvent::YieldWaiting { spec } => Some(wait_started_to_acp_tool_call("wait:1", &spec)),
        AgentEvent::YieldWoke { result } => Some(wait_finished_to_acp_tool_update("wait:1", &result)),
        AgentEvent::SteeringInjected { text } => Some(json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": {
                "type": "text",
                "text": format!("\n[mid-turn steering applied: {text}]\n")
            }
        })),
        AgentEvent::JobEvent { kind, snapshot, .. } => {
            Some(job_event_to_acp_tool_update(kind, &snapshot, false))
        }
        AgentEvent::JobOutputChunk { .. } => None,
        AgentEvent::SubagentEvent {
            parent_session_id,
            kind,
            snapshot,
        } => Some(subagent_event_to_acp_tool_update(
            &parent_session_id,
            kind,
            &snapshot,
        )),
        AgentEvent::TurnCompleted { .. } => None,
    }
}
