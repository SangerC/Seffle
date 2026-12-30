use crate::agent::AgentEvent;
use crate::config::{
    ReplMode, SeffleConfig, ToolFormat, model_context_limit, parse_mcp_servers_value,
};
use crate::daemon::SessionManager;
use crate::llm::ModelClient;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, mpsc};
use tracing::{error, info};

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

/// Thin native JSON-RPC 2.0 daemon adapter over Seffle's unified `SessionManager`.
/// Supports stdio, Unix domain sockets (on Unix), and authenticated TCP with non-blocking
/// multiplexed `session/prompt`, `session/cancel`, `session/steer`, and `session/load`.
pub struct SeffleDaemon {
    manager: Arc<SessionManager>,
    tcp_token: Option<String>,
}

impl SeffleDaemon {
    pub fn new(
        base_config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        tcp_token: Option<String>,
    ) -> Self {
        Self {
            manager: Arc::new(SessionManager::new(base_config, model)),
            tcp_token,
        }
    }

    pub fn from_manager(manager: Arc<SessionManager>, tcp_token: Option<String>) -> Self {
        Self { manager, tcp_token }
    }

    pub async fn serve_stdio(self: Arc<Self>) -> Result<()> {
        let stdin = tokio::io::stdin();
        let stdout = tokio::io::stdout();
        let res = tokio::select! {
            r = self.clone().serve_stream(stdin, stdout, false) => r,
            _ = shutdown_signal() => Ok(()),
        };
        self.manager.shutdown_all().await;
        res
    }

    #[cfg(unix)]
    pub async fn serve_unix(self: Arc<Self>, path: &Path) -> Result<()> {
        use std::os::unix::fs::{FileTypeExt, PermissionsExt};
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            if meta.file_type().is_socket() {
                let _ = std::fs::remove_file(path);
            } else {
                bail!(
                    "refusing to overwrite non-socket file at --socket path '{}'",
                    path.display()
                );
            }
        }
        let listener = tokio::net::UnixListener::bind(path)?;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        eprintln!("seffle JSON-RPC daemon listening on unix://{}", path.display());
        info!("seffle JSON-RPC daemon listening on unix://{}", path.display());
        loop {
            tokio::select! {
                _ = shutdown_signal() => {
                    self.manager.shutdown_all().await;
                    let _ = std::fs::remove_file(path);
                    return Ok(());
                }
                accepted = listener.accept() => {
                    let (stream, _) = accepted?;
                    let daemon = self.clone();
                    tokio::spawn(async move {
                        let (r, w) = stream.into_split();
                        if let Err(e) = daemon.serve_stream(r, w, false).await {
                            error!("unix client disconnected with error: {e:#}");
                        }
                    });
                }
            }
        }
    }

    pub async fn serve_tcp(self: Arc<Self>, addr: &str) -> Result<()> {
        let listener = TcpListener::bind(addr).await?;
        let token = self.tcp_token.clone().unwrap_or_else(|| {
            format!(
                "seffle_{}{}",
                uuid::Uuid::new_v4().simple(),
                uuid::Uuid::new_v4().simple()
            )
        });
        let authed_daemon = Arc::new(Self {
            manager: self.manager.clone(),
            tcp_token: Some(token.clone()),
        });
        eprintln!(
            "seffle JSON-RPC daemon listening on tcp://{addr} (authenticate with `seffle/authenticate` token: {token})"
        );
        info!("seffle JSON-RPC daemon listening on tcp://{addr}");
        loop {
            tokio::select! {
                _ = shutdown_signal() => {
                    authed_daemon.manager.shutdown_all().await;
                    return Ok(());
                }
                accepted = listener.accept() => {
                    let (socket, peer) = accepted?;
                    info!("accepted JSON-RPC client from {peer}");
                    let daemon = authed_daemon.clone();
                    tokio::spawn(async move {
                        let (r, w) = socket.into_split();
                        if let Err(e) = daemon.serve_stream(r, w, true).await {
                            error!("client {peer} disconnected with error: {e:#}");
                        }
                    });
                }
            }
        }
    }

    async fn serve_stream<R, W>(
        self: Arc<Self>,
        reader: R,
        writer: W,
        require_auth: bool,
    ) -> Result<()>
    where
        R: AsyncRead + Unpin,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let writer = Arc::new(Mutex::new(writer));
        let mut lines = BufReader::new(reader).lines();
        let mut authenticated = !require_auth;

        while let Ok(Some(line)) = lines.next_line().await {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
                Ok(r) => r,
                Err(e) => {
                    let resp = JsonRpcResponse {
                        jsonrpc: "2.0",
                        id: Value::Null,
                        result: None,
                        error: Some(JsonRpcError {
                            code: -32700,
                            message: format!("parse error: {e}"),
                        }),
                    };
                    let _ = write_json_line(&writer, &resp).await;
                    if require_auth {
                        break;
                    }
                    continue;
                }
            };

            let id = req.id.clone();

            if req.method == "seffle/authenticate" {
                let supplied = req
                    .params
                    .get("token")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let ok = self.tcp_token.as_deref().is_none_or(|expected| {
                    constant_time_eq(supplied.as_bytes(), expected.as_bytes())
                });
                authenticated = ok;
                if let Some(req_id) = id {
                    let resp = if ok {
                        JsonRpcResponse {
                            jsonrpc: "2.0",
                            id: req_id,
                            result: Some(json!({ "authenticated": true })),
                            error: None,
                        }
                    } else {
                        JsonRpcResponse {
                            jsonrpc: "2.0",
                            id: req_id,
                            result: None,
                            error: Some(JsonRpcError {
                                code: -32001,
                                message: "invalid authentication token".into(),
                            }),
                        }
                    };
                    write_json_line(&writer, &resp).await?;
                }
                if !ok {
                    break;
                }
                continue;
            }

            if !authenticated {
                if let Some(req_id) = id {
                    let resp = JsonRpcResponse {
                        jsonrpc: "2.0",
                        id: req_id,
                        result: None,
                        error: Some(JsonRpcError {
                            code: -32001,
                            message:
                                "unauthenticated: call `seffle/authenticate` with valid token first"
                                    .into(),
                        }),
                    };
                    write_json_line(&writer, &resp).await?;
                }
                continue;
            }

            // Keep the connection read loop strictly lock-free & disk-I/O-free so `session/cancel`
            // and `session/steer` are ALWAYS instant!
            let is_fast_inline = matches!(
                req.method.as_str(),
                "seffle/initialize" | "initialize" | "session/cancel" | "session/steer"
            );
            if !is_fast_inline {
                let daemon = self.clone();
                let w_clone = writer.clone();
                tokio::spawn(async move {
                    let outcome = if req.method == "session/prompt" {
                        daemon.handle_prompt(req.params, w_clone.clone()).await
                    } else {
                        daemon.dispatch_sync(&req.method, req.params).await
                    };
                    if let Some(req_id) = id {
                        let resp = match outcome {
                            Ok(result) => JsonRpcResponse {
                                jsonrpc: "2.0",
                                id: req_id,
                                result: Some(result),
                                error: None,
                            },
                            Err(e) => JsonRpcResponse {
                                jsonrpc: "2.0",
                                id: req_id,
                                result: None,
                                error: Some(JsonRpcError {
                                    code: -32000,
                                    message: format!("{e:#}"),
                                }),
                            },
                        };
                        let _ = write_json_line(&w_clone, &resp).await;
                    }
                });
                continue;
            }

            let outcome = self.dispatch_sync(&req.method, req.params).await;

            if let Some(req_id) = id {
                let resp = match outcome {
                    Ok(result) => JsonRpcResponse {
                        jsonrpc: "2.0",
                        id: req_id,
                        result: Some(result),
                        error: None,
                    },
                    Err(e) => JsonRpcResponse {
                        jsonrpc: "2.0",
                        id: req_id,
                        result: None,
                        error: Some(JsonRpcError {
                            code: -32000,
                            message: format!("{e:#}"),
                        }),
                    },
                };
                write_json_line(&writer, &resp).await?;
            }
        }
        Ok(())
    }

    async fn handle_prompt<W: AsyncWrite + Unpin + Send + 'static>(
        &self,
        params: Value,
        writer: Arc<Mutex<W>>,
    ) -> Result<Value> {
        let session_id = params
            .get("session_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("missing session_id"))?
            .to_string();
        let prompt = params
            .get("prompt")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("missing prompt"))?
            .to_string();

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
        let w_clone = writer.clone();
        let sid_clone = session_id.clone();
        let pump = tokio::spawn(async move {
            while let Some(ev) = ev_rx.recv().await {
                let notif = json!({
                    "jsonrpc": "2.0",
                    "method": "seffle/event",
                    "params": {
                        "session_id": sid_clone,
                        "event": ev
                    }
                });
                let _ = write_json_line(&w_clone, &notif).await;
            }
        });

        let summary = self
            .manager
            .prompt(&session_id, &prompt, Some(ev_tx))
            .await?;
        let _ = pump.await;
        Ok(serde_json::to_value(summary)?)
    }

    async fn dispatch_sync(&self, method: &str, params: Value) -> Result<Value> {
        match method {
            "seffle/initialize" | "initialize" => Ok(json!({
                "name": "seffle",
                "version": env!("CARGO_PKG_VERSION"),
                "default_model": self.manager.base_config().model,
                "default_repl_mode": self.manager.base_config().repl_mode,
                "capabilities": {
                    "repl_modes": ["python", "bash", "js"],
                    "context_control": ["stats", "checkpoint", "rewind", "compact"],
                    "reactive_jobs": true,
                    "subagents_as_code": true,
                    "subagent_control": true,
                    "cell_operations": true,
                    "repl_var_recovery": true,
                    "mcp_as_code": true,
                    "session_journal": true,
                    "mid_turn_steering": true
                }
            })),
            "session/create" => {
                let mut cfg = self.manager.base_config().clone();
                if let Some(cwd) = params.get("cwd").and_then(|v| v.as_str()) {
                    cfg.cwd = PathBuf::from(cwd);
                }
                if let Some(m) = params.get("model").and_then(|v| v.as_str()) {
                    cfg.model = m.to_string();
                    cfg.context_limit_tokens = model_context_limit(&cfg.model);
                }
                if let Some(mode) = params.get("repl_mode").and_then(|v| v.as_str()) {
                    cfg.repl_mode = mode.parse::<ReplMode>().map_err(anyhow::Error::msg)?;
                }
                if let Some(tf) = params.get("tool_format").and_then(|v| v.as_str()) {
                    cfg.tool_format = tf.parse::<ToolFormat>().map_err(anyhow::Error::msg)?;
                }
                // Discover MCP servers strictly for this session's `cwd` (respecting repo trust!).
                cfg.mcp_servers = crate::config::discover_mcp_servers_opts(
                    &cfg.cwd,
                    cfg.explicit_mcp_config.as_deref(),
                    cfg.trust_repo_mcp,
                );
                if let Some(mcps) = params.get("mcp_servers").or_else(|| params.get("mcpServers")) {
                    for srv in parse_mcp_servers_value(mcps) {
                        cfg.mcp_servers.retain(|existing| existing.name != srv.name);
                        cfg.mcp_servers.push(srv);
                    }
                }
                let info = self.manager.create_session(cfg).await?;
                Ok(json!({
                    "session_id": info.session_id,
                    "model": info.model,
                    "repl_mode": info.repl_mode
                }))
            }
            "session/load" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let cwd = params.get("cwd").and_then(|v| v.as_str()).map(PathBuf::from);
                let extra_mcp = params
                    .get("mcp_servers")
                    .or_else(|| params.get("mcpServers"))
                    .map(parse_mcp_servers_value)
                    .unwrap_or_default();
                let info = self
                    .manager
                    .load_session(session_id, cwd, &extra_mcp)
                    .await?;
                Ok(json!({
                    "session_id": info.session_id,
                    "model": info.model,
                    "repl_mode": info.repl_mode,
                    "cwd": info.cwd
                }))
            }
            "session/cancel" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let cancelled = self.manager.cancel(session_id).await;
                Ok(json!({ "cancelled": cancelled }))
            }
            "session/steer" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let text = params
                    .get("text")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing text"))?
                    .to_string();
                self.manager.steer(session_id, text).await?;
                Ok(json!({ "queued": true }))
            }
            "job/list" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let jobs = self.manager.list_jobs(session_id).await?;
                Ok(json!({
                    "session_id": session_id,
                    "jobs": jobs
                }))
            }
            "job/kill" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let job_id = params
                    .get("job_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing job_id"))?;
                let snap = self.manager.kill_job(session_id, job_id).await?;
                Ok(serde_json::to_value(snap)?)
            }
            "subagent/list" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let children = self.manager.list_subagents(session_id).await?;
                Ok(json!({
                    "session_id": session_id,
                    "subagents": children
                }))
            }
            "subagent/cancel" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let agent_id = params
                    .get("agent_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing agent_id"))?;
                let res = self.manager.cancel_subagent(session_id, agent_id).await?;
                Ok(serde_json::to_value(res)?)
            }
            "subagent/steer" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let agent_id = params
                    .get("agent_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing agent_id"))?;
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
            "session/eval" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let code = params
                    .get("code")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing code"))?;
                let timeout_ms = params.get("timeout_ms").and_then(|v| v.as_u64());
                let out = self
                    .manager
                    .eval_direct(session_id, code, timeout_ms)
                    .await?;
                Ok(serde_json::to_value(out)?)
            }
            "session/context_stats" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let stats = self.manager.context_stats(session_id).await?;
                Ok(serde_json::to_value(stats)?)
            }
            "session/list" => {
                let live = self.manager.list_live_sessions().await;
                let persisted = self.manager.list_persisted_sessions();
                Ok(json!({
                    "sessions": live,
                    "persisted": persisted
                }))
            }
            "session/close" => {
                let session_id = params
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("missing session_id"))?;
                let closed = self.manager.close_session(session_id).await;
                Ok(json!({ "closed": closed }))
            }
            other => bail!("unknown method '{other}'"),
        }
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut t) = term {
                    t.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

async fn write_json_line<W: AsyncWrite + Unpin, T: Serialize>(
    writer: &Arc<Mutex<W>>,
    msg: &T,
) -> Result<()> {
    let mut line = serde_json::to_string(msg)?;
    line.push('\n');
    let mut guard = writer.lock().await;
    guard.write_all(line.as_bytes()).await?;
    guard.flush().await?;
    Ok(())
}
