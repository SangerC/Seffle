use crate::config::{McpServerConfig, McpTransportConfig};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use futures_util::StreamExt;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin};
use tokio::sync::{Mutex, RwLock, oneshot, watch};
use tokio::time::Duration;
use tracing::{debug, warn};

const MCP_STARTUP_TIMEOUT_SECS: u64 = 15;
const MCP_CALL_TIMEOUT_SECS: u64 = 30;
const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
const MAX_ACTIVE_MCP_TASKS: usize = 32;
const MAX_RETAINED_MCP_TASKS: usize = 256;
const MAX_COMPACT_DESC_CHARS: usize = 140;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub server: String,
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpResourceInfo {
    pub server: String,
    pub uri: String,
    pub name: String,
    pub description: String,
    pub mime_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpPromptInfo {
    pub server: String,
    pub name: String,
    pub description: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerSummary {
    pub name: String,
    pub transport: String,
    #[serde(default)]
    pub connected: bool,
    pub tools_count: usize,
    pub resources_count: usize,
    pub prompts_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpTaskStatus {
    Running,
    Completed,
    Failed { error: String },
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpTaskSnapshot {
    pub id: String,
    pub server: String,
    pub tool: String,
    pub status: McpTaskStatus,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

struct McpTaskEntry {
    snap: McpTaskSnapshot,
    abort_handle: Option<tokio::task::AbortHandle>,
    bg_notified: bool,
}

impl McpTaskEntry {
    fn is_done(&self) -> bool {
        !matches!(self.snap.status, McpTaskStatus::Running)
    }
}

#[async_trait]
trait McpTransport: Send + Sync {
    fn kind(&self) -> &'static str;
    async fn rpc(&self, method: &str, params: Value, timeout: Duration) -> Result<Value>;
    async fn notify(&self, method: &str, params: Value) -> Result<()>;
}

// ============================================================================
// 1. Stdio MCP Transport (concurrent reader task + pending-request map)
// ============================================================================

struct StdioTransport {
    #[allow(dead_code)]
    child: Mutex<Child>,
    scratch_dir: Option<PathBuf>,
    stdin: Arc<Mutex<ChildStdin>>,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value>>>>>,
    alive: Arc<AtomicBool>,
    reader_task: tokio::task::JoinHandle<()>,
    next_id: AtomicU64,
}

impl Drop for StdioTransport {
    fn drop(&mut self) {
        self.reader_task.abort();
        if let Some(dir) = &self.scratch_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

impl StdioTransport {
    async fn spawn(
        command: &str,
        args: &[String],
        env: &HashMap<String, String>,
        cwd: Option<&Path>,
        sandbox_mode: crate::sandbox::SandboxMode,
    ) -> Result<Self> {
        let norm_cmd = normalize_wsl_path_if_needed(command);
        let norm_args: Vec<String> = args
            .iter()
            .map(|a| normalize_wsl_path_if_needed(a))
            .collect();

        let fallback_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let effective_cwd = cwd.unwrap_or(&fallback_cwd);
        let scratch_dir = if sandbox_mode.is_confined() {
            Some(crate::sandbox::make_private_scratch_dir("seffle-mcp")?)
        } else {
            None
        };

        let (mut cmd, _sb_guard) = crate::sandbox::confined_command(
            &norm_cmd,
            &norm_args,
            effective_cwd,
            scratch_dir.as_deref(),
            &[],
            sandbox_mode,
        )?;
        // Scrub harness LLM/daemon secrets from child MCP server environments by default;
        // explicit entries in the server's `env` map applied right after still work if intended.
        for key in crate::config::SCRUBBED_CHILD_ENV_KEYS {
            cmd.env_remove(key);
        }
        cmd.envs(env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn stdio MCP server `{norm_cmd}`"))?;
        let stdin = Arc::new(Mutex::new(
            child.stdin.take().context("MCP child missing stdin")?,
        ));
        let stdout = BufReader::new(child.stdout.take().context("MCP child missing stdout")?);
        let pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value>>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let alive = Arc::new(AtomicBool::new(true));

        let pending_bg = pending.clone();
        let stdin_bg = stdin.clone();
        let alive_bg = alive.clone();
        let reader_task = tokio::spawn(async move {
            let mut lines = stdout.lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: Value = match serde_json::from_str(trimmed) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                // Handle inbound server requests (e.g. `ping`)
                if let Some(inbound_method) = val.get("method").and_then(|v| v.as_str()) {
                    if let Some(req_id) = val.get("id").cloned() {
                        let reply = if inbound_method == "ping" {
                            json!({ "jsonrpc": "2.0", "id": req_id, "result": {} })
                        } else {
                            json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": { "code": -32601, "message": format!("method '{inbound_method}' not supported") }
                            })
                        };
                        let _ = Self::write_raw(&stdin_bg, &reply).await;
                    }
                    continue;
                }
                if let Some(rid) = val.get("id").and_then(|v| v.as_u64()) {
                    if let Some(tx) = pending_bg.lock().await.remove(&rid) {
                        if let Some(err) = val.get("error") {
                            let _ = tx.send(Err(anyhow::anyhow!("MCP error on id={rid}: {err}")));
                        } else {
                            let _ = tx.send(Ok(val.get("result").cloned().unwrap_or(Value::Null)));
                        }
                    }
                }
            }
            alive_bg.store(false, Ordering::SeqCst);
            // Fail all remaining in-flight callers immediately if the stdio server exits!
            let mut map = pending_bg.lock().await;
            for (_, tx) in map.drain() {
                let _ = tx.send(Err(anyhow::anyhow!("MCP stdio server closed stdout")));
            }
        });

        Ok(Self {
            child: Mutex::new(child),
            scratch_dir,
            stdin,
            pending,
            alive,
            reader_task,
            next_id: AtomicU64::new(1),
        })
    }

    async fn write_raw(stdin: &Arc<Mutex<ChildStdin>>, msg: &Value) -> Result<()> {
        let mut line = serde_json::to_string(msg)?;
        line.push('\n');
        let mut guard = stdin.lock().await;
        guard.write_all(line.as_bytes()).await?;
        guard.flush().await?;
        Ok(())
    }
}

#[async_trait]
impl McpTransport for StdioTransport {
    fn kind(&self) -> &'static str {
        "stdio"
    }

    async fn notify(&self, method: &str, params: Value) -> Result<()> {
        Self::write_raw(
            &self.stdin,
            &json!({
                "jsonrpc": "2.0",
                "method": method,
                "params": params
            }),
        )
        .await
    }

    async fn rpc(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        if !self.alive.load(Ordering::SeqCst) {
            bail!("MCP stdio transport closed");
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);

        if let Err(e) = Self::write_raw(
            &self.stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params
            }),
        )
        .await
        {
            self.pending.lock().await.remove(&id);
            return Err(e);
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => bail!("MCP stdio server closed while waiting for '{method}'"),
            Err(_) => {
                self.pending.lock().await.remove(&id);
                bail!("MCP stdio request '{method}' timed out after {}s", timeout.as_secs())
            }
        }
    }
}

// ============================================================================
// 2. Streamable HTTP MCP Transport (2025-03-26 spec: JSON + SSE responses)
// ============================================================================

struct StreamableHttpTransport {
    client: reqwest::Client,
    url: String,
    headers: HashMap<String, String>,
    session_id: RwLock<Option<String>>,
    next_id: AtomicU64,
}

impl StreamableHttpTransport {
    fn new(url: String, headers: HashMap<String, String>) -> Result<Self> {
        let client = reqwest::Client::builder()
            .user_agent("seffle-mcp/0.1.0")
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        Ok(Self {
            client,
            url,
            headers,
            session_id: RwLock::new(None),
            next_id: AtomicU64::new(1),
        })
    }

    async fn build_post(&self, timeout: Duration) -> reqwest::RequestBuilder {
        let mut req = self
            .client
            .post(&self.url)
            .timeout(timeout)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION);

        if let Some(sid) = self.session_id.read().await.as_deref() {
            req = req.header("MCP-Session-Id", sid);
        }
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        req
    }
}

#[async_trait]
impl McpTransport for StreamableHttpTransport {
    fn kind(&self) -> &'static str {
        "http"
    }

    async fn notify(&self, method: &str, params: Value) -> Result<()> {
        let body = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let resp = self
            .build_post(Duration::from_secs(10))
            .await
            .json(&body)
            .send()
            .await
            .with_context(|| format!("MCP HTTP notify '{method}' failed"))?;

        if let Some(sid) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
        {
            *self.session_id.write().await = Some(sid.to_string());
        }
        // Notifications may return 200, 202 Accepted, or 204 No Content.
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("MCP HTTP notify '{method}' failed ({status}): {text}");
        }
        Ok(())
    }

    async fn rpc(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let body = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let resp = self
            .build_post(timeout)
            .await
            .json(&body)
            .send()
            .await
            .with_context(|| format!("MCP HTTP request '{method}' to {} failed", self.url))?;

        if let Some(sid) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
        {
            *self.session_id.write().await = Some(sid.to_string());
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("MCP HTTP error ({status}) on '{method}': {text}");
        }

        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if content_type.contains("text/event-stream") {
            return read_jsonrpc_from_sse_stream(resp, id, method, timeout).await;
        }

        let val: Value = resp
            .json()
            .await
            .with_context(|| format!("failed to parse MCP HTTP JSON response for '{method}'"))?;
        extract_jsonrpc_result(&val, method)
    }
}

/// Stream a Streamable-HTTP SSE response incrementally and return as soon as the matching
/// JSON-RPC response frame arrives (never blocks waiting for stream EOF!).
async fn read_jsonrpc_from_sse_stream(
    resp: reqwest::Response,
    expected_id: u64,
    method: &str,
    timeout: Duration,
) -> Result<Value> {
    let deadline = tokio::time::Instant::now() + timeout;
    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut data_lines: Vec<String> = Vec::new();

    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            bail!("MCP HTTP SSE response for '{method}' timed out");
        }
        let next = tokio::time::timeout(remaining, stream.next())
            .await
            .map_err(|_| anyhow::anyhow!("MCP HTTP SSE response for '{method}' timed out"))?;
        let Some(chunk_res) = next else {
            break;
        };
        let chunk = chunk_res.context("error reading MCP HTTP SSE chunk")?;
        buf.extend_from_slice(&chunk);

        while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = buf.drain(..=nl).collect();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if line.is_empty() {
                if !data_lines.is_empty() {
                    let joined = data_lines.join("\n");
                    data_lines.clear();
                    if let Ok(val) = serde_json::from_str::<Value>(&joined) {
                        if val.get("id").and_then(|v| v.as_u64()) == Some(expected_id)
                            && val.get("method").is_none()
                        {
                            return extract_jsonrpc_result(&val, method);
                        }
                    }
                }
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
            }
        }
    }

    if !data_lines.is_empty() {
        let joined = data_lines.join("\n");
        if let Ok(val) = serde_json::from_str::<Value>(&joined) {
            if val.get("id").and_then(|v| v.as_u64()) == Some(expected_id)
                && val.get("method").is_none()
            {
                return extract_jsonrpc_result(&val, method);
            }
        }
    }
    bail!("MCP SSE response for '{method}' contained no JSON-RPC reply matching id={expected_id}")
}

fn extract_jsonrpc_result(val: &Value, method: &str) -> Result<Value> {
    if let Some(err) = val.get("error") {
        bail!("MCP error on '{method}': {err}");
    }
    Ok(val.get("result").cloned().unwrap_or(Value::Null))
}

// ============================================================================
// 3. Legacy HTTP+SSE MCP Transport (2024-11-05 spec)
// ============================================================================

struct LegacySseTransport {
    client: reqwest::Client,
    post_url: String,
    headers: HashMap<String, String>,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value>>>>>,
    alive: Arc<AtomicBool>,
    next_id: AtomicU64,
    _reader_task: tokio::task::JoinHandle<()>,
}

impl LegacySseTransport {
    async fn connect(sse_url: String, headers: HashMap<String, String>) -> Result<Self> {
        let client = reqwest::Client::builder()
            .user_agent("seffle-mcp/0.1.0")
            .connect_timeout(Duration::from_secs(10))
            .build()?;

        let mut req = client.get(&sse_url).header("Accept", "text/event-stream");
        for (k, v) in &headers {
            req = req.header(k, v);
        }
        let resp = tokio::time::timeout(Duration::from_secs(MCP_STARTUP_TIMEOUT_SECS), req.send())
            .await
            .context("timed out connecting to MCP SSE endpoint")??;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("MCP SSE connect failed ({status}): {text}");
        }

        let pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value>>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let alive = Arc::new(AtomicBool::new(true));
        let (ep_tx, ep_rx) = oneshot::channel::<String>();

        let base_url = reqwest::Url::parse(&sse_url)?;
        let pending_c = pending.clone();
        let alive_c = alive.clone();

        let reader_task = tokio::spawn(async move {
            let mut stream = resp.bytes_stream();
            let mut buf: Vec<u8> = Vec::with_capacity(4096);
            let mut event_name = String::new();
            let mut data_lines: Vec<String> = Vec::new();
            let mut ep_sender = Some(ep_tx);

            while let Some(Ok(chunk)) = stream.next().await {
                buf.extend_from_slice(&chunk);
                while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                    let mut line_bytes: Vec<u8> = buf.drain(..=nl).collect();
                    if line_bytes.last() == Some(&b'\n') {
                        line_bytes.pop();
                    }
                    if line_bytes.last() == Some(&b'\r') {
                        line_bytes.pop();
                    }
                    let line = String::from_utf8_lossy(&line_bytes).into_owned();
                    if line.is_empty() {
                        if !data_lines.is_empty() {
                            let joined = data_lines.join("\n");
                            if event_name == "endpoint" {
                                if let Some(tx) = ep_sender.take() {
                                    if let Ok(resolved) = base_url.join(joined.trim()) {
                                        let same_origin = resolved.scheme() == base_url.scheme()
                                            && resolved.host_str() == base_url.host_str()
                                            && resolved.port_or_known_default()
                                                == base_url.port_or_known_default();
                                        if same_origin {
                                            let _ = tx.send(resolved.to_string());
                                        } else {
                                            warn!(
                                                "refusing cross-origin MCP SSE endpoint redirect: {} (base={})",
                                                resolved, base_url
                                            );
                                        }
                                    }
                                }
                            } else if let Ok(val) = serde_json::from_str::<Value>(&joined) {
                                if val.get("method").is_none() {
                                    if let Some(id) = val.get("id").and_then(|v| v.as_u64()) {
                                        if let Some(tx) = pending_c.lock().await.remove(&id) {
                                            let res = if let Some(err) = val.get("error") {
                                                Err(anyhow::anyhow!("MCP SSE error: {err}"))
                                            } else {
                                                Ok(val.get("result").cloned().unwrap_or(Value::Null))
                                            };
                                            let _ = tx.send(res);
                                        }
                                    }
                                }
                            }
                        }
                        event_name.clear();
                        data_lines.clear();
                    } else if let Some(rest) = line.strip_prefix("event:") {
                        event_name = rest.trim().to_string();
                    } else if let Some(rest) = line.strip_prefix("data:") {
                        data_lines.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
                    }
                }
            }
            alive_c.store(false, Ordering::SeqCst);
            // Fail any in-flight waiters immediately if the SSE stream drops!
            let drained: Vec<_> = pending_c.lock().await.drain().collect();
            for (_, tx) in drained {
                let _ = tx.send(Err(anyhow::anyhow!("MCP SSE stream closed")));
            }
        });

        let post_url = match tokio::time::timeout(Duration::from_secs(MCP_STARTUP_TIMEOUT_SECS), ep_rx).await {
            Ok(Ok(url)) => url,
            Ok(Err(e)) => {
                reader_task.abort();
                return Err(e).context("MCP SSE stream closed before sending `endpoint` event");
            }
            Err(_) => {
                reader_task.abort();
                bail!("timed out waiting for MCP SSE `endpoint` event");
            }
        };

        Ok(Self {
            client,
            post_url,
            headers,
            pending,
            alive,
            next_id: AtomicU64::new(1),
            _reader_task: reader_task,
        })
    }
}

impl Drop for LegacySseTransport {
    fn drop(&mut self) {
        self._reader_task.abort();
    }
}

#[async_trait]
impl McpTransport for LegacySseTransport {
    fn kind(&self) -> &'static str {
        "sse"
    }

    async fn notify(&self, method: &str, params: Value) -> Result<()> {
        let mut req = self
            .client
            .post(&self.post_url)
            .timeout(Duration::from_secs(10))
            .json(&json!({
                "jsonrpc": "2.0",
                "method": method,
                "params": params
            }));
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        let resp = req.send().await?;
        if !resp.status().is_success() {
            let st = resp.status();
            bail!("MCP SSE notify '{method}' failed ({st})");
        }
        Ok(())
    }

    async fn rpc(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        if !self.alive.load(Ordering::SeqCst) {
            bail!("MCP SSE transport closed");
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);

        let mut req = self
            .client
            .post(&self.post_url)
            .timeout(timeout)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params
            }));
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }

        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                self.pending.lock().await.remove(&id);
                return Err(e.into());
            }
        };
        if !resp.status().is_success() {
            self.pending.lock().await.remove(&id);
            let st = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("MCP SSE POST '{method}' failed ({st}): {text}");
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => bail!("MCP SSE channel closed while waiting for '{method}'"),
            Err(_) => {
                self.pending.lock().await.remove(&id);
                bail!("MCP SSE request '{method}' timed out after {}s", timeout.as_secs())
            }
        }
    }
}

// ============================================================================
// Unified McpServer & McpManager (Tools, Resources, Prompts, Alias Normalization)
// ============================================================================

struct ConnectedMcpServer {
    name: String,
    transport: Box<dyn McpTransport>,
    tools: Vec<McpToolInfo>,
    resources: Vec<McpResourceInfo>,
    prompts: Vec<McpPromptInfo>,
}

impl ConnectedMcpServer {
    async fn connect(
        cfg: &McpServerConfig,
        cwd: Option<&Path>,
        sandbox_mode: crate::sandbox::SandboxMode,
    ) -> Result<Self> {
        let resolved = resolve_transport(&cfg.name, &cfg.transport)?;
        let transport: Box<dyn McpTransport> = match &resolved {
            McpTransportConfig::Stdio { command, args, env } => {
                Box::new(StdioTransport::spawn(command, args, env, cwd, sandbox_mode).await?)
            }
            McpTransportConfig::Http { url, headers } => {
                Box::new(StreamableHttpTransport::new(url.clone(), headers.clone())?)
            }
            McpTransportConfig::Sse { url, headers } => {
                Box::new(LegacySseTransport::connect(url.clone(), headers.clone()).await?)
            }
        };

        let init = transport
            .rpc(
                "initialize",
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": { "name": "seffle", "version": env!("CARGO_PKG_VERSION") }
                }),
                Duration::from_secs(MCP_STARTUP_TIMEOUT_SECS),
            )
            .await
            .with_context(|| format!("MCP server '{}' initialize failed", cfg.name))?;

        let _ = transport.notify("notifications/initialized", json!({})).await;

        let caps = init.get("capabilities").cloned().unwrap_or_else(|| json!({}));

        // Discover tools (paginated)
        let tools = fetch_tools(&cfg.name, transport.as_ref()).await.unwrap_or_default();

        // Discover resources if capability advertised
        let resources = if caps.get("resources").is_some() {
            fetch_resources(&cfg.name, transport.as_ref()).await.unwrap_or_default()
        } else {
            Vec::new()
        };

        // Discover prompts if capability advertised
        let prompts = if caps.get("prompts").is_some() {
            fetch_prompts(&cfg.name, transport.as_ref()).await.unwrap_or_default()
        } else {
            Vec::new()
        };

        debug!(
            "connected MCP server '{}' ({}) — {} tools, {} resources, {} prompts",
            cfg.name,
            transport.kind(),
            tools.len(),
            resources.len(),
            prompts.len()
        );

        Ok(Self {
            name: cfg.name.clone(),
            transport,
            tools,
            resources,
            prompts,
        })
    }
}

async fn fetch_tools(server: &str, transport: &dyn McpTransport) -> Result<Vec<McpToolInfo>> {
    let mut out = Vec::new();
    let mut cursor: Option<String> = None;
    for _ in 0..32 {
        let params = match &cursor {
            Some(c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let res = transport
            .rpc("tools/list", params, Duration::from_secs(MCP_STARTUP_TIMEOUT_SECS))
            .await?;
        if let Some(arr) = res.get("tools").and_then(|v| v.as_array()) {
            for t in arr {
                let name = t.get("name").and_then(|v| v.as_str()).unwrap_or_default().to_string();
                if name.is_empty() {
                    continue;
                }
                out.push(McpToolInfo {
                    server: server.to_string(),
                    name,
                    description: t
                        .get("description")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string(),
                    input_schema: t
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({ "type": "object" })),
                });
            }
        }
        cursor = res
            .get("nextCursor")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        if cursor.is_none() {
            break;
        }
    }
    Ok(out)
}

async fn fetch_resources(server: &str, transport: &dyn McpTransport) -> Result<Vec<McpResourceInfo>> {
    let mut out = Vec::new();
    let mut cursor: Option<String> = None;
    for _ in 0..32 {
        let params = match &cursor {
            Some(c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let res = transport
            .rpc("resources/list", params, Duration::from_secs(MCP_STARTUP_TIMEOUT_SECS))
            .await?;
        if let Some(arr) = res.get("resources").and_then(|v| v.as_array()) {
            for r in arr {
                let uri = r.get("uri").and_then(|v| v.as_str()).unwrap_or_default().to_string();
                if uri.is_empty() {
                    continue;
                }
                out.push(McpResourceInfo {
                    server: server.to_string(),
                    uri,
                    name: r.get("name").and_then(|v| v.as_str()).unwrap_or_default().to_string(),
                    description: r
                        .get("description")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string(),
                    mime_type: r.get("mimeType").and_then(|v| v.as_str()).map(ToString::to_string),
                });
            }
        }
        cursor = res
            .get("nextCursor")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        if cursor.is_none() {
            break;
        }
    }
    Ok(out)
}

async fn fetch_prompts(server: &str, transport: &dyn McpTransport) -> Result<Vec<McpPromptInfo>> {
    let mut out = Vec::new();
    let mut cursor: Option<String> = None;
    for _ in 0..32 {
        let params = match &cursor {
            Some(c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let res = transport
            .rpc("prompts/list", params, Duration::from_secs(MCP_STARTUP_TIMEOUT_SECS))
            .await?;
        if let Some(arr) = res.get("prompts").and_then(|v| v.as_array()) {
            for p in arr {
                let name = p.get("name").and_then(|v| v.as_str()).unwrap_or_default().to_string();
                if name.is_empty() {
                    continue;
                }
                out.push(McpPromptInfo {
                    server: server.to_string(),
                    name,
                    description: p
                        .get("description")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string(),
                    arguments: p.get("arguments").cloned().unwrap_or_else(|| json!([])),
                });
            }
        }
        cursor = res
            .get("nextCursor")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        if cursor.is_none() {
            break;
        }
    }
    Ok(out)
}

fn normalize_ident(s: &str) -> String {
    s.chars()
        .map(|c| if c == '-' { '_' } else { c.to_ascii_lowercase() })
        .collect()
}

fn flatten_ident(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '-' && *c != '_')
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// When running under WSL Linux with a Windows ACP host, translate `C:\...` stdio commands/paths.
fn normalize_wsl_path_if_needed(raw: &str) -> String {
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
            return format!("/mnt/{drive}/{rest}");
        }
    }
    raw.to_string()
}

/// Manages stdio, Streamable HTTP, and SSE MCP servers with **lazy on-demand connection**
/// (zero startup penalty on `session/new` when MCP servers aren't touched!) and exposes their
/// tools, resources, prompts, and Rust-managed async `mcp.spawn` tasks as native REPL functions.
#[derive(Clone)]
pub struct McpManager {
    cwd: Option<PathBuf>,
    sandbox_mode: crate::sandbox::SandboxMode,
    configs: Arc<RwLock<HashMap<String, McpServerConfig>>>,
    alias_to_name: Arc<RwLock<HashMap<String, String>>>,
    connected: Arc<RwLock<HashMap<String, Arc<ConnectedMcpServer>>>>,
    connect_locks: Arc<RwLock<HashMap<String, Arc<Mutex<()>>>>>,
    tasks: Arc<RwLock<HashMap<String, Arc<Mutex<McpTaskEntry>>>>>,
    task_state_tx: Arc<watch::Sender<u64>>,
    task_counter: Arc<AtomicUsize>,
}

impl Default for McpManager {
    fn default() -> Self {
        Self::register_lazy(&[])
    }
}

impl McpManager {
    /// Register MCP server configs lazily (connections are established on first access, or
    /// eagerly via `connect_all()` when desired).
    pub fn register_lazy(configs: &[McpServerConfig]) -> Self {
        Self::register_lazy_in_cwd_with_sandbox(
            configs,
            None,
            crate::sandbox::SandboxMode::DangerFullAccess,
        )
    }

    pub fn register_lazy_in_cwd(configs: &[McpServerConfig], cwd: Option<PathBuf>) -> Self {
        Self::register_lazy_in_cwd_with_sandbox(
            configs,
            cwd,
            crate::sandbox::SandboxMode::DangerFullAccess,
        )
    }

    pub fn register_lazy_in_cwd_with_sandbox(
        configs: &[McpServerConfig],
        cwd: Option<PathBuf>,
        sandbox_mode: crate::sandbox::SandboxMode,
    ) -> Self {
        let mut cfg_map = HashMap::new();
        let mut alias_map = HashMap::new();
        for c in configs {
            alias_map.insert(normalize_ident(&c.name), c.name.clone());
            cfg_map.insert(c.name.clone(), c.clone());
        }
        let (task_state_tx, _) = watch::channel(0u64);
        Self {
            cwd,
            sandbox_mode,
            configs: Arc::new(RwLock::new(cfg_map)),
            alias_to_name: Arc::new(RwLock::new(alias_map)),
            connected: Arc::new(RwLock::new(HashMap::new())),
            connect_locks: Arc::new(RwLock::new(HashMap::new())),
            tasks: Arc::new(RwLock::new(HashMap::new())),
            task_state_tx: Arc::new(task_state_tx),
            task_counter: Arc::new(AtomicUsize::new(1)),
        }
    }

    /// Share the lazy MCP server connection pool with a child subagent while isolating
    /// per-session async `mcp.spawn` tasks so child shutdown never cancels parent/sibling
    /// MCP tasks or steals their `[seffle:bg_done]` notices.
    pub fn with_isolated_tasks(&self) -> Self {
        let (task_state_tx, _) = watch::channel(0u64);
        Self {
            cwd: self.cwd.clone(),
            sandbox_mode: self.sandbox_mode,
            configs: self.configs.clone(),
            alias_to_name: self.alias_to_name.clone(),
            connected: self.connected.clone(),
            connect_locks: self.connect_locks.clone(),
            tasks: Arc::new(RwLock::new(HashMap::new())),
            task_state_tx: Arc::new(task_state_tx),
            task_counter: Arc::new(AtomicUsize::new(1)),
        }
    }

    /// Merge additional server configs into an existing daemon-scoped pool.
    pub async fn register_more(&self, configs: &[McpServerConfig]) {
        let mut cfg_map = self.configs.write().await;
        let mut alias_map = self.alias_to_name.write().await;
        for c in configs {
            alias_map.insert(normalize_ident(&c.name), c.name.clone());
            cfg_map.entry(c.name.clone()).or_insert_with(|| c.clone());
        }
    }

    /// Eagerly connect all registered servers concurrently (useful for tests or immediate validation).
    pub async fn start(configs: &[McpServerConfig]) -> Self {
        let mgr = Self::register_lazy(configs);
        mgr.ensure_all_connected().await;
        mgr
    }

    async fn resolve_canonical_name(&self, server: &str) -> Result<String> {
        {
            let cfgs = self.configs.read().await;
            if cfgs.contains_key(server) {
                return Ok(server.to_string());
            }
        }
        let norm = normalize_ident(server);
        if let Some(canonical) = self.alias_to_name.read().await.get(&norm).cloned() {
            return Ok(canonical);
        }
        bail!(
            "unknown MCP server '{server}'. Configured servers: {:?}",
            self.configured_server_names().await
        )
    }

    async fn ensure_connected(&self, server: &str) -> Result<Arc<ConnectedMcpServer>> {
        let canonical = self.resolve_canonical_name(server).await?;
        if let Some(conn) = self.connected.read().await.get(&canonical).cloned() {
            return Ok(conn);
        }
        // Per-server lock so connecting a slow server never blocks unrelated MCP servers!
        let srv_lock = {
            let mut locks = self.connect_locks.write().await;
            locks
                .entry(canonical.clone())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let _guard = srv_lock.lock().await;
        if let Some(conn) = self.connected.read().await.get(&canonical).cloned() {
            return Ok(conn);
        }
        let cfg = self
            .configs
            .read()
            .await
            .get(&canonical)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("MCP config missing for '{canonical}'"))?;
        let conn = Arc::new(
            ConnectedMcpServer::connect(&cfg, self.cwd.as_deref(), self.sandbox_mode).await?,
        );
        self.connected.write().await.insert(canonical, conn.clone());
        Ok(conn)
    }

    async fn evict_if_transport_error(&self, canonical_name: &str, err: &anyhow::Error) {
        let msg = format!("{err:#}");
        // Do NOT tear down a healthy stateful MCP server on normal JSON-RPC application errors
        // or single-call timeouts! Only evict when the underlying transport/pipe actually broke.
        if !msg.starts_with("MCP error on ")
            && !msg.starts_with("MCP SSE error:")
            && !msg.contains("timed out")
        {
            self.connected.write().await.remove(canonical_name);
        }
    }

    async fn ensure_all_connected(&self) {
        let names = self.configured_server_names().await;
        let mut handles = Vec::new();
        for name in names {
            if self.connected.read().await.contains_key(&name) {
                continue;
            }
            let this = self.clone();
            handles.push(tokio::spawn(async move {
                if let Err(e) = this.ensure_connected(&name).await {
                    warn!("failed to connect MCP server '{name}': {e:#}");
                }
            }));
        }
        for h in handles {
            let _ = h.await;
        }
    }

    fn resolve_tool_name<'a>(&self, srv: &'a ConnectedMcpServer, tool: &'a str) -> &'a str {
        if srv.tools.iter().any(|t| t.name == tool) {
            return tool;
        }
        let norm = normalize_ident(tool);
        if let Some(found) = srv.tools.iter().find(|t| normalize_ident(&t.name) == norm) {
            return &found.name;
        }
        let flat = flatten_ident(tool);
        if let Some(found) = srv.tools.iter().find(|t| flatten_ident(&t.name) == flat) {
            return &found.name;
        }
        tool
    }

    pub async fn configured_server_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.configs.read().await.keys().cloned().collect();
        names.sort();
        names
    }

    /// List configured MCP servers WITHOUT forcing lazy connections to unconnected servers.
    pub async fn servers_summary(&self) -> Vec<McpServerSummary> {
        let cfgs: Vec<McpServerConfig> = self.configs.read().await.values().cloned().collect();
        let conn_map = self.connected.read().await;
        let mut out: Vec<McpServerSummary> = cfgs
            .into_iter()
            .map(|cfg| {
                if let Some(s) = conn_map.get(&cfg.name) {
                    McpServerSummary {
                        name: s.name.clone(),
                        transport: s.transport.kind().to_string(),
                        connected: true,
                        tools_count: s.tools.len(),
                        resources_count: s.resources.len(),
                        prompts_count: s.prompts.len(),
                    }
                } else {
                    let transport = match cfg.transport {
                        McpTransportConfig::Stdio { .. } => "stdio",
                        McpTransportConfig::Http { .. } => "http",
                        McpTransportConfig::Sse { .. } => "sse",
                    };
                    McpServerSummary {
                        name: cfg.name,
                        transport: transport.to_string(),
                        connected: false,
                        tools_count: 0,
                        resources_count: 0,
                        prompts_count: 0,
                    }
                }
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    pub async fn list_tools(&self, server: Option<&str>) -> Result<Vec<McpToolInfo>> {
        match server {
            Some(s) => Ok(self.ensure_connected(s).await?.tools.clone()),
            None => {
                self.ensure_all_connected().await;
                let mut out = Vec::new();
                for srv in self.connected.read().await.values() {
                    out.extend(srv.tools.iter().cloned());
                }
                Ok(out)
            }
        }
    }

    pub async fn list_tools_filtered(
        &self,
        server: &str,
        query: Option<&str>,
    ) -> Result<Vec<Value>> {
        let tools = self.ensure_connected(server).await?.tools.clone();
        let matcher = query.filter(|q| !q.trim().is_empty()).map(ToolMatcher::new);
        let out = tools
            .into_iter()
            .filter(|t| matcher.as_ref().is_none_or(|m| m.matches(t)))
            .map(compact_tool_summary)
            .collect();
        Ok(out)
    }

    pub async fn list_resources(&self, server: Option<&str>) -> Result<Vec<McpResourceInfo>> {
        match server {
            Some(s) => Ok(self.ensure_connected(s).await?.resources.clone()),
            None => {
                // Keep MCP discovery strictly lazy: never spawn unconnected servers when server is omitted.
                let mut out = Vec::new();
                for srv in self.connected.read().await.values() {
                    out.extend(srv.resources.iter().cloned());
                }
                Ok(out)
            }
        }
    }

    pub async fn list_prompts(&self, server: Option<&str>) -> Result<Vec<McpPromptInfo>> {
        match server {
            Some(s) => Ok(self.ensure_connected(s).await?.prompts.clone()),
            None => {
                // Keep MCP discovery strictly lazy: never spawn unconnected servers when server is omitted.
                let mut out = Vec::new();
                for srv in self.connected.read().await.values() {
                    out.extend(srv.prompts.iter().cloned());
                }
                Ok(out)
            }
        }
    }

    pub async fn help(
        &self,
        server: &str,
        tool: Option<&str>,
        query: Option<&str>,
    ) -> Result<Vec<McpToolInfo>> {
        let srv = self.ensure_connected(server).await?;
        let tool = tool.filter(|t| !t.trim().is_empty());
        let query = query.filter(|q| !q.trim().is_empty());

        if let Some(t) = tool {
            let resolved = self.resolve_tool_name(&srv, t);
            let exact: Vec<McpToolInfo> = srv
                .tools
                .iter()
                .filter(|item| item.name == resolved)
                .cloned()
                .collect();
            if !exact.is_empty() {
                return Ok(exact);
            }
            // Fall back to substring/regex search over name + description when no exact name matches.
            let m = ToolMatcher::new(t);
            return Ok(srv
                .tools
                .iter()
                .filter(|item| m.matches(item))
                .cloned()
                .collect());
        }

        if let Some(q) = query {
            let m = ToolMatcher::new(q);
            return Ok(srv
                .tools
                .iter()
                .filter(|item| m.matches(item))
                .cloned()
                .collect());
        }

        Ok(srv.tools.clone())
    }

    fn bump_task_state(&self) {
        self.task_state_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    pub fn subscribe_task_state(&self) -> watch::Receiver<u64> {
        self.task_state_tx.subscribe()
    }

    pub async fn task_exists(&self, id: &str) -> bool {
        self.tasks.read().await.contains_key(id)
    }

    pub async fn is_task_done(&self, id: &str) -> bool {
        let Some(entry) = self.tasks.read().await.get(id).cloned() else {
            return true;
        };
        entry.lock().await.is_done()
    }

    pub async fn spawn_tool(
        &self,
        server: &str,
        tool: &str,
        arguments: Value,
        workspace: &crate::workspace::WorkspaceFs,
    ) -> Result<McpTaskSnapshot> {
        // Resolve canonical server name FIRST so policy rules on canonical names cannot be
        // bypassed with underscore/case aliases (and unknown servers fail synchronously).
        let canonical_server = self.resolve_canonical_name(server).await?;
        workspace.check_policy(&crate::workspace::PolicyAction::CallMcp {
            server: canonical_server.clone(),
            tool: tool.to_string(),
        })?;

        // Enforce bounded concurrent active tasks and prune oldest completed/notified tasks if full.
        {
            let entries: Vec<(String, Arc<Mutex<McpTaskEntry>>)> = self
                .tasks
                .read()
                .await
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let mut active = 0usize;
            let mut evictable: Vec<(DateTime<Utc>, String)> = Vec::new();
            for (k, e) in &entries {
                let g = e.lock().await;
                if !g.is_done() {
                    active += 1;
                } else if g.bg_notified {
                    evictable.push((g.snap.started_at, k.clone()));
                }
            }
            if active >= MAX_ACTIVE_MCP_TASKS {
                bail!("too many concurrent async MCP tasks (max={MAX_ACTIVE_MCP_TASKS})");
            }
            if entries.len() >= MAX_RETAINED_MCP_TASKS {
                evictable.sort_by_key(|(ts, _)| *ts);
                let to_drop = (entries.len() + 1).saturating_sub(MAX_RETAINED_MCP_TASKS);
                let mut map = self.tasks.write().await;
                for (_, k) in evictable.into_iter().take(to_drop) {
                    map.remove(&k);
                }
            }
        }

        let id = format!(
            "mcp_{}",
            self.task_counter.fetch_add(1, Ordering::SeqCst)
        );
        let snap = McpTaskSnapshot {
            id: id.clone(),
            server: canonical_server.clone(),
            tool: tool.to_string(),
            status: McpTaskStatus::Running,
            started_at: Utc::now(),
            finished_at: None,
            result: None,
            error: None,
        };
        let entry = Arc::new(Mutex::new(McpTaskEntry {
            snap: snap.clone(),
            abort_handle: None,
            bg_notified: false,
        }));
        self.tasks.write().await.insert(id.clone(), entry.clone());

        let this = self.clone();
        let tool_owned = tool.to_string();
        let ws_clone = workspace.clone();
        let entry_c = entry.clone();
        let jh = tokio::spawn(async move {
            let outcome = this
                .call_tool_checked(&canonical_server, &tool_owned, arguments, &ws_clone)
                .await;
            {
                let mut g = entry_c.lock().await;
                if matches!(g.snap.status, McpTaskStatus::Running) {
                    g.snap.finished_at = Some(Utc::now());
                    g.abort_handle = None;
                    match outcome {
                        Ok(val) => {
                            g.snap.status = McpTaskStatus::Completed;
                            g.snap.result = Some(val);
                        }
                        Err(e) => {
                            let msg = format!("{e:#}");
                            g.snap.status = McpTaskStatus::Failed { error: msg.clone() };
                            g.snap.error = Some(msg);
                        }
                    }
                }
            }
            this.bump_task_state();
        });
        {
            let mut g = entry.lock().await;
            if matches!(g.snap.status, McpTaskStatus::Running) {
                g.abort_handle = Some(jh.abort_handle());
            } else {
                // Task was cancelled before abort_handle was stored; abort immediately so it never leaks.
                jh.abort();
            }
        }
        self.bump_task_state();
        Ok(snap)
    }

    pub async fn task_result(&self, id: &str) -> Result<McpTaskSnapshot> {
        let entry = self
            .tasks
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown MCP task id '{id}'"))?;
        let mut g = entry.lock().await;
        if g.is_done() {
            g.bg_notified = true;
        }
        Ok(g.snap.clone())
    }

    pub async fn cancel_task(&self, id: &str) -> Result<McpTaskSnapshot> {
        let entry = self
            .tasks
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown MCP task id '{id}'"))?;
        let snap = {
            let mut g = entry.lock().await;
            if !g.is_done() {
                if let Some(ah) = g.abort_handle.take() {
                    ah.abort();
                }
                g.snap.status = McpTaskStatus::Cancelled;
                g.snap.finished_at = Some(Utc::now());
                g.snap.error = Some("cancelled".to_string());
                g.bg_notified = true;
            }
            g.snap.clone()
        };
        self.bump_task_state();
        Ok(snap)
    }

    pub async fn list_tasks(&self) -> Vec<McpTaskSnapshot> {
        let entries: Vec<Arc<Mutex<McpTaskEntry>>> =
            self.tasks.read().await.values().cloned().collect();
        let mut out = Vec::with_capacity(entries.len());
        for e in entries {
            out.push(e.lock().await.snap.clone());
        }
        out.sort_by_key(|s| s.started_at);
        out
    }

    pub async fn snapshot_many_tasks(&self, ids: &[String]) -> Vec<McpTaskSnapshot> {
        self.snapshot_many_tasks_opts(ids, true).await
    }

    pub async fn snapshot_many_tasks_opts(
        &self,
        ids: &[String],
        mark_notified: bool,
    ) -> Vec<McpTaskSnapshot> {
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let entry = self.tasks.read().await.get(id).cloned();
            if let Some(entry) = entry {
                let mut g = entry.lock().await;
                if mark_notified && g.is_done() {
                    g.bg_notified = true;
                }
                out.push(g.snap.clone());
            }
        }
        out
    }

    pub async fn drain_newly_finished_notices(&self) -> Vec<String> {
        let entries: Vec<Arc<Mutex<McpTaskEntry>>> =
            self.tasks.read().await.values().cloned().collect();
        let mut finished: Vec<(DateTime<Utc>, String)> = Vec::new();
        for e in entries {
            let mut g = e.lock().await;
            if g.is_done() && !g.bg_notified {
                g.bg_notified = true;
                let elapsed = g
                    .snap
                    .finished_at
                    .map(|f| (f - g.snap.started_at).num_milliseconds().max(0) as f64 / 1000.0)
                    .unwrap_or(0.0);
                let label = match &g.snap.status {
                    McpTaskStatus::Completed => format!(
                        "{} completed({}.{}, {:.1}s)",
                        g.snap.id, g.snap.server, g.snap.tool, elapsed
                    ),
                    McpTaskStatus::Failed { .. } => format!(
                        "{} failed({}.{}, {:.1}s)",
                        g.snap.id, g.snap.server, g.snap.tool, elapsed
                    ),
                    McpTaskStatus::Cancelled => {
                        format!("{} cancelled({}.{})", g.snap.id, g.snap.server, g.snap.tool)
                    }
                    McpTaskStatus::Running => continue,
                };
                finished.push((g.snap.finished_at.unwrap_or(g.snap.started_at), label));
            }
        }
        finished.sort_by_key(|(ts, _)| *ts);
        finished.into_iter().map(|(_, s)| s).collect()
    }

    pub async fn cancel_all_tasks(&self) {
        let entries: Vec<Arc<Mutex<McpTaskEntry>>> =
            self.tasks.read().await.values().cloned().collect();
        for e in entries {
            let mut g = e.lock().await;
            if !g.is_done() {
                if let Some(ah) = g.abort_handle.take() {
                    ah.abort();
                }
                g.snap.status = McpTaskStatus::Cancelled;
                g.snap.finished_at = Some(Utc::now());
                g.bg_notified = true;
            }
        }
        self.bump_task_state();
    }

    pub async fn call_tool(&self, server: &str, tool: &str, arguments: Value) -> Result<Value> {
        let srv = self.ensure_connected(server).await?;
        let resolved_tool = self.resolve_tool_name(&srv, tool);
        self.invoke_resolved_tool(&srv, resolved_tool, arguments).await
    }

    pub async fn call_tool_checked(
        &self,
        server: &str,
        tool: &str,
        arguments: Value,
        workspace: &crate::workspace::WorkspaceFs,
    ) -> Result<Value> {
        // Check policy on canonical server BEFORE connecting, and again on resolved canonical
        // tool name BEFORE executing `tools/call` so aliases can never bypass PolicyEngine!
        let canonical_server = self.resolve_canonical_name(server).await?;
        workspace.check_policy(&crate::workspace::PolicyAction::CallMcp {
            server: canonical_server.clone(),
            tool: tool.to_string(),
        })?;
        let srv = self.ensure_connected(&canonical_server).await?;
        let resolved_tool = self.resolve_tool_name(&srv, tool);
        if resolved_tool != tool {
            workspace.check_policy(&crate::workspace::PolicyAction::CallMcp {
                server: srv.name.clone(),
                tool: resolved_tool.to_string(),
            })?;
        }
        self.invoke_resolved_tool(&srv, resolved_tool, arguments).await
    }

    async fn invoke_resolved_tool(
        &self,
        srv: &ConnectedMcpServer,
        resolved_tool: &str,
        arguments: Value,
    ) -> Result<Value> {
        let result = match srv
            .transport
            .rpc(
                "tools/call",
                json!({
                    "name": resolved_tool,
                    "arguments": arguments
                }),
                Duration::from_secs(MCP_CALL_TIMEOUT_SECS),
            )
            .await
        {
            Ok(r) => r,
            Err(e) => {
                self.evict_if_transport_error(&srv.name, &e).await;
                return Err(e);
            }
        };
        if result.get("isError").and_then(|v| v.as_bool()) == Some(true) {
            let text = unwrap_mcp_text(&result);
            bail!(
                "MCP tool '{}.{}' returned error: {}",
                srv.name,
                resolved_tool,
                if text.is_empty() {
                    result.to_string()
                } else {
                    text
                }
            );
        }
        Ok(unwrap_tool_result(result))
    }

    pub async fn read_resource(&self, server: &str, uri: &str) -> Result<Value> {
        let srv = self.ensure_connected(server).await?;
        match srv
            .transport
            .rpc(
                "resources/read",
                json!({ "uri": uri }),
                Duration::from_secs(MCP_CALL_TIMEOUT_SECS),
            )
            .await
        {
            Ok(r) => Ok(r),
            Err(e) => {
                self.evict_if_transport_error(&srv.name, &e).await;
                Err(e)
            }
        }
    }

    pub async fn get_prompt(&self, server: &str, name: &str, arguments: Value) -> Result<Value> {
        let srv = self.ensure_connected(server).await?;
        match srv
            .transport
            .rpc(
                "prompts/get",
                json!({ "name": name, "arguments": arguments }),
                Duration::from_secs(MCP_CALL_TIMEOUT_SECS),
            )
            .await
        {
            Ok(r) => Ok(r),
            Err(e) => {
                self.evict_if_transport_error(&srv.name, &e).await;
                Err(e)
            }
        }
    }

    /// Canonical `mcp.*` HostBridge dispatcher.
    pub async fn dispatch_bridge(
        &self,
        method: &str,
        params: &Value,
        workspace: &crate::workspace::WorkspaceFs,
    ) -> Result<Value> {
        match method {
            "mcp.servers" => Ok(serde_json::to_value(self.servers_summary().await)?),
            "mcp.list" => {
                let server = params
                    .get("server")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty());
                let query = params
                    .get("query")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty());
                match (server, query) {
                    (Some(srv), q) => Ok(Value::Array(self.list_tools_filtered(srv, q).await?)),
                    (None, Some(_)) => bail!(
                        "mcp.list(query=...) requires 'server' so discovery stays lazy; call mcp.servers() first"
                    ),
                    (None, None) => {
                        // Never trigger eager `ensure_all_connected()` when `server` is omitted;
                        // return lightweight configured server summaries so discovery stays lazy.
                        Ok(serde_json::to_value(self.servers_summary().await)?)
                    }
                }
            }
            "mcp.help" => {
                let server = params
                    .get("server")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("mcp.help requires 'server'"))?;
                let tool = params.get("tool").and_then(|v| v.as_str());
                let query = params.get("query").and_then(|v| v.as_str());
                Ok(serde_json::to_value(self.help(server, tool, query).await?)?)
            }
            "mcp.call" => {
                let server = params
                    .get("server")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("mcp.call requires 'server'"))?;
                let tool = params
                    .get("tool")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("mcp.call requires 'tool'"))?;
                let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                self.call_tool_checked(server, tool, arguments, workspace)
                    .await
            }
            "mcp.spawn" => {
                let server = params
                    .get("server")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("mcp.spawn requires 'server'"))?;
                let tool = params
                    .get("tool")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("mcp.spawn requires 'tool'"))?;
                let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let snap = self.spawn_tool(server, tool, arguments, workspace).await?;
                Ok(serde_json::to_value(snap)?)
            }
            "mcp.result" => {
                let id = params
                    .get("id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("mcp.result requires 'id'"))?;
                Ok(serde_json::to_value(self.task_result(id).await?)?)
            }
            "mcp.cancel" => {
                let id = params
                    .get("id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("mcp.cancel requires 'id'"))?;
                Ok(serde_json::to_value(self.cancel_task(id).await?)?)
            }
            "mcp.tasks" => Ok(serde_json::to_value(self.list_tasks().await)?),
            "mcp.resources" => {
                let server = params
                    .get("server")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty());
                Ok(serde_json::to_value(self.list_resources(server).await?)?)
            }
            "mcp.read_resource" => {
                let server = params
                    .get("server")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("mcp.read_resource requires 'server'"))?;
                let uri = params
                    .get("uri")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("mcp.read_resource requires 'uri'"))?;
                self.read_resource(server, uri).await
            }
            "mcp.prompts" => {
                let server = params
                    .get("server")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty());
                Ok(serde_json::to_value(self.list_prompts(server).await?)?)
            }
            "mcp.get_prompt" => {
                let server = params
                    .get("server")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("mcp.get_prompt requires 'server'"))?;
                let name = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("mcp.get_prompt requires 'name'"))?;
                let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                self.get_prompt(server, name, arguments).await
            }
            other => bail!("unknown mcp bridge method '{other}'"),
        }
    }
}

fn unwrap_mcp_text(result: &Value) -> String {
    result
        .get("content")
        .and_then(|c| c.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

/// Return clean ergonomic values to REPL code:
/// - If MCP server returns `structuredContent`, return it directly.
/// - If `content` is a single text item containing valid JSON, return the parsed JSON directly.
/// - If `content` is plain text items, return the joined string directly.
/// - Otherwise return the full MCP result envelope (e.g., images / mixed blocks).
fn unwrap_tool_result(result: Value) -> Value {
    if let Some(structured) = result.get("structuredContent") {
        if !structured.is_null() {
            return structured.clone();
        }
    }
    if let Some(arr) = result.get("content").and_then(|c| c.as_array()) {
        let all_text = !arr.is_empty()
            && arr
                .iter()
                .all(|item| item.get("type").and_then(|t| t.as_str()) == Some("text"));
        if all_text {
            let joined = unwrap_mcp_text(&result);
            if arr.len() == 1 {
                let trimmed = joined.trim();
                if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                    || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                {
                    if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                        return parsed;
                    }
                }
            }
            return Value::String(joined);
        }
    }
    result
}

struct ToolMatcher {
    regex: Option<Regex>,
    needle_lc: String,
}

impl ToolMatcher {
    fn new(query: &str) -> Self {
        let trimmed = query.trim();
        let regex = Regex::new(&format!("(?i){trimmed}")).ok();
        Self {
            regex,
            needle_lc: trimmed.to_ascii_lowercase(),
        }
    }

    fn matches(&self, tool: &McpToolInfo) -> bool {
        if let Some(re) = &self.regex {
            re.is_match(&tool.name) || re.is_match(&tool.description)
        } else {
            tool.name.to_ascii_lowercase().contains(&self.needle_lc)
                || tool.description.to_ascii_lowercase().contains(&self.needle_lc)
        }
    }
}

fn compact_tool_summary(tool: McpToolInfo) -> Value {
    let required: HashSet<String> = tool
        .input_schema
        .get("required")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    let mut req_params: Vec<String> = Vec::new();
    let mut opt_params: Vec<String> = Vec::new();
    if let Some(props) = tool.input_schema.get("properties").and_then(|v| v.as_object()) {
        for key in props.keys() {
            if required.contains(key) {
                req_params.push(key.clone());
            } else {
                opt_params.push(format!("{key}?"));
            }
        }
    }
    req_params.sort();
    opt_params.sort();
    req_params.extend(opt_params);

    let first_line = tool
        .description
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let desc: String = if first_line.chars().count() > MAX_COMPACT_DESC_CHARS {
        let truncated: String = first_line
            .chars()
            .take(MAX_COMPACT_DESC_CHARS.saturating_sub(1))
            .collect();
        format!("{truncated}…")
    } else {
        first_line.to_string()
    };

    json!({
        "name": tool.name,
        "params": req_params,
        "description": desc,
    })
}

fn is_valid_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Expand `${VAR}`, `${VAR:-default}`, `${env:VAR}`, and `${env:VAR:-default}`
/// placeholders at connect time so resolved secrets are never persisted in
/// serialized `McpServerConfig` state or journals.
fn expand_env_vars_with<F>(server_name: &str, input: &str, lookup: &F) -> Result<String>
where
    F: Fn(&str) -> Result<Option<String>>,
{
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find('}') else {
            out.push_str(&rest[start..]);
            return Ok(out);
        };
        let inner = &after_open[..end];
        let spec = inner.strip_prefix("env:").unwrap_or(inner);
        let (var_name, default_val) = match spec.split_once(":-") {
            Some((name, def)) => (name, Some(def)),
            None => (spec, None),
        };
        if !is_valid_env_name(var_name) {
            // Preserve non-env templates (e.g. JS `${1+1}` or nested braces) verbatim.
            out.push_str("${");
            rest = after_open;
            continue;
        }
        match (lookup(var_name)?, default_val) {
            (Some(val), Some(def)) if val.is_empty() => out.push_str(def),
            (Some(val), _) => out.push_str(&val),
            (None, Some(def)) => out.push_str(def),
            (None, None) => bail!(
                "MCP server '{server_name}' references unset environment variable '{var_name}'"
            ),
        }
        rest = &after_open[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn resolve_transport_with<F>(
    server_name: &str,
    transport: &McpTransportConfig,
    lookup: F,
) -> Result<McpTransportConfig>
where
    F: Fn(&str) -> Result<Option<String>>,
{
    let expand_map = |map: &HashMap<String, String>| -> Result<HashMap<String, String>> {
        let mut resolved = HashMap::with_capacity(map.len());
        for (k, v) in map {
            resolved.insert(k.clone(), expand_env_vars_with(server_name, v, &lookup)?);
        }
        Ok(resolved)
    };

    match transport {
        McpTransportConfig::Stdio { command, args, env } => {
            let command = expand_env_vars_with(server_name, command, &lookup)?;
            let mut resolved_args = Vec::with_capacity(args.len());
            for arg in args {
                resolved_args.push(expand_env_vars_with(server_name, arg, &lookup)?);
            }
            let env = expand_map(env)?;
            Ok(McpTransportConfig::Stdio {
                command,
                args: resolved_args,
                env,
            })
        }
        McpTransportConfig::Http { url, headers } => Ok(McpTransportConfig::Http {
            url: expand_env_vars_with(server_name, url, &lookup)?,
            headers: expand_map(headers)?,
        }),
        McpTransportConfig::Sse { url, headers } => Ok(McpTransportConfig::Sse {
            url: expand_env_vars_with(server_name, url, &lookup)?,
            headers: expand_map(headers)?,
        }),
    }
}

fn resolve_transport(
    server_name: &str,
    transport: &McpTransportConfig,
) -> Result<McpTransportConfig> {
    resolve_transport_with(server_name, transport, |key| match std::env::var(key) {
        Ok(val) => Ok(Some(val)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => bail!(
            "MCP server '{server_name}' environment variable '{key}' is not valid UTF-8"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup_from<'a>(
        vars: &'a [(&'a str, &'a str)],
    ) -> impl Fn(&str) -> Result<Option<String>> + 'a {
        move |key| {
            Ok(vars
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| (*v).to_string()))
        }
    }

    #[test]
    fn expands_standard_and_env_prefix_placeholders() {
        let vars = [("LINEAR_API_KEY", "lin_secret"), ("HOST", "mcp.example.com")];
        let lookup = lookup_from(&vars);
        assert_eq!(
            expand_env_vars_with("linear", "Bearer ${LINEAR_API_KEY}", &lookup).unwrap(),
            "Bearer lin_secret"
        );
        assert_eq!(
            expand_env_vars_with(
                "linear",
                "https://${env:HOST}/mcp?tok=${LINEAR_API_KEY}",
                &lookup,
            )
            .unwrap(),
            "https://mcp.example.com/mcp?tok=lin_secret"
        );
    }

    #[test]
    fn supports_posix_defaults_for_unset_and_empty_vars() {
        let vars = [("EMPTY", ""), ("SET", "real")];
        let lookup = lookup_from(&vars);
        assert_eq!(
            expand_env_vars_with("srv", "${MISSING:-fallback}", &lookup).unwrap(),
            "fallback"
        );
        assert_eq!(
            expand_env_vars_with("srv", "${EMPTY:-fallback}", &lookup).unwrap(),
            "fallback"
        );
        assert_eq!(
            expand_env_vars_with("srv", "${SET:-fallback}", &lookup).unwrap(),
            "real"
        );
        assert_eq!(
            expand_env_vars_with("srv", "${env:MISSING:-}", &lookup).unwrap(),
            ""
        );
        assert_eq!(
            expand_env_vars_with("srv", "${EMPTY}", &lookup).unwrap(),
            ""
        );
    }

    #[test]
    fn errors_on_unset_var_without_default() {
        let lookup = lookup_from(&[]);
        let err = expand_env_vars_with("linear", "Bearer ${LINEAR_API_KEY}", &lookup)
            .unwrap_err()
            .to_string();
        assert!(err.contains("linear"), "error should mention server: {err}");
        assert!(
            err.contains("LINEAR_API_KEY"),
            "error should mention var name: {err}"
        );
    }

    #[test]
    fn preserves_non_env_templates_and_plain_dollar_vars() {
        let vars = [("REAL", "ok")];
        let lookup = lookup_from(&vars);
        assert_eq!(
            expand_env_vars_with("srv", "awk '{print $1}' $REAL", &lookup).unwrap(),
            "awk '{print $1}' $REAL"
        );
        assert_eq!(
            expand_env_vars_with("srv", "${1+1} ${} ${UNCLOSED", &lookup).unwrap(),
            "${1+1} ${} ${UNCLOSED"
        );
        assert_eq!(
            expand_env_vars_with("srv", "${bad ${REAL}}", &lookup).unwrap(),
            "${bad ok}"
        );
    }

    #[test]
    fn resolve_transport_expands_http_sse_and_stdio() {
        let vars = [
            ("TOKEN", "tok123"),
            ("BASE", "api.example.com"),
            ("BIN", "/opt/bin/srv"),
            ("FLAG", "--verbose"),
        ];

        let http = McpTransportConfig::Http {
            url: "https://${BASE}/mcp".to_string(),
            headers: HashMap::from([("Authorization".to_string(), "Bearer ${TOKEN}".to_string())]),
        };
        let resolved_http = resolve_transport_with("linear", &http, lookup_from(&vars)).unwrap();
        assert_eq!(
            resolved_http,
            McpTransportConfig::Http {
                url: "https://api.example.com/mcp".to_string(),
                headers: HashMap::from([("Authorization".to_string(), "Bearer tok123".to_string())]),
            }
        );

        let sse = McpTransportConfig::Sse {
            url: "https://${BASE}/sse".to_string(),
            headers: HashMap::from([("X-Key".to_string(), "${env:TOKEN}".to_string())]),
        };
        let resolved_sse = resolve_transport_with("legacy", &sse, lookup_from(&vars)).unwrap();
        assert_eq!(
            resolved_sse,
            McpTransportConfig::Sse {
                url: "https://api.example.com/sse".to_string(),
                headers: HashMap::from([("X-Key".to_string(), "tok123".to_string())]),
            }
        );

        let stdio = McpTransportConfig::Stdio {
            command: "${BIN}".to_string(),
            args: vec!["${FLAG}".to_string(), "${OPT:---quiet}".to_string()],
            env: HashMap::from([("API_KEY".to_string(), "${TOKEN}".to_string())]),
        };
        let resolved_stdio = resolve_transport_with("local", &stdio, lookup_from(&vars)).unwrap();
        assert_eq!(
            resolved_stdio,
            McpTransportConfig::Stdio {
                command: "/opt/bin/srv".to_string(),
                args: vec!["--verbose".to_string(), "--quiet".to_string()],
                env: HashMap::from([("API_KEY".to_string(), "tok123".to_string())]),
            }
        );
    }
}
