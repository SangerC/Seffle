use crate::agent::{AgentEvent, StopReason};
use crate::config::{ReplMode, SeffleConfig, parse_mcp_servers_value};
use crate::daemon::SessionManager;
use crate::llm::{ContextItem, ImageAttachment, ModelClient};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, mpsc};

#[derive(Debug, Deserialize)]
struct AcpRequest {
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

/// Thin Agent Client Protocol (ACP) JSON-RPC 2.0 stdio adapter over Seffle's unified
/// `SessionManager` daemon core (supports `loadSession`, non-blocking `session/cancel`,
/// mid-turn `session/steer`, lazy MCP pooling, and dynamic model/REPL-mode switching).
pub struct AcpServer {
    manager: Arc<SessionManager>,
}

impl AcpServer {
    pub fn new(base_config: SeffleConfig, model: Arc<dyn ModelClient>) -> Self {
        Self {
            manager: Arc::new(SessionManager::new(base_config, model)),
        }
    }

    pub fn from_manager(manager: Arc<SessionManager>) -> Self {
        Self { manager }
    }

    pub async fn serve_stdio(self: Arc<Self>) -> Result<()> {
        let writer = Arc::new(Mutex::new(tokio::io::stdout()));
        let mut lines = BufReader::new(tokio::io::stdin()).lines();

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

            // Keep the stdio read loop strictly lock-free & I/O-free: only `initialize`,
            // `authenticate`, `session/cancel`, and `session/steer` run inline; `session/list`
            // and all session-locking RPCs spawn asynchronously so cancel/steer NEVER stall!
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
        self.manager.shutdown_all().await;
        Ok(())
    }

    async fn handle_sync(
        &self,
        method: &str,
        params: Value,
        writer: &Arc<Mutex<tokio::io::Stdout>>,
    ) -> Result<Value> {
        match method {
            "initialize" => Ok(json!({
                "protocolVersion": 1,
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
                            "subagentControl": true,
                            "replVarRecovery": true
                        }
                    }
                },
                "agentInfo": {
                    "name": "seffle",
                    "title": "Seffle REPL Agent",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "authMethods": []
            })),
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
                Ok(session_descriptor_json(&info.session_id, &info.model, info.repl_mode.as_str()))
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
                // Stream historical user/assistant messages per ACP `session/load` replay semantics.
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
                            let notif = json!({
                                "jsonrpc": "2.0",
                                "method": "session/update",
                                "params": {
                                    "sessionId": info.session_id,
                                    "update": u
                                }
                            });
                            let _ = send_json(writer, &notif).await;
                        }
                    }
                }
                Ok(session_descriptor_json(&info.session_id, &info.model, info.repl_mode.as_str()))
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

    async fn handle_prompt(
        &self,
        params: Value,
        writer: Arc<Mutex<tokio::io::Stdout>>,
    ) -> Result<Value> {
        let session_id = params
            .get("sessionId")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("missing sessionId"))?
            .to_string();
        let (prompt_text, images) = extract_acp_prompt(&params);
        let repl_mode = self
            .manager
            .repl_mode(&session_id)
            .await
            .unwrap_or(ReplMode::Python);

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
        let w_clone = writer.clone();
        let sid_clone = session_id.clone();

        let saw_text_delta = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_text_delta_c = saw_text_delta.clone();

        let pump = tokio::spawn(async move {
            while let Some(ev) = ev_rx.recv().await {
                let update = agent_event_to_acp_update(ev, repl_mode, &saw_text_delta_c);
                if let Some(u) = update {
                    let notif = json!({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sid_clone,
                            "update": u
                        }
                    });
                    let _ = send_json(&w_clone, &notif).await;
                }
            }
        });

        let summary_res = self
            .manager
            .prompt_with_images(&session_id, &prompt_text, images, Some(ev_tx))
            .await;
        let _ = pump.await;

        let summary = summary_res?;
        if !summary.assistant_text.is_empty()
            && !saw_text_delta.load(std::sync::atomic::Ordering::SeqCst)
        {
            let notif = json!({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": { "type": "text", "text": summary.assistant_text }
                    }
                }
            });
            let _ = send_json(&writer, &notif).await;
        }

        let stop_reason = match summary.stop_reason {
            StopReason::EndTurn => "end_turn",
            StopReason::MaxSteps => "max_turn_requests",
            StopReason::Cancelled => "cancelled",
        };

        Ok(json!({
            "stopReason": stop_reason,
            "usage": {
                "inputTokens": summary.turn_usage.input_tokens,
                "outputTokens": summary.turn_usage.output_tokens,
                "cachedReadTokens": summary.turn_usage.cached_input_tokens,
                "thoughtTokens": summary.turn_usage.reasoning_tokens,
                "totalTokens": summary.turn_usage.total_tokens
            }
        }))
    }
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
        models.push(("claude-sonnet-4-6".to_string(), "Claude Sonnet 4.6 (Anthropic)".to_string()));
        models.push(("claude-opus-4-6".to_string(), "Claude Opus 4.6 (Anthropic)".to_string()));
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

async fn send_json(writer: &Arc<Mutex<tokio::io::Stdout>>, val: &Value) -> Result<()> {
    let mut line = serde_json::to_string(val)?;
    line.push('\n');
    let mut guard = writer.lock().await;
    guard.write_all(line.as_bytes()).await?;
    guard.flush().await?;
    Ok(())
}

/// Convert an internal `AgentEvent` to an ACP `session/update` payload.
/// Backwards-compatible with standard ACP clients while attaching structured host-observed cell
/// operations (`_meta.seffle.op` / `_meta.seffle.operations`) and child subagent lifecycle updates
/// (`_meta.seffle.subagent`) without adding any tokens to model context.
pub fn agent_event_to_acp_update(
    ev: AgentEvent,
    repl_mode: ReplMode,
    saw_text_delta: &std::sync::atomic::AtomicBool,
) -> Option<Value> {
    match ev {
        AgentEvent::TextDelta { delta } => {
            saw_text_delta.store(true, std::sync::atomic::Ordering::SeqCst);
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
            saw_text_delta.store(false, std::sync::atomic::Ordering::SeqCst);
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
            ..
        } => {
            let failed = output.error.is_some() || output.timed_out || output.state_lost;
            let rendered = output.format_for_model(repl_mode, 4000, None);
            let mut seen_paths = std::collections::HashSet::new();
            let mut locations = Vec::new();
            for op in &ops.operations {
                for p in &op.paths {
                    if seen_paths.insert(p.clone()) {
                        locations.push(json!({ "path": p }));
                    }
                }
            }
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
                        "operations": ops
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
        AgentEvent::YieldWaiting { spec } => Some(json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": {
                "type": "text",
                "text": format!("\n[yielding on jobs={:?} agents={:?}]\n", spec.job_ids, spec.agent_ids)
            }
        })),
        AgentEvent::YieldWoke { result } => Some(json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": {
                "type": "text",
                "text": format!("\n[woke via {} in {}ms]\n", result.triggered_by, result.elapsed_ms)
            }
        })),
        AgentEvent::SteeringInjected { text } => Some(json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": {
                "type": "text",
                "text": format!("\n[mid-turn steering applied: {text}]\n")
            }
        })),
        AgentEvent::SubagentEvent {
            parent_session_id,
            kind,
            snapshot,
        } => Some(json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": {
                "type": "text",
                "text": format!("\n[subagent {} {:?}]\n", snapshot.id, kind)
            },
            "_meta": {
                "seffle": {
                    "subagent": {
                        "parentSessionId": parent_session_id,
                        "event": kind,
                        "snapshot": snapshot
                    }
                }
            }
        })),
        AgentEvent::TurnCompleted { .. } => None,
    }
}
