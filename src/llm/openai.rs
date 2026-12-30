use crate::auth::{AuthCredentials, refresh_codex_credentials, should_use_chat_completions};
use crate::config::{ToolFormat, WireApi};
use crate::llm::{
    ContextItem, ModelClient, ModelRequest, ModelStreamEvent, ModelTurnOutput, TokenUsage,
    ToolCall, parse_retry_after_ms, parse_timeout_pragma, repl_tool_description,
};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock, mpsc};
use tokio::time::Duration;
use tracing::{debug, warn};

const CONNECT_TIMEOUT_SECS: u64 = 20;
const STREAM_IDLE_TIMEOUT_SECS: u64 = 180;
const MAX_TRANSIENT_RETRIES: usize = 5;

pub struct OpenAiResponsesClient {
    http: reqwest::Client,
    creds: Arc<RwLock<AuthCredentials>>,
    wire_api: WireApi,
    refresh_lock: Arc<Mutex<()>>,
    originator: String,
}

impl OpenAiResponsesClient {
    pub fn new(creds: AuthCredentials) -> Result<Self> {
        Self::new_with_wire_api(creds, WireApi::Auto)
    }

    pub fn new_with_wire_api(creds: AuthCredentials, wire_api: WireApi) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent("seffle/0.1.0")
            .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SECS))
            .build()
            .context("failed to initialize HTTP client")?;
        let originator = std::env::var("SEFFLE_ORIGINATOR")
            .unwrap_or_else(|_| "seffle".to_string());
        Ok(Self {
            http,
            creds: Arc::new(RwLock::new(creds)),
            wire_api,
            refresh_lock: Arc::new(Mutex::new(())),
            originator,
        })
    }

    fn uses_chat_completions(&self, creds: &AuthCredentials) -> bool {
        !creds.is_codex_backend() && should_use_chat_completions(creds.endpoint(), self.wire_api)
    }

    fn resolve_tool_format(req: &ModelRequest) -> ToolFormat {
        match req.tool_format {
            ToolFormat::Auto => {
                let m = req.model.to_ascii_lowercase();
                if m.starts_with("gpt-5") || m.starts_with("gpt-6") || m.contains("codex") {
                    ToolFormat::Custom
                } else {
                    ToolFormat::Function
                }
            }
            explicit => explicit,
        }
    }

    fn build_tool_schema(req: &ModelRequest) -> Value {
        let desc = repl_tool_description(req.repl_mode);
        match Self::resolve_tool_format(req) {
            ToolFormat::Function | ToolFormat::Auto => json!({
                "type": "function",
                "name": "repl",
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Code to execute in the persistent REPL."
                        },
                        "timeout_ms": {
                            "type": "integer",
                            "description": "Optional execution timeout in milliseconds (default 45000)."
                        }
                    },
                    "required": ["code"],
                    "additionalProperties": false
                }
            }),
            ToolFormat::Custom => json!({
                "type": "custom",
                "name": "repl",
                "description": format!("{desc} Provide raw executable code directly without JSON wrapping. Optional first-line pragma `# timeout: <seconds>` (or `// timeout: <seconds>`) overrides execution timeout.")
            }),
        }
    }

    fn render_context_item(item: &ContextItem) -> Option<Value> {
        match item {
            ContextItem::UserText { text } => Some(json!({
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": text }]
            })),
            ContextItem::UserImage {
                mime_type,
                data_base64,
            } => Some(json!({
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_image",
                    "image_url": format!("data:{mime_type};base64,{data_base64}")
                }]
            })),
            ContextItem::DeveloperText { text } => Some(json!({
                "type": "message",
                "role": "developer",
                "content": [{ "type": "input_text", "text": text }]
            })),
            ContextItem::AssistantText { text } => Some(json!({
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": text }]
            })),
            ContextItem::ToolCall {
                call_id,
                name,
                code,
                is_custom,
                raw_arguments,
            } => {
                if *is_custom {
                    Some(json!({
                        "type": "custom_tool_call",
                        "call_id": call_id,
                        "name": name,
                        "input": code
                    }))
                } else {
                    let args = raw_arguments
                        .clone()
                        .unwrap_or_else(|| json!({ "code": code }).to_string());
                    Some(json!({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": args
                    }))
                }
            }
            ContextItem::ToolResult {
                call_id,
                output,
                is_custom,
            } => {
                if *is_custom {
                    Some(json!({
                        "type": "custom_tool_call_output",
                        "call_id": call_id,
                        "output": output
                    }))
                } else {
                    Some(json!({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": output
                    }))
                }
            }
            ContextItem::OpaqueReasoning { provider, payload } => {
                if provider == "openai" {
                    Some(payload.clone())
                } else {
                    None
                }
            }
        }
    }

    fn build_payload(&self, req: &ModelRequest) -> Value {
        let mut input: Vec<Value> = Vec::with_capacity(req.input.len() + 1);
        // On OpenAI Responses (notably the ChatGPT Codex backend), the top-level `instructions`
        // field is not KV-cached across requests, whereas `input[0]` developer messages achieve
        // >98% cache hit rates (including across `tool_choice: "auto" -> "none"`). Keep a tiny
        // constant top-level stub and place the full static prompt in `input[0]` (strictly scoped
        // to OpenAI Responses; Anthropic retains `system` with explicit `cache_control`).
        let top_instructions = if req.instructions.trim().is_empty() {
            req.instructions.as_str()
        } else {
            input.push(json!({
                "type": "message",
                "role": "developer",
                "content": [{ "type": "input_text", "text": req.instructions }]
            }));
            "You are Seffle."
        };
        for item in &req.input {
            let Some(rendered) = Self::render_context_item(item) else {
                continue;
            };
            // Coalesce consecutive user message parts (e.g. UserText + UserImage) into one message.
            let is_user_msg = rendered.get("type").and_then(|v| v.as_str()) == Some("message")
                && rendered.get("role").and_then(|v| v.as_str()) == Some("user");
            if is_user_msg {
                if let Some(last) = input.last_mut() {
                    if last.get("type").and_then(|v| v.as_str()) == Some("message")
                        && last.get("role").and_then(|v| v.as_str()) == Some("user")
                    {
                        if let (Some(dst), Some(src)) = (
                            last.get_mut("content").and_then(|v| v.as_array_mut()),
                            rendered.get("content").and_then(|v| v.as_array()),
                        ) {
                            dst.extend(src.iter().cloned());
                            continue;
                        }
                    }
                }
            }
            input.push(rendered);
        }
        // Always send identical `tools` schema even when `allow_tools == false` so we preserve
        // 100% of the warm KV-cache prefix and disable tool execution strictly via `tool_choice`.
        let mut payload = json!({
            "model": req.model,
            "instructions": top_instructions,
            "input": input,
            "tools": [Self::build_tool_schema(req)],
            "tool_choice": if req.allow_tools { "auto" } else { "none" },
            "parallel_tool_calls": false,
            "store": false,
            "stream": true,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": req.prompt_cache_key.as_deref().unwrap_or(&req.session_id),
        });

        if let Some(effort) = &req.reasoning_effort {
            payload["reasoning"] = json!({
                "effort": effort,
                "summary": "auto"
            });
        }
        if let Some(verbosity) = &req.verbosity {
            payload["text"] = json!({ "verbosity": verbosity });
        }
        payload
    }

    /// Build a standard OpenAI Chat Completions (`/v1/chat/completions`) payload for local and
    /// third-party OpenAI-compatible servers (Ollama, vLLM, SGLang, llama.cpp, mlx_lm).
    pub fn build_chat_completions_payload(req: &ModelRequest) -> Value {
        let messages = context_items_to_chat_messages(&req.instructions, &req.input);
        let tools = chat_completions_tools_schema(req.repl_mode);
        let mut payload = json!({
            "model": req.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": if req.allow_tools { "auto" } else { "none" },
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        if let Some(effort) = &req.reasoning_effort {
            payload["reasoning_effort"] = Value::String(effort.clone());
        }
        payload
    }

    async fn send_once(
        &self,
        creds: &AuthCredentials,
        req: &ModelRequest,
        payload: &Value,
    ) -> Result<reqwest::Response> {
        let mut builder = self
            .http
            .post(creds.endpoint())
            .bearer_auth(creds.bearer_token())
            .header("Accept", "text/event-stream")
            .header("Content-Type", "application/json")
            .header("session-id", &req.session_id)
            .header("x-client-request-id", uuid::Uuid::new_v4().to_string());

        if let Some(ts) = &req.turn_state {
            builder = builder.header("x-codex-turn-state", ts);
        }

        if creds.is_codex_backend() {
            builder = builder.header("originator", &self.originator);
            if let Some(acct) = creds.account_id() {
                builder = builder.header("ChatGPT-Account-ID", acct);
            }
        }

        builder
            .json(payload)
            .send()
            .await
            .context("HTTP request to OpenAI Responses API failed")
    }

    async fn try_refresh_serialized(&self, stale_token: &str) -> Result<AuthCredentials> {
        let _guard = self.refresh_lock.lock().await;
        let current = self.creds.read().await.clone();
        if current.bearer_token() != stale_token {
            return Ok(current);
        }
        let refreshed = refresh_codex_credentials(&self.http, &current).await?;
        *self.creds.write().await = refreshed.clone();
        Ok(refreshed)
    }
}

#[async_trait]
impl ModelClient for OpenAiResponsesClient {
    async fn complete(
        &self,
        req: ModelRequest,
        stream_tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    ) -> Result<ModelTurnOutput> {
        let initial_creds = self.creds.read().await.clone();
        let chat_mode = self.uses_chat_completions(&initial_creds);
        let payload = if chat_mode {
            Self::build_chat_completions_payload(&req)
        } else {
            self.build_payload(&req)
        };

        let mut last_err: Option<anyhow::Error> = None;
        for attempt in 0..=MAX_TRANSIENT_RETRIES {
            let creds_snapshot = self.creds.read().await.clone();
            let resp_res = self.send_once(&creds_snapshot, &req, &payload).await;

            let mut resp = match resp_res {
                Ok(r) => r,
                Err(e) => {
                    if attempt < MAX_TRANSIENT_RETRIES {
                        let delay_ms = 500u64 * (1u64 << attempt);
                        warn!(
                            "transient network error (attempt {}): {e:#}; retrying in {delay_ms}ms",
                            attempt + 1
                        );
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        last_err = Some(e);
                        continue;
                    }
                    return Err(e);
                }
            };

            if resp.status() == reqwest::StatusCode::UNAUTHORIZED && creds_snapshot.is_codex_backend()
            {
                debug!("received 401 from Codex backend; attempting serialized OAuth refresh");
                if let Ok(refreshed) = self
                    .try_refresh_serialized(creds_snapshot.bearer_token())
                    .await
                {
                    resp = self.send_once(&refreshed, &req, &payload).await?;
                }
            }

            let status = resp.status();
            if status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
                let retry_after_ms = parse_retry_after_ms(resp.headers());
                let body = resp.text().await.unwrap_or_default();
                let non_retryable_quota = status == reqwest::StatusCode::TOO_MANY_REQUESTS
                    && body.contains("insufficient_quota");
                if attempt < MAX_TRANSIENT_RETRIES && !non_retryable_quota {
                    let delay_ms = retry_after_ms.unwrap_or(1_000u64 * (1u64 << attempt).min(16));
                    warn!(
                        "retryable HTTP {status} (attempt {}): retrying in {delay_ms}ms",
                        attempt + 1
                    );
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    last_err = Some(anyhow::anyhow!(
                        "OpenAI Responses API error ({status}): {body}"
                    ));
                    continue;
                }
                bail!("OpenAI Responses API error ({status}): {body}");
            }

            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                bail!("OpenAI Responses API error ({status}): {body}");
            }

            let turn_state = resp
                .headers()
                .get("x-codex-turn-state")
                .and_then(|v| v.to_str().ok())
                .map(ToString::to_string)
                .or_else(|| req.turn_state.clone());

            let emitted_any_delta = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let parsed_res = if chat_mode {
                parse_chat_completions_sse_stream(
                    resp,
                    stream_tx.clone(),
                    emitted_any_delta.clone(),
                )
                .await
            } else {
                parse_sse_stream(resp, turn_state, stream_tx.clone(), emitted_any_delta.clone())
                    .await
            };
            match parsed_res {
                Ok(out) => return Ok(out),
                Err(e) => {
                    let msg = format!("{e:#}");
                    let lower = msg.to_ascii_lowercase();
                    let retryable = msg.contains("ended before response.completed")
                        || msg.contains("SSE stream idle timeout")
                        || msg.contains("error reading SSE stream chunk")
                        || lower.contains("overloaded")
                        || lower.contains("server_error")
                        || lower.contains("rate_limit")
                        || lower.contains("temporarily unavailable");
                    if retryable && attempt < MAX_TRANSIENT_RETRIES {
                        let delay_ms = 800u64 * (1u64 << attempt).min(16);
                        warn!(
                            "OpenAI stream interrupted (attempt {}): {msg}; resetting stream and retrying in {delay_ms}ms",
                            attempt + 1
                        );
                        if emitted_any_delta.load(std::sync::atomic::Ordering::SeqCst) {
                            if let Some(tx) = &stream_tx {
                                let _ = tx.send(ModelStreamEvent::StreamReset);
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        last_err = Some(e);
                        continue;
                    }
                    return Err(e);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("OpenAI Responses API request failed")))
    }
}

async fn parse_sse_stream(
    resp: reqwest::Response,
    turn_state: Option<String>,
    stream_tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    emitted_any_delta: Arc<std::sync::atomic::AtomicBool>,
) -> Result<ModelTurnOutput> {
    // Wrap stream_tx only to record whether any visible delta was forwarded to the caller.
    let mut byte_stream = resp.bytes_stream();
    let mut raw_buf: Vec<u8> = Vec::with_capacity(8192);
    let mut current_event = String::new();
    let mut current_data = Vec::<String>::new();

    let mut acc = StreamAccumulator {
        turn_state,
        emitted_any_delta: Some(emitted_any_delta),
        ..Default::default()
    };

    loop {
        let next_chunk = tokio::time::timeout(
            Duration::from_secs(STREAM_IDLE_TIMEOUT_SECS),
            byte_stream.next(),
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!("SSE stream idle timeout after {STREAM_IDLE_TIMEOUT_SECS}s")
        })?;

        let Some(chunk_res) = next_chunk else {
            break;
        };
        let chunk = chunk_res.context("error reading SSE stream chunk")?;
        raw_buf.extend_from_slice(&chunk);

        while let Some(nl_pos) = raw_buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = raw_buf.drain(..=nl_pos).collect();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8(line_bytes)
                .context("SSE stream contained invalid UTF-8 line")?;

            if line.is_empty() {
                if !current_data.is_empty() {
                    let data_joined = current_data.join("\n");
                    acc.handle_event(&current_event, &data_joined, &stream_tx)?;
                }
                current_event.clear();
                current_data.clear();
                continue;
            }

            if line.starts_with(':') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("event:") {
                current_event = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("data:") {
                current_data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
            }
        }
    }

    if !raw_buf.is_empty() {
        let line = String::from_utf8(raw_buf).context("SSE trailing frame had invalid UTF-8")?;
        if let Some(rest) = line.strip_prefix("data:") {
            current_data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
    }
    if !current_data.is_empty() {
        let data_joined = current_data.join("\n");
        acc.handle_event(&current_event, &data_joined, &stream_tx)?;
    }

    acc.finish()
}

#[derive(Default)]
struct StreamAccumulator {
    response_id: Option<String>,
    turn_state: Option<String>,
    raw_items_by_index: BTreeMap<usize, Value>,
    next_fallback_idx: usize,
    streamed_text: String,
    usage: TokenUsage,
    completed: bool,
    emitted_any_delta: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl StreamAccumulator {
    fn handle_event(
        &mut self,
        event_name: &str,
        data: &str,
        stream_tx: &Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    ) -> Result<()> {
        if data == "[DONE]" {
            return Ok(());
        }
        let val: Value = serde_json::from_str(data)
            .with_context(|| format!("malformed JSON in SSE event '{event_name}': {data}"))?;

        let ty = val
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or(event_name);

        match ty {
            "response.created" => {
                if let Some(id) = val
                    .get("response")
                    .and_then(|r| r.get("id"))
                    .and_then(|v| v.as_str())
                {
                    self.response_id = Some(id.to_string());
                }
            }
            "response.output_text.delta" => {
                if let Some(delta) = val.get("delta").and_then(|v| v.as_str()) {
                    self.streamed_text.push_str(delta);
                    if let Some(tx) = stream_tx {
                        if let Some(flag) = &self.emitted_any_delta {
                            flag.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                        let _ = tx.send(ModelStreamEvent::TextDelta(delta.to_string()));
                    }
                }
            }
            "response.reasoning_summary_text.delta" => {
                if let Some(delta) = val.get("delta").and_then(|v| v.as_str()) {
                    if let Some(tx) = stream_tx {
                        if let Some(flag) = &self.emitted_any_delta {
                            flag.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                        let _ = tx.send(ModelStreamEvent::ReasoningDelta(delta.to_string()));
                    }
                }
            }
            "response.function_call_arguments.delta" | "response.custom_tool_call_input.delta" => {
                if let Some(delta) = val.get("delta").and_then(|v| v.as_str()) {
                    let call_id = val
                        .get("item_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if let Some(tx) = stream_tx {
                        let _ = tx.send(ModelStreamEvent::ToolCallDelta {
                            call_id,
                            delta: delta.to_string(),
                        });
                    }
                }
            }
            "response.output_item.done" => {
                if let Some(item) = val.get("item") {
                    let idx = val
                        .get("output_index")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize)
                        .unwrap_or_else(|| {
                            let i = self.next_fallback_idx;
                            self.next_fallback_idx += 1;
                            i
                        });
                    self.next_fallback_idx = self.next_fallback_idx.max(idx + 1);
                    self.raw_items_by_index
                        .insert(idx, sanitize_output_item_for_replay(item));
                }
            }
            "response.completed" => {
                self.completed = true;
                if let Some(resp) = val.get("response") {
                    if self.response_id.is_none() {
                        self.response_id = resp
                            .get("id")
                            .and_then(|v| v.as_str())
                            .map(ToString::to_string);
                    }
                    if let Some(usage) = resp.get("usage").or_else(|| val.get("usage")) {
                        self.usage = parse_usage(usage);
                    }
                    if let Some(arr) = resp.get("output").and_then(|v| v.as_array()) {
                        for (idx, item) in arr.iter().enumerate() {
                            self.raw_items_by_index
                                .entry(idx)
                                .or_insert_with(|| sanitize_output_item_for_replay(item));
                        }
                    }
                }
            }
            "response.incomplete" => {
                let reason = val
                    .get("response")
                    .and_then(|r| r.get("incomplete_details"))
                    .map(|d| d.to_string())
                    .unwrap_or_else(|| "unknown".to_string());
                bail!("Responses API stream returned response.incomplete: {reason}");
            }
            "response.cancelled" => bail!("Responses API stream returned response.cancelled"),
            "response.failed" | "error" => {
                let err_msg = val
                    .get("response")
                    .and_then(|r| r.get("error"))
                    .or_else(|| val.get("error"))
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| data.to_string());
                bail!("Responses API stream failed: {err_msg}");
            }
            _ => {}
        }

        Ok(())
    }

    fn finish(self) -> Result<ModelTurnOutput> {
        if !self.completed {
            bail!("Responses API stream ended before response.completed");
        }

        let mut output_items: Vec<ContextItem> = Vec::new();
        let mut assistant_text = self.streamed_text;
        let mut tool_calls = Vec::new();

        for raw in self.raw_items_by_index.into_values() {
            let item_type = raw.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match item_type {
                "reasoning" => {
                    output_items.push(ContextItem::OpaqueReasoning {
                        provider: "openai".to_string(),
                        payload: raw,
                    });
                }
                "message" => {
                    let mut text = String::new();
                    if let Some(content) = raw.get("content").and_then(|v| v.as_array()) {
                        for part in content {
                            if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                text.push_str(t);
                            }
                        }
                    }
                    if assistant_text.is_empty() {
                        assistant_text.push_str(&text);
                    }
                    if !text.is_empty() {
                        output_items.push(ContextItem::AssistantText { text });
                    }
                }
                "function_call" => {
                    let call_id = raw
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    let name = raw
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    if call_id.is_empty() {
                        bail!("Responses API returned function_call with missing call_id");
                    }
                    let args_str = raw
                        .get("arguments")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();

                    let (code, timeout_ms, parse_error) = if name != "repl" {
                        (
                            String::new(),
                            None,
                            Some(format!("unknown tool '{name}'; the only available tool is `repl`")),
                        )
                    } else {
                        match serde_json::from_str::<Value>(&args_str) {
                            Ok(parsed) => match parsed.get("code").and_then(|v| v.as_str()) {
                                Some(c) => (
                                    c.to_string(),
                                    parsed.get("timeout_ms").and_then(|v| v.as_u64()),
                                    None,
                                ),
                                None => (
                                    String::new(),
                                    None,
                                    Some("invalid `repl` arguments: missing string field `code`".into()),
                                ),
                            },
                            Err(e) => (
                                String::new(),
                                None,
                                Some(format!("malformed JSON in `repl` arguments: {e}")),
                            ),
                        }
                    };

                    output_items.push(ContextItem::ToolCall {
                        call_id: call_id.clone(),
                        name: name.clone(),
                        code: code.clone(),
                        is_custom: false,
                        raw_arguments: Some(args_str),
                    });
                    tool_calls.push(ToolCall {
                        call_id,
                        name,
                        code,
                        timeout_ms,
                        is_custom: false,
                        parse_error,
                    });
                }
                "custom_tool_call" => {
                    let call_id = raw
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    let name = raw
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    if call_id.is_empty() {
                        bail!("Responses API returned custom_tool_call with missing call_id");
                    }
                    let raw_input = raw
                        .get("input")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    let (code, timeout_ms, parse_error) = if name != "repl" {
                        (
                            String::new(),
                            None,
                            Some(format!("unknown tool '{name}'; the only available tool is `repl`")),
                        )
                    } else {
                        let t = parse_timeout_pragma(&raw_input);
                        (raw_input.clone(), t, None)
                    };
                    output_items.push(ContextItem::ToolCall {
                        call_id: call_id.clone(),
                        name: name.clone(),
                        code: raw_input,
                        is_custom: true,
                        raw_arguments: None,
                    });
                    tool_calls.push(ToolCall {
                        call_id,
                        name,
                        code,
                        timeout_ms,
                        is_custom: true,
                        parse_error,
                    });
                }
                _ => {}
            }
        }

        Ok(ModelTurnOutput {
            response_id: self.response_id,
            output_items,
            assistant_text,
            tool_calls,
            usage: self.usage,
            turn_state: self.turn_state,
        })
    }
}

fn sanitize_output_item_for_replay(item: &Value) -> Value {
    let mut obj = match item.as_object() {
        Some(m) => m.clone(),
        None => return item.clone(),
    };
    obj.remove("status");
    let item_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if matches!(
        item_type,
        "message" | "function_call" | "custom_tool_call" | "reasoning"
    ) {
        obj.remove("id");
    }
    Value::Object(obj)
}

fn parse_usage(u: &Value) -> TokenUsage {
    let input_tokens = u.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let cached_input_tokens = u
        .get("input_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let output_tokens = u.get("output_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let reasoning_tokens = u
        .get("output_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let total_tokens = u
        .get("total_tokens")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(input_tokens + output_tokens);
    TokenUsage {
        input_tokens,
        cached_input_tokens,
        output_tokens,
        reasoning_tokens,
        total_tokens,
    }
}

/// Standard OpenAI Chat Completions `tools` array for the single Seffle `repl` tool.
/// Shared by both the `/v1/chat/completions` client AND the `export-sft` dataset exporter!
pub fn chat_completions_tools_schema(mode: crate::config::ReplMode) -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "repl",
            "description": repl_tool_description(mode),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Code to execute in the persistent REPL."
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "description": "Optional execution timeout in milliseconds (default 45000)."
                    }
                },
                "required": ["code"],
                "additionalProperties": false
            }
        }
    }])
}

/// Convert canonical `ContextItem` IR + system instructions into clean OpenAI ChatML `messages`.
/// Coalesces consecutive assistant text + tool calls into a single assistant turn so local chat
/// templates (Qwen3, Llama, Mistral, TRL/Unsloth) always see valid role alternation!
pub fn context_items_to_chat_messages(instructions: &str, items: &[ContextItem]) -> Vec<Value> {
    let mut messages = Vec::new();
    if !instructions.trim().is_empty() {
        messages.push(json!({
            "role": "system",
            "content": instructions
        }));
    }

    let mut i = 0;
    while i < items.len() {
        match &items[i] {
            ContextItem::UserText { .. } | ContextItem::UserImage { .. } => {
                let mut text_parts = Vec::new();
                let mut has_image = false;
                let mut parts_json = Vec::new();
                while i < items.len() {
                    match &items[i] {
                        ContextItem::UserText { text } => {
                            text_parts.push(text.clone());
                            parts_json.push(json!({ "type": "text", "text": text }));
                            i += 1;
                        }
                        ContextItem::UserImage {
                            mime_type,
                            data_base64,
                        } => {
                            has_image = true;
                            parts_json.push(json!({
                                "type": "image_url",
                                "image_url": { "url": format!("data:{mime_type};base64,{data_base64}") }
                            }));
                            i += 1;
                        }
                        _ => break,
                    }
                }
                if has_image {
                    messages.push(json!({ "role": "user", "content": parts_json }));
                } else {
                    messages.push(json!({ "role": "user", "content": text_parts.join("\n") }));
                }
            }
            ContextItem::DeveloperText { text } => {
                // Local OpenAI-compatible templates (Qwen3/Llama/Ollama/vLLM) widely drop or
                // reject mid-history `developer` role; map cleanly to `user`.
                messages.push(json!({ "role": "user", "content": text }));
                i += 1;
            }
            ContextItem::AssistantText { .. } | ContextItem::ToolCall { .. } => {
                let mut text_parts = Vec::new();
                let mut tool_calls = Vec::new();
                while i < items.len() {
                    match &items[i] {
                        ContextItem::AssistantText { text } => {
                            if !text.is_empty() {
                                text_parts.push(text.clone());
                            }
                            i += 1;
                        }
                        ContextItem::ToolCall {
                            call_id,
                            name,
                            code,
                            raw_arguments,
                            ..
                        } => {
                            let args = raw_arguments
                                .clone()
                                .unwrap_or_else(|| json!({ "code": code }).to_string());
                            tool_calls.push(json!({
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": args
                                }
                            }));
                            i += 1;
                        }
                        ContextItem::OpaqueReasoning { .. } => {
                            i += 1;
                        }
                        _ => break,
                    }
                }
                let mut msg = json!({ "role": "assistant" });
                let joined = text_parts.join("");
                if !joined.is_empty() {
                    msg["content"] = Value::String(joined);
                } else if tool_calls.is_empty() {
                    msg["content"] = Value::String(String::new());
                } else {
                    msg["content"] = Value::Null;
                }
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = Value::Array(tool_calls);
                }
                messages.push(msg);
            }
            ContextItem::ToolResult {
                call_id, output, ..
            } => {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": output
                }));
                i += 1;
            }
            ContextItem::OpaqueReasoning { .. } => {
                i += 1;
            }
        }
    }
    messages
}

#[derive(Default)]
struct ChatToolCallBuf {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct ChatStreamAccumulator {
    response_id: Option<String>,
    text: String,
    tool_calls: BTreeMap<usize, ChatToolCallBuf>,
    usage: TokenUsage,
    saw_any_chunk: bool,
    emitted_any_delta: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl ChatStreamAccumulator {
    fn handle_chunk(
        &mut self,
        data: &str,
        stream_tx: &Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    ) -> Result<bool> {
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        if trimmed == "[DONE]" {
            return Ok(true);
        }
        let val: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid chat-completions SSE JSON: {trimmed}"))?;
        if let Some(err) = val.get("error") {
            bail!("Chat Completions error: {err}");
        }
        self.saw_any_chunk = true;
        if let Some(id) = val.get("id").and_then(|v| v.as_str()) {
            self.response_id = Some(id.to_string());
        }
        if let Some(u) = val.get("usage").filter(|v| !v.is_null()) {
            let input_tokens = u
                .get("prompt_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let cached_input_tokens = u
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let output_tokens = u
                .get("completion_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let reasoning_tokens = u
                .get("completion_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let total_tokens = u
                .get("total_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(input_tokens + output_tokens);
            self.usage = TokenUsage {
                input_tokens,
                cached_input_tokens,
                output_tokens,
                reasoning_tokens,
                total_tokens,
            };
        }

        if let Some(delta) = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("delta"))
        {
            if let Some(r) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                if let Some(flag) = &self.emitted_any_delta {
                    flag.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                if let Some(tx) = stream_tx {
                    let _ = tx.send(ModelStreamEvent::ReasoningDelta(r.to_string()));
                }
            }
            if let Some(content) = delta
                .get("content")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                self.text.push_str(content);
                if let Some(flag) = &self.emitted_any_delta {
                    flag.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                if let Some(tx) = stream_tx {
                    let _ = tx.send(ModelStreamEvent::TextDelta(content.to_string()));
                }
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let buf = self.tool_calls.entry(idx).or_default();
                    if let Some(id) = tc.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
                    {
                        buf.id = id.to_string();
                    }
                    if let Some(f) = tc.get("function") {
                        if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                            buf.name.push_str(n);
                        }
                        if let Some(a) = f.get("arguments").and_then(|v| v.as_str()) {
                            buf.arguments.push_str(a);
                            if let Some(flag) = &self.emitted_any_delta {
                                flag.store(true, std::sync::atomic::Ordering::SeqCst);
                            }
                            if let Some(tx) = stream_tx {
                                let _ = tx.send(ModelStreamEvent::ToolCallDelta {
                                    call_id: buf.id.clone(),
                                    delta: a.to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(false)
    }

    fn finish(self) -> Result<ModelTurnOutput> {
        if !self.saw_any_chunk {
            bail!("Chat Completions SSE stream ended with no chunks");
        }
        let mut output_items = Vec::new();
        if !self.text.is_empty() {
            output_items.push(ContextItem::assistant_text(self.text.clone()));
        }
        let mut tool_calls = Vec::new();
        for (idx, tc) in self.tool_calls {
            let call_id = if tc.id.is_empty() {
                format!("call_{idx}_{}", uuid::Uuid::new_v4().simple())
            } else {
                tc.id
            };
            let name = if tc.name.is_empty() {
                "repl".to_string()
            } else {
                tc.name
            };
            let (code, timeout_ms, parse_error) = match serde_json::from_str::<Value>(&tc.arguments)
            {
                Ok(parsed) => match parsed.get("code").and_then(|v| v.as_str()) {
                    Some(c) => {
                        let t = parsed
                            .get("timeout_ms")
                            .and_then(|v| v.as_u64())
                            .or_else(|| parse_timeout_pragma(c));
                        (c.to_string(), t, None)
                    }
                    None => (
                        String::new(),
                        None,
                        Some(format!(
                            "malformed `{name}` tool call: missing string field `code`"
                        )),
                    ),
                },
                Err(e) => (
                    String::new(),
                    None,
                    Some(format!(
                        "malformed `{name}` tool call JSON arguments: {e}"
                    )),
                ),
            };
            output_items.push(ContextItem::ToolCall {
                call_id: call_id.clone(),
                name: name.clone(),
                code: code.clone(),
                is_custom: false,
                raw_arguments: Some(tc.arguments),
            });
            tool_calls.push(ToolCall {
                call_id,
                name,
                code,
                timeout_ms,
                is_custom: false,
                parse_error,
            });
        }
        Ok(ModelTurnOutput {
            response_id: self.response_id,
            output_items,
            assistant_text: self.text,
            tool_calls,
            usage: self.usage,
            turn_state: None,
        })
    }
}

async fn parse_chat_completions_sse_stream(
    resp: reqwest::Response,
    stream_tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    emitted_any_delta: Arc<std::sync::atomic::AtomicBool>,
) -> Result<ModelTurnOutput> {
    let mut byte_stream = resp.bytes_stream();
    let mut raw_buf: Vec<u8> = Vec::with_capacity(8192);
    let mut acc = ChatStreamAccumulator {
        emitted_any_delta: Some(emitted_any_delta),
        ..Default::default()
    };

    loop {
        let next_chunk = tokio::time::timeout(
            Duration::from_secs(STREAM_IDLE_TIMEOUT_SECS),
            byte_stream.next(),
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!("SSE stream idle timeout after {STREAM_IDLE_TIMEOUT_SECS}s")
        })?;
        let Some(chunk_res) = next_chunk else {
            break;
        };
        let chunk = chunk_res.context("error reading SSE stream chunk")?;
        raw_buf.extend_from_slice(&chunk);

        while let Some(nl_pos) = raw_buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = raw_buf.drain(..=nl_pos).collect();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if let Some(data) = line.strip_prefix("data:") {
                if acc.handle_chunk(data, &stream_tx)? {
                    return acc.finish();
                }
            }
        }
    }
    if !raw_buf.is_empty() {
        let line = String::from_utf8_lossy(&raw_buf);
        if let Some(data) = line.strip_prefix("data:") {
            let _ = acc.handle_chunk(data, &stream_tx)?;
        }
    }
    acc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sse_function_call_and_usage() {
        let mut acc = StreamAccumulator::default();
        acc.handle_event(
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_abc","name":"repl","arguments":"{\"code\":\"print(1+1)\"}","status":"completed"}}"#,
            &None,
        )
        .unwrap();
        acc.handle_event(
            "response.completed",
            r#"{"type":"response.completed","response":{"id":"resp_1","usage":{"input_tokens":1000,"input_tokens_details":{"cached_tokens":800},"output_tokens":50,"total_tokens":1050}}}"#,
            &None,
        )
        .unwrap();

        let out = acc.finish().unwrap();
        assert_eq!(out.response_id.as_deref(), Some("resp_1"));
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].call_id, "call_abc");
        assert_eq!(out.tool_calls[0].code, "print(1+1)");
        assert!(out.tool_calls[0].parse_error.is_none());
        assert_eq!(out.usage.cached_input_tokens, 800);
    }

    #[test]
    fn rejects_eof_without_response_completed() {
        let mut acc = StreamAccumulator::default();
        acc.handle_event(
            "response.output_text.delta",
            r#"{"type":"response.output_text.delta","delta":"partial"}"#,
            &None,
        )
        .unwrap();
        assert!(acc.finish().is_err());
    }

    #[test]
    fn rejects_malformed_function_args_instead_of_executing() {
        let mut acc = StreamAccumulator::default();
        acc.handle_event(
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"c1","name":"repl","arguments":"not valid json"}}"#,
            &None,
        )
        .unwrap();
        acc.handle_event(
            "response.completed",
            r#"{"type":"response.completed","response":{"id":"r1","usage":{"input_tokens":10,"output_tokens":5}}}"#,
            &None,
        )
        .unwrap();
        let out = acc.finish().unwrap();
        assert!(out.tool_calls[0].parse_error.is_some());
        assert!(out.tool_calls[0].code.is_empty());
    }

    #[test]
    fn parses_custom_tool_timeout_pragma() {
        assert_eq!(parse_timeout_pragma("# timeout: 90\nprint(1)"), Some(90_000));
        assert_eq!(parse_timeout_pragma("// timeout_ms: 12000\n1+1"), Some(12_000));
        assert_eq!(parse_timeout_pragma("print(1)"), None);
    }

    #[test]
    fn auto_tool_format_and_multimodal_user_image_coalesce() {
        let client = OpenAiResponsesClient::new(AuthCredentials::ApiKey {
            api_key: "test".into(),
            endpoint: "https://api.openai.com/v1/responses".into(),
        })
        .unwrap();
        let req = ModelRequest {
            session_id: "s1".into(),
            prompt_cache_key: None,
            model: "gpt-5.3-codex".into(),
            instructions: "sys".into(),
            input: vec![
                ContextItem::user_text("Inspect this screenshot"),
                ContextItem::user_image("image/png", "iVBORw0KGgo="),
            ],
            cache_breakpoint_indices: vec![],
            tool_format: ToolFormat::Auto,
            repl_mode: crate::config::ReplMode::Python,
            reasoning_effort: None,
            verbosity: None,
            turn_state: None,
            allow_tools: true,
        };
        let payload = client.build_payload(&req);
        assert_eq!(payload["tools"][0]["type"], "custom");
        assert_eq!(payload["instructions"], "You are Seffle.");
        let input = payload["input"].as_array().unwrap();
        assert_eq!(input.len(), 2);
        assert_eq!(input[0]["role"], "developer");
        assert_eq!(input[0]["content"][0]["text"], "sys");
        let content = input[1]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "input_text");
        assert_eq!(content[1]["type"], "input_image");
        assert_eq!(content[1]["image_url"], "data:image/png;base64,iVBORw0KGgo=");

        // Empty instructions omit the input[0] developer message; allow_tools=false preserves prefix & tools.
        let mut req_no_tools = req.clone();
        req_no_tools.allow_tools = false;
        let payload_no_tools = client.build_payload(&req_no_tools);
        assert_eq!(payload_no_tools["instructions"], "You are Seffle.");
        assert_eq!(payload_no_tools["input"][0], payload["input"][0]);
        assert_eq!(payload_no_tools["tools"], payload["tools"]);
        assert_eq!(payload_no_tools["tool_choice"], "none");

        let mut req_empty_instr = req;
        req_empty_instr.instructions = "   ".into();
        let payload_empty = client.build_payload(&req_empty_instr);
        assert_eq!(payload_empty["input"].as_array().unwrap().len(), 1);
        assert_eq!(payload_empty["input"][0]["role"], "user");
    }

    #[test]
    fn chat_completions_payload_and_stream_accumulator_handle_local_servers() {
        let msgs = context_items_to_chat_messages(
            "You are Seffle.",
            &[
                ContextItem::user_text("Fix bug"),
                ContextItem::assistant_text("Checking"),
                ContextItem::ToolCall {
                    call_id: "c1".into(),
                    name: "repl".into(),
                    code: "print(42)".into(),
                    is_custom: false,
                    raw_arguments: None,
                },
                ContextItem::tool_result("c1", "42", false),
            ],
        );
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["content"], "Checking");
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "c1");
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "c1");

        let mut acc = ChatStreamAccumulator::default();
        acc.handle_chunk(
            r#"{"id":"chatcmpl-1","choices":[{"delta":{"reasoning_content":"think","tool_calls":[{"index":0,"id":"call_1","function":{"name":"repl","arguments":"{\"code\":\"pr"}}]}}]}"#,
            &None,
        )
        .unwrap();
        acc.handle_chunk(
            r#"{"id":"chatcmpl-1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"int(7)\"}"}}]}}]}"#,
            &None,
        )
        .unwrap();
        acc.handle_chunk(
            r#"{"id":"chatcmpl-1","choices":[],"usage":{"prompt_tokens":200,"prompt_tokens_details":{"cached_tokens":150},"completion_tokens":25,"total_tokens":225}}"#,
            &None,
        )
        .unwrap();
        assert!(acc.handle_chunk("[DONE]", &None).unwrap());
        let out = acc.finish().unwrap();
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].call_id, "call_1");
        assert_eq!(out.tool_calls[0].code, "print(7)");
        assert_eq!(out.usage.input_tokens, 200);
        assert_eq!(out.usage.cached_input_tokens, 150);
        assert_eq!(out.usage.output_tokens, 25);
    }
}
