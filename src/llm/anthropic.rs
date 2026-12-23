use crate::llm::{
    ContextItem, ModelClient, ModelRequest, ModelStreamEvent, ModelTurnOutput, TokenUsage,
    ToolCall, parse_retry_after_ms, repl_tool_description,
};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tokio::sync::mpsc;
use tokio::time::Duration;
use tracing::warn;

const ANTHROPIC_MESSAGES_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const CONNECT_TIMEOUT_SECS: u64 = 20;
const STREAM_IDLE_TIMEOUT_SECS: u64 = 180;
const MAX_TRANSIENT_RETRIES: usize = 5;

/// Native Anthropic Messages API client.
///
/// Maps Seffle's canonical `ContextItem` IR + `ctx.checkpoint` boundaries directly onto
/// Anthropic's explicit `cache_control: {"type": "ephemeral"}` prompt-cache breakpoints,
/// preserving Anthropic `thinking` + `signature` blocks losslessly across multi-turn loops.
pub struct AnthropicMessagesClient {
    http: reqwest::Client,
    api_key: String,
    endpoint: String,
}

impl AnthropicMessagesClient {
    pub fn new(api_key: String, base_url: Option<&str>) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent("seffle/0.1.0")
            .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SECS))
            .build()
            .context("failed to initialize Anthropic HTTP client")?;
        let endpoint = match base_url {
            Some(b) => {
                let t = b.trim_end_matches('/');
                if t.ends_with("/messages") {
                    t.to_string()
                } else if t.ends_with("/v1") {
                    format!("{t}/messages")
                } else {
                    format!("{t}/v1/messages")
                }
            }
            None => ANTHROPIC_MESSAGES_URL.to_string(),
        };
        Ok(Self {
            http,
            api_key,
            endpoint,
        })
    }

    pub fn from_env(base_url: Option<&str>) -> Result<Self> {
        let api_key = std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "ANTHROPIC_API_KEY not set. Export ANTHROPIC_API_KEY to use Anthropic Claude models."
                )
            })?;
        let env_base = std::env::var("ANTHROPIC_BASE_URL")
            .ok()
            .filter(|v| !v.trim().is_empty());
        Self::new(api_key, base_url.or(env_base.as_deref()))
    }

    fn build_payload(&self, req: &ModelRequest) -> Value {
        let mut messages: Vec<Value> = Vec::new();

        // Coalesce consecutive same-role items into valid alternating user/assistant messages.
        let mut push_block = |role: &str, block: Value| {
            if let Some(last) = messages.last_mut() {
                if last.get("role").and_then(|r| r.as_str()) == Some(role) {
                    if let Some(arr) = last.get_mut("content").and_then(|c| c.as_array_mut()) {
                        arr.push(block);
                        return;
                    }
                }
            }
            messages.push(json!({
                "role": role,
                "content": [block]
            }));
        };

        // Anthropic enforces a strict maximum of 4 `cache_control` blocks per request.
        // Anthropic orders `tools` before `system`, so 1 marker on `system` already caches BOTH
        // `tools` and `system` — freeing 2 slots for checkpoints + 1 for the final message block!
        let mut cache_controls_used = 1usize;
        const MAX_ANTHROPIC_CACHE_CONTROLS: usize = 4;

        for (idx, item) in req.input.iter().enumerate() {
            let is_ckpt = req.cache_breakpoint_indices.contains(&idx);
            let mut block_opt: Option<(&str, Value)> = match item {
                ContextItem::UserText { text } => {
                    if text.is_empty() {
                        None
                    } else {
                        Some(("user", json!({ "type": "text", "text": text })))
                    }
                }
                ContextItem::UserImage {
                    mime_type,
                    data_base64,
                } => Some((
                    "user",
                    json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime_type,
                            "data": data_base64
                        }
                    }),
                )),
                ContextItem::DeveloperText { text } => {
                    let body = if text.is_empty() { "(note)" } else { text.as_str() };
                    Some((
                        "user",
                        json!({ "type": "text", "text": format!("[system_note]\n{body}") }),
                    ))
                }
                ContextItem::AssistantText { text } => {
                    // Anthropic rejects whitespace-only text content blocks with HTTP 400.
                    if text.trim().is_empty() {
                        None
                    } else {
                        Some(("assistant", json!({ "type": "text", "text": text })))
                    }
                }
                ContextItem::ToolCall {
                    call_id,
                    name,
                    code,
                    raw_arguments,
                    ..
                } => {
                    let parsed = raw_arguments
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                        .filter(|v| v.is_object());
                    let input_obj = parsed.unwrap_or_else(|| json!({ "code": code }));
                    Some((
                        "assistant",
                        json!({
                            "type": "tool_use",
                            "id": call_id,
                            "name": name,
                            "input": input_obj
                        }),
                    ))
                }
                ContextItem::ToolResult {
                    call_id, output, ..
                } => Some((
                    "user",
                    json!({
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": output
                    }),
                )),
                ContextItem::OpaqueReasoning { provider, payload } => {
                    if provider == "anthropic" {
                        Some(("assistant", payload.clone()))
                    } else {
                        None
                    }
                }
            };

            if let Some((role, ref mut block)) = block_opt {
                let bt = block.get("type").and_then(|t| t.as_str()).unwrap_or("");
                if is_ckpt
                    && cache_controls_used < MAX_ANTHROPIC_CACHE_CONTROLS - 1
                    && bt != "thinking"
                    && bt != "redacted_thinking"
                {
                    block["cache_control"] = json!({ "type": "ephemeral" });
                    cache_controls_used += 1;
                }
                push_block(role, block.clone());
            }
        }

        drop(push_block);
        if messages.is_empty() {
            messages.push(json!({
                "role": "user",
                "content": [{ "type": "text", "text": "(empty)" }]
            }));
        }

        // Pin an ephemeral cache breakpoint on the final cacheable block (within the 4-block limit).
        if cache_controls_used < MAX_ANTHROPIC_CACHE_CONTROLS {
            if let Some(last_msg) = messages.last_mut() {
                if let Some(arr) = last_msg.get_mut("content").and_then(|c| c.as_array_mut()) {
                    if let Some(last_blk) = arr.last_mut() {
                        let bt = last_blk.get("type").and_then(|t| t.as_str()).unwrap_or("");
                        if bt != "thinking"
                            && bt != "redacted_thinking"
                            && last_blk.get("cache_control").is_none()
                        {
                            last_blk["cache_control"] = json!({ "type": "ephemeral" });
                        }
                    }
                }
            }
        }

        let tool_desc = repl_tool_description(req.repl_mode);
        // ALWAYS send the identical `tools` schema even when `allow_tools == false`!
        // Dropping `tools` causes Anthropic HTTP 400 whenever history contains `tool_use`/`tool_result`
        // AND invalidates every prompt-cache tier right at peak context. Disable calls via `tool_choice: none`.
        let mut payload = json!({
            "model": req.model,
            "max_tokens": 32768,
            "stream": true,
            "system": [{
                "type": "text",
                "text": req.instructions,
                "cache_control": { "type": "ephemeral" }
            }],
            "tools": [{
                "name": "repl",
                "description": tool_desc,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "code": { "type": "string", "description": "Code to execute in the persistent REPL." },
                        "timeout_ms": { "type": "integer", "description": "Optional timeout in ms (default 45000)." }
                    },
                    "required": ["code"]
                }
            }],
            "tool_choice": if req.allow_tools {
                json!({ "type": "auto", "disable_parallel_tool_use": true })
            } else {
                json!({ "type": "none" })
            },
            "messages": messages,
        });

        if let Some(effort) = &req.reasoning_effort {
            let m = req.model.to_ascii_lowercase();
            // Claude 4.6 / 4.7 / 5.x use adaptive thinking + `output_config.effort`
            // (fixed `budget_tokens` is rejected with HTTP 400 on Claude 4.7+!).
            let legacy_budget_model = m.contains("claude-3")
                || m.contains("4-0")
                || m.contains("4-1")
                || m.contains("4-5")
                || m.contains("4.0")
                || m.contains("4.1")
                || m.contains("4.5");
            if legacy_budget_model {
                let budget = match effort.as_str() {
                    "low" => 2048,
                    "medium" => 6144,
                    "high" => 12288,
                    "xhigh" | "max" | "ultrathink" => 16384,
                    _ => 4096,
                };
                payload["thinking"] = json!({
                    "type": "enabled",
                    "budget_tokens": budget
                });
            } else {
                let mapped_effort = match effort.as_str() {
                    "low" | "medium" | "high" | "xhigh" | "max" => effort.as_str(),
                    "ultrathink" => "max",
                    _ => "high",
                };
                payload["thinking"] = json!({ "type": "adaptive" });
                payload["output_config"] = json!({ "effort": mapped_effort });
            }
        }

        payload
    }
}

#[async_trait]
impl ModelClient for AnthropicMessagesClient {
    async fn complete(
        &self,
        req: ModelRequest,
        stream_tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    ) -> Result<ModelTurnOutput> {
        let payload = self.build_payload(&req);
        let mut last_err = None;

        for attempt in 0..=MAX_TRANSIENT_RETRIES {
            let resp = match self
                .http
                .post(&self.endpoint)
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", ANTHROPIC_VERSION)
                .header("content-type", "application/json")
                .header("accept", "text/event-stream")
                .json(&payload)
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    if attempt < MAX_TRANSIENT_RETRIES {
                        let delay_ms = 500u64 * (1u64 << attempt);
                        warn!("Anthropic network error (attempt {}): {e:#}", attempt + 1);
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        last_err = Some(e.into());
                        continue;
                    }
                    return Err(e.into());
                }
            };

            let status = resp.status();
            if status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
                let retry_after_ms = parse_retry_after_ms(resp.headers());
                let body = resp.text().await.unwrap_or_default();
                if attempt < MAX_TRANSIENT_RETRIES {
                    let delay_ms = retry_after_ms.unwrap_or(1_000u64 * (1u64 << attempt).min(16));
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    last_err = Some(anyhow::anyhow!("Anthropic API error ({status}): {body}"));
                    continue;
                }
                bail!("Anthropic API error ({status}): {body}");
            }
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                bail!("Anthropic API error ({status}): {body}");
            }

            let emitted_any_delta = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            match parse_anthropic_sse(resp, stream_tx.clone(), emitted_any_delta.clone()).await {
                Ok(out) => return Ok(out),
                Err(e) => {
                    let msg = format!("{e:#}");
                    let lower = msg.to_ascii_lowercase();
                    let retryable = msg.contains("ended before message_stop")
                        || msg.contains("Anthropic SSE idle timeout")
                        || msg.contains("Anthropic SSE chunk read error")
                        || lower.contains("overloaded")
                        || lower.contains("api_error")
                        || lower.contains("rate_limit");
                    if retryable && attempt < MAX_TRANSIENT_RETRIES {
                        let delay_ms = 800u64 * (1u64 << attempt).min(16);
                        warn!(
                            "Anthropic stream interrupted (attempt {}): {msg}; resetting stream and retrying in {delay_ms}ms",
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

        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("Anthropic Messages API failed")))
    }
}

#[derive(Default)]
struct BlockBuilder {
    block_type: String,
    text: String,
    thinking: String,
    signature: String,
    redacted_data: String,
    tool_id: String,
    tool_name: String,
    tool_json: String,
}

async fn parse_anthropic_sse(
    resp: reqwest::Response,
    stream_tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    emitted_any_delta: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<ModelTurnOutput> {
    let mut byte_stream = resp.bytes_stream();
    let mut raw_buf: Vec<u8> = Vec::with_capacity(8192);
    let mut current_event = String::new();
    let mut current_data = Vec::<String>::new();

    let mut response_id: Option<String> = None;
    let mut blocks: BTreeMap<usize, BlockBuilder> = BTreeMap::new();
    let mut usage = TokenUsage::default();
    let mut completed = false;
    let mut stop_reason: Option<String> = None;

    loop {
        let next = tokio::time::timeout(
            Duration::from_secs(STREAM_IDLE_TIMEOUT_SECS),
            byte_stream.next(),
        )
        .await
        .map_err(|_| anyhow::anyhow!("Anthropic SSE idle timeout"))?;

        let Some(chunk_res) = next else {
            break;
        };
        let chunk = chunk_res.context("Anthropic SSE chunk read error")?;
        raw_buf.extend_from_slice(&chunk);

        while let Some(nl) = raw_buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = raw_buf.drain(..=nl).collect();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8(line_bytes).context("invalid UTF-8 in Anthropic SSE")?;
            if line.is_empty() {
                if !current_data.is_empty() {
                    let joined = current_data.join("\n");
                    let val: Value = serde_json::from_str(&joined)?;
                    let ty = val
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or(&current_event);
                    match ty {
                        "message_start" => {
                            if let Some(msg) = val.get("message") {
                                response_id = msg
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(ToString::to_string);
                                if let Some(u) = msg.get("usage") {
                                    let base_in = u.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                                    let cache_read = u.get("cache_read_input_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                                    let cache_create = u.get("cache_creation_input_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                                    usage.input_tokens = base_in + cache_read + cache_create;
                                    usage.cached_input_tokens = cache_read;
                                }
                            }
                        }
                        "content_block_start" => {
                            let idx = val.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            let cb = val.get("content_block").cloned().unwrap_or(Value::Null);
                            let bt = cb.get("type").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let mut b = BlockBuilder {
                                block_type: bt,
                                ..Default::default()
                            };
                            if let Some(id) = cb.get("id").and_then(|v| v.as_str()) {
                                b.tool_id = id.to_string();
                            }
                            if let Some(n) = cb.get("name").and_then(|v| v.as_str()) {
                                b.tool_name = n.to_string();
                            }
                            if let Some(d) = cb.get("data").and_then(|v| v.as_str()) {
                                b.redacted_data = d.to_string();
                            }
                            blocks.insert(idx, b);
                        }
                        "content_block_delta" => {
                            let idx = val.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            let delta = val.get("delta").cloned().unwrap_or(Value::Null);
                            let dt = delta.get("type").and_then(|v| v.as_str()).unwrap_or("");
                            let b = blocks.entry(idx).or_default();
                            match dt {
                                "text_delta" => {
                                    if let Some(t) = delta.get("text").and_then(|v| v.as_str()) {
                                        b.text.push_str(t);
                                        if let Some(tx) = &stream_tx {
                                            emitted_any_delta.store(true, std::sync::atomic::Ordering::SeqCst);
                                            let _ = tx.send(ModelStreamEvent::TextDelta(t.to_string()));
                                        }
                                    }
                                }
                                "thinking_delta" => {
                                    if let Some(t) = delta.get("thinking").and_then(|v| v.as_str()) {
                                        b.thinking.push_str(t);
                                        if let Some(tx) = &stream_tx {
                                            emitted_any_delta.store(true, std::sync::atomic::Ordering::SeqCst);
                                            let _ = tx.send(ModelStreamEvent::ReasoningDelta(t.to_string()));
                                        }
                                    }
                                }
                                "signature_delta" => {
                                    if let Some(s) = delta.get("signature").and_then(|v| v.as_str()) {
                                        b.signature.push_str(s);
                                    }
                                }
                                "input_json_delta" => {
                                    if let Some(p) = delta.get("partial_json").and_then(|v| v.as_str()) {
                                        b.tool_json.push_str(p);
                                        if let Some(tx) = &stream_tx {
                                            let _ = tx.send(ModelStreamEvent::ToolCallDelta {
                                                call_id: b.tool_id.clone(),
                                                delta: p.to_string(),
                                            });
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        "message_delta" => {
                            if let Some(sr) = val
                                .get("delta")
                                .and_then(|d| d.get("stop_reason"))
                                .and_then(|v| v.as_str())
                            {
                                stop_reason = Some(sr.to_string());
                            }
                            if let Some(u) = val.get("usage") {
                                usage.output_tokens = u
                                    .get("output_tokens")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(usage.output_tokens as u64)
                                    as usize;
                            }
                        }
                        "message_stop" => {
                            completed = true;
                        }
                        "error" => {
                            bail!("Anthropic stream error: {joined}");
                        }
                        _ => {}
                    }
                }
                current_event.clear();
                current_data.clear();
            } else if let Some(rest) = line.strip_prefix("event:") {
                current_event = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("data:") {
                current_data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
            }
        }
    }

    // Flush any trailing un-newlined SSE line remaining in `raw_buf` at EOF.
    if !raw_buf.is_empty() {
        if raw_buf.last() == Some(&b'\r') {
            raw_buf.pop();
        }
        let tail_line = String::from_utf8(raw_buf).context("invalid UTF-8 in trailing Anthropic SSE")?;
        if let Some(rest) = tail_line.strip_prefix("event:") {
            current_event = rest.trim().to_string();
        } else if let Some(rest) = tail_line.strip_prefix("data:") {
            current_data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
    }

    if !current_data.is_empty() {
        let joined = current_data.join("\n");
        if let Ok(val) = serde_json::from_str::<Value>(&joined) {
            let ty = val
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or(&current_event);
            if ty == "message_stop" {
                completed = true;
            }
        }
    }

    if !completed {
        bail!("Anthropic SSE stream ended before message_stop");
    }
    usage.total_tokens = usage.input_tokens + usage.output_tokens;

    let mut output_items = Vec::new();
    let mut assistant_text = String::new();
    let mut tool_calls = Vec::new();

    for b in blocks.into_values() {
        match b.block_type.as_str() {
            "thinking" => {
                output_items.push(ContextItem::OpaqueReasoning {
                    provider: "anthropic".to_string(),
                    payload: json!({
                        "type": "thinking",
                        "thinking": b.thinking,
                        "signature": b.signature
                    }),
                });
            }
            "redacted_thinking" => {
                output_items.push(ContextItem::OpaqueReasoning {
                    provider: "anthropic".to_string(),
                    payload: json!({
                        "type": "redacted_thinking",
                        "data": b.redacted_data
                    }),
                });
            }
            "text" => {
                assistant_text.push_str(&b.text);
                if !b.text.is_empty() {
                    output_items.push(ContextItem::AssistantText { text: b.text });
                }
            }
            "tool_use" => {
                let raw_args = if b.tool_json.is_empty() {
                    "{}".to_string()
                } else {
                    b.tool_json
                };
                let (code, timeout_ms, parse_error) = if b.tool_name != "repl" {
                    (
                        String::new(),
                        None,
                        Some(format!(
                            "unknown tool '{}'; only `repl` is available",
                            b.tool_name
                        )),
                    )
                } else {
                    match serde_json::from_str::<Value>(&raw_args) {
                        Ok(v) => match v.get("code").and_then(|c| c.as_str()) {
                            Some(c) => (
                                c.to_string(),
                                v.get("timeout_ms").and_then(|t| t.as_u64()),
                                None,
                            ),
                            None => (
                                String::new(),
                                None,
                                Some("invalid `repl` input: missing `code` string".into()),
                            ),
                        },
                        Err(e) => (
                            String::new(),
                            None,
                            Some(format!("malformed JSON in tool_use input: {e}")),
                        ),
                    }
                };
                output_items.push(ContextItem::ToolCall {
                    call_id: b.tool_id.clone(),
                    name: b.tool_name.clone(),
                    code: code.clone(),
                    is_custom: false,
                    raw_arguments: Some(raw_args),
                });
                tool_calls.push(ToolCall {
                    call_id: b.tool_id,
                    name: b.tool_name,
                    code,
                    timeout_ms,
                    is_custom: false,
                    parse_error,
                });
            }
            _ => {}
        }
    }

    match stop_reason.as_deref() {
        Some("max_tokens") => {
            if tool_calls.is_empty() {
                let note = "\n\n[seffle:truncated stop_reason=max_tokens]";
                assistant_text.push_str(note);
                output_items.push(ContextItem::AssistantText {
                    text: note.to_string(),
                });
            } else {
                for tc in &mut tool_calls {
                    if tc.parse_error.is_none() {
                        tc.parse_error = Some(
                            "tool_use JSON was truncated at max_tokens; split the cell into smaller steps".into(),
                        );
                    }
                }
            }
        }
        Some("refusal") => {
            let note = "[seffle:refusal stop_reason=refusal]";
            if assistant_text.trim().is_empty() {
                assistant_text = note.to_string();
            } else {
                assistant_text.push_str("\n\n");
                assistant_text.push_str(note);
            }
        }
        _ => {}
    }

    Ok(ModelTurnOutput {
        response_id,
        output_items,
        assistant_text,
        tool_calls,
        usage,
        turn_state: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ReplMode, ToolFormat};

    #[test]
    fn builds_anthropic_payload_with_checkpoint_cache_controls_and_reasoning_filter() {
        let client = AnthropicMessagesClient::new("test-key".into(), None).unwrap();
        let req = ModelRequest {
            session_id: "s1".into(),
            prompt_cache_key: None,
            model: "claude-sonnet-4-5".into(),
            instructions: "sys prompt".into(),
            input: vec![
                ContextItem::user_text("Inspect repo"),
                ContextItem::user_image("image/png", "iVBORw0KGgo="),
                ContextItem::OpaqueReasoning {
                    provider: "openai".into(),
                    payload: json!({"type": "reasoning", "encrypted_content": "abc"}),
                },
                ContextItem::OpaqueReasoning {
                    provider: "anthropic".into(),
                    payload: json!({"type": "thinking", "thinking": "hmm", "signature": "sig1"}),
                },
                ContextItem::ToolCall {
                    call_id: "toolu_1".into(),
                    name: "repl".into(),
                    code: "1+1".into(),
                    is_custom: false,
                    raw_arguments: Some(r#"{"code":"1+1"}"#.into()),
                },
                ContextItem::tool_result("toolu_1", "2", false),
                ContextItem::user_text("Next step"),
            ],
            cache_breakpoint_indices: vec![5],
            tool_format: ToolFormat::Function,
            repl_mode: ReplMode::Python,
            reasoning_effort: Some("low".into()),
            verbosity: None,
            turn_state: None,
            allow_tools: true,
        };

        let payload = client.build_payload(&req);
        assert_eq!(payload["system"][0]["cache_control"]["type"], "ephemeral");
        assert!(payload["tools"][0].get("cache_control").is_none());
        assert_eq!(payload["tool_choice"]["disable_parallel_tool_use"], true);
        assert_eq!(payload["thinking"]["budget_tokens"], 2048);

        let full_json = serde_json::to_string(&payload).unwrap();
        let cc_count = full_json.matches("\"cache_control\"").count();
        assert!(
            cc_count <= 4,
            "Anthropic forbids >4 cache_control blocks, got {cc_count}"
        );

        let msgs = payload["messages"].as_array().unwrap();
        let serialized = serde_json::to_string(&msgs).unwrap();
        assert!(serialized.contains("\"media_type\":\"image/png\""));
        assert!(serialized.contains("\"signature\":\"sig1\""));
        assert!(!serialized.contains("encrypted_content"));
        assert!(serialized.contains("\"cache_control\":{\"type\":\"ephemeral\"}"));
    }

    #[test]
    fn anthropic_base_url_normalizes_v1_suffix() {
        let c1 = AnthropicMessagesClient::new("k".into(), Some("https://proxy.example.com/v1".into())).unwrap();
        assert_eq!(c1.endpoint, "https://proxy.example.com/v1/messages");
        let c2 = AnthropicMessagesClient::new("k".into(), Some("https://proxy.example.com/v1/".into())).unwrap();
        assert_eq!(c2.endpoint, "https://proxy.example.com/v1/messages");
        let c3 = AnthropicMessagesClient::new("k".into(), Some("https://proxy.example.com".into())).unwrap();
        assert_eq!(c3.endpoint, "https://proxy.example.com/v1/messages");
        let c4 = AnthropicMessagesClient::new("k".into(), Some("https://proxy.example.com/v1/messages".into())).unwrap();
        assert_eq!(c4.endpoint, "https://proxy.example.com/v1/messages");
    }

    #[test]
    fn modern_claude_uses_adaptive_thinking_and_omits_tools_when_disabled() {
        let client = AnthropicMessagesClient::new("k".into(), None).unwrap();
        let req = ModelRequest {
            session_id: "s2".into(),
            prompt_cache_key: None,
            model: "claude-opus-4-6".into(),
            instructions: "sys".into(),
            input: vec![ContextItem::user_text("Summarize")],
            cache_breakpoint_indices: vec![],
            tool_format: ToolFormat::Function,
            repl_mode: ReplMode::Python,
            reasoning_effort: Some("high".into()),
            verbosity: None,
            turn_state: None,
            allow_tools: false,
        };
        let payload = client.build_payload(&req);
        assert_eq!(payload["thinking"]["type"], "adaptive");
        assert!(payload["thinking"].get("budget_tokens").is_none());
        assert_eq!(payload["output_config"]["effort"], "high");
        // Keep identical `tools` schema for KV-cache preservation + valid tool_use history,
        // disabling calls strictly via `tool_choice: {"type": "none"}`!
        assert_eq!(payload["tools"][0]["name"], "repl");
        assert_eq!(payload["tool_choice"]["type"], "none");
    }
}
