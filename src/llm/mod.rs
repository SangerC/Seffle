pub mod anthropic;
pub mod openai;

use crate::config::{ReplMode, ToolFormat};
use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageAttachment {
    pub mime_type: String,
    pub data_base64: String,
}

/// Provider-agnostic canonical conversation item IR.
///
/// Decouples `ContextManager`, session journaling, and `AgentSession` from any single vendor's
/// wire JSON while carrying optional opaque vendor reasoning payloads (`encrypted_content` on
/// OpenAI, `thinking` + `signature` on Anthropic) for lossless same-provider roundtrips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContextItem {
    UserText {
        text: String,
    },
    UserImage {
        mime_type: String,
        data_base64: String,
    },
    DeveloperText {
        text: String,
    },
    AssistantText {
        text: String,
    },
    ToolCall {
        call_id: String,
        name: String,
        code: String,
        #[serde(default)]
        is_custom: bool,
        /// Original JSON arguments string when emitted as a JSON function call (preserves exact prefix bytes).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw_arguments: Option<String>,
    },
    ToolResult {
        call_id: String,
        output: String,
        #[serde(default)]
        is_custom: bool,
    },
    OpaqueReasoning {
        provider: String,
        payload: Value,
    },
}

impl ContextItem {
    pub fn user_text(text: impl Into<String>) -> Self {
        Self::UserText { text: text.into() }
    }

    pub fn user_image(mime_type: impl Into<String>, data_base64: impl Into<String>) -> Self {
        Self::UserImage {
            mime_type: mime_type.into(),
            data_base64: data_base64.into(),
        }
    }

    pub fn developer_text(text: impl Into<String>) -> Self {
        Self::DeveloperText { text: text.into() }
    }

    pub fn assistant_text(text: impl Into<String>) -> Self {
        Self::AssistantText { text: text.into() }
    }

    pub fn tool_result(call_id: impl Into<String>, output: impl Into<String>, is_custom: bool) -> Self {
        Self::ToolResult {
            call_id: call_id.into(),
            output: output.into(),
            is_custom,
        }
    }

    pub fn approx_chars(&self) -> usize {
        match self {
            ContextItem::UserText { text }
            | ContextItem::DeveloperText { text }
            | ContextItem::AssistantText { text } => text.len() + 24,
            // Count image tokens realistically (~1,500 tokens ≈ 6,000 chars) rather than raw base64 length.
            ContextItem::UserImage { .. } => 6_000,
            ContextItem::ToolCall {
                code,
                raw_arguments,
                ..
            } => raw_arguments.as_ref().map_or(code.len(), String::len) + 64,
            ContextItem::ToolResult { output, .. } => output.len() + 48,
            ContextItem::OpaqueReasoning { payload, .. } => payload.to_string().len() + 16,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub call_id: String,
    pub name: String,
    pub code: String,
    pub timeout_ms: Option<u64>,
    pub is_custom: bool,
    #[serde(default)]
    pub parse_error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: usize,
    pub cached_input_tokens: usize,
    pub output_tokens: usize,
    pub reasoning_tokens: usize,
    pub total_tokens: usize,
}

impl TokenUsage {
    pub fn uncached_input_tokens(&self) -> usize {
        self.input_tokens.saturating_sub(self.cached_input_tokens)
    }

    pub fn cache_hit_ratio(&self) -> f32 {
        if self.input_tokens == 0 {
            0.0
        } else {
            self.cached_input_tokens as f32 / self.input_tokens as f32
        }
    }

    pub fn add_assign(&mut self, other: &TokenUsage) {
        self.input_tokens += other.input_tokens;
        self.cached_input_tokens += other.cached_input_tokens;
        self.output_tokens += other.output_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
        self.total_tokens += other.total_tokens;
    }
}

#[derive(Debug, Clone)]
pub enum ModelStreamEvent {
    TextDelta(String),
    ReasoningDelta(String),
    ToolCallDelta { call_id: String, delta: String },
    /// Emitted before a mid-stream retry so UIs/clients can clear any partial streamed buffer.
    StreamReset,
}

#[derive(Debug, Clone)]
pub struct ModelRequest {
    pub session_id: String,
    /// Optional explicit KV-cache routing key (defaults to `session_id`; set to parent's key on
    /// prefix-forked subagents so OpenAI routes forked children to the same warm GPU replica!).
    pub prompt_cache_key: Option<String>,
    pub model: String,
    pub instructions: String,
    pub input: Vec<ContextItem>,
    /// Item indices corresponding to Seffle `ctx.checkpoint` boundaries so providers with explicit
    /// prompt-cache breakpoints (like Anthropic Claude) can pin cache markers directly onto them!
    pub cache_breakpoint_indices: Vec<usize>,
    pub tool_format: ToolFormat,
    pub repl_mode: ReplMode,
    pub reasoning_effort: Option<String>,
    pub verbosity: Option<String>,
    pub turn_state: Option<String>,
    /// When `false`, disables tool calling (used for cache-warm compaction handoffs & step-cap summaries).
    pub allow_tools: bool,
}

/// Parse an HTTP `Retry-After` header (integer/float seconds, capped at 60s) into milliseconds.
pub fn parse_retry_after_ms(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    let raw = headers.get("retry-after")?.to_str().ok()?.trim();
    if let Ok(secs) = raw.parse::<f64>() {
        if secs.is_finite() && secs >= 0.0 {
            return Some(((secs * 1000.0) as u64).clamp(250, 60_000));
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct ModelTurnOutput {
    pub response_id: Option<String>,
    pub output_items: Vec<ContextItem>,
    pub assistant_text: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: TokenUsage,
    pub turn_state: Option<String>,
}

#[async_trait]
pub trait ModelClient: Send + Sync {
    async fn complete(
        &self,
        req: ModelRequest,
        stream_tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    ) -> Result<ModelTurnOutput>;
}

/// Optional first-line pragma for freeform `custom` tool input:
/// `# timeout: 120` or `// timeout: 120` (seconds) or `timeout_ms: 90000`.
pub fn parse_timeout_pragma(code: &str) -> Option<u64> {
    let first = code.lines().next()?.trim();
    let rest = first
        .strip_prefix("#")
        .or_else(|| first.strip_prefix("//"))?
        .trim();
    if let Some(secs) = rest.strip_prefix("timeout:") {
        let s: f64 = secs.trim().trim_end_matches('s').trim().parse().ok()?;
        if s > 0.0 {
            return Some((s * 1000.0) as u64);
        }
    }
    if let Some(ms) = rest.strip_prefix("timeout_ms:") {
        let m: u64 = ms.trim().parse().ok()?;
        if m > 0 {
            return Some(m);
        }
    }
    None
}

pub fn repl_tool_description(mode: ReplMode) -> &'static str {
    match mode {
        ReplMode::Python => "Execute code in the persistent Python 3 workspace REPL. Variables, imports, and `out[n]` persist across turns and context rewinds. Helpers in scope: `read`, `write`, `edit`, `apply_patch`, `grep`, `glob`, `sh`, `run`, `ctx`, `jobs`, `agents`, `mcp`.",
        ReplMode::Js => "Execute code in the persistent Node.js workspace REPL (top-level `await` supported; global variables and `out[n]` persist across turns). Helpers in scope: `read`, `write`, `edit`, `apply_patch`, `grep`, `glob`, `sh`, `run`, `ctx`, `jobs`, `agents`, `mcp`.",
        ReplMode::Bash => "Execute commands in the persistent Bash shell REPL. Working directory, variables, functions, and `$SEFFLE_OUT/<cell>.txt` persist across turns. Built-in shell bridges: `apply_patch`, `ctx_stats`, `ctx_checkpoint`, `ctx_rewind`, `job_spawn`, `job_wait`, `job_yield`, `agent_spawn`, `agent_wait`, `mcp_list`, `mcp_call`.",
    }
}
