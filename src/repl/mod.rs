pub mod bash;
pub mod js;
pub mod python;

use crate::config::ReplMode;
use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalOutput {
    pub cell_index: usize,
    pub stdout: String,
    pub stderr: String,
    pub value: Option<String>,
    pub error: Option<String>,
    pub duration_ms: u64,
    pub timed_out: bool,
    #[serde(default)]
    pub state_lost: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OutputFormatMetrics {
    pub raw_bytes: usize,
    pub sent_bytes: usize,
    pub truncated_bytes: usize,
    pub was_truncated: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VarRestoreReport {
    pub restored: Vec<String>,
    pub skipped: Vec<String>,
}

impl EvalOutput {
    /// Format a compact, token-efficient representation for the LLM context while pointing to
    /// `out[cell_index]` in REPL memory whenever truncation occurs.
    pub fn format_for_model(
        &self,
        mode: ReplMode,
        max_chars: usize,
        budget_warning: Option<&str>,
    ) -> String {
        self.format_for_model_with_metrics(mode, max_chars, budget_warning)
            .0
    }

    /// Format for model context AND return exact pre/post truncation byte counts (kept separate
    /// from provider-reported token usage).
    pub fn format_for_model_with_metrics(
        &self,
        mode: ReplMode,
        max_chars: usize,
        budget_warning: Option<&str>,
    ) -> (String, OutputFormatMetrics) {
        let mut sections = Vec::new();

        if !self.stdout.is_empty() {
            sections.push(self.stdout.trim_end().to_string());
        }
        if !self.stderr.is_empty() {
            sections.push(format!("[stderr]\n{}", self.stderr.trim_end()));
        }
        if let Some(val) = &self.value {
            if !val.is_empty() {
                sections.push(val.trim_end().to_string());
            }
        }
        if let Some(err) = &self.error {
            sections.push(format!("[error]\n{}", err.trim_end()));
        }
        if self.timed_out {
            let hint = match mode {
                ReplMode::Python | ReplMode::Js => {
                    "use `run(cmd, timeout=...)` or `jobs.spawn(...)` + `jobs.wait(...)` / `jobs.yield_until(...)` for long commands"
                }
                ReplMode::Bash => {
                    "run long commands in background (`cmd > /tmp/out.log 2>&1 &`) or pass a larger `timeout_ms`"
                }
            };
            sections.push(format!("[timed_out after {}ms; {hint}]", self.duration_ms));
        }
        if self.state_lost {
            sections.push(
                "[warning: REPL worker restarted; previous in-memory variables and `out[n]` were lost]"
                    .to_string(),
            );
        }

        let mut body = if sections.is_empty() {
            format!(
                "(ok, no output; cell={}, {}ms)",
                self.cell_index, self.duration_ms
            )
        } else {
            sections.join("\n")
        };

        let raw_bytes = body.len();
        let mut truncated_bytes = 0usize;
        let mut was_truncated = false;

        if body.len() > max_chars {
            let head_len = (max_chars * 2) / 3;
            let tail_len = max_chars.saturating_sub(head_len);
            let head = truncate_utf8_prefix(&body, head_len);
            let tail = truncate_utf8_suffix(&body, tail_len);
            let omitted = body.len().saturating_sub(head.len() + tail.len());
            truncated_bytes = omitted;
            was_truncated = true;
            let ptr = match mode {
                ReplMode::Bash => format!("$SEFFLE_OUT/{}.txt", self.cell_index),
                ReplMode::Python | ReplMode::Js => format!("REPL `out[{}]`", self.cell_index),
            };
            body = format!(
                "{head}\n\n... [truncated {omitted} chars; full output preserved in {ptr}] ...\n\n{tail}"
            );
        }

        if let Some(warn) = budget_warning {
            body.push('\n');
            body.push_str(warn);
        }

        let sent_bytes = body.len();
        (
            body,
            OutputFormatMetrics {
                raw_bytes,
                sent_bytes,
                truncated_bytes,
                was_truncated,
            },
        )
    }
}

fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    &s[..idx]
}

fn truncate_utf8_suffix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut idx = s.len().saturating_sub(max_bytes);
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    &s[idx..]
}

/// Callback handler exposed by the Rust daemon to REPL workers so code inside the REPL can invoke
/// `ctx.*`, `jobs.*`, and `mcp.*` synchronously without leaving the cell.
#[async_trait]
pub trait HostBridge: Send + Sync {
    async fn call(&self, method: &str, params: Value) -> Result<Value>;
}

#[async_trait]
pub trait ReplBackend: Send + Sync {
    fn mode(&self) -> ReplMode;
    async fn eval(
        &mut self,
        code: &str,
        timeout_ms: u64,
        bridge: Arc<dyn HostBridge>,
    ) -> Result<EvalOutput>;
    /// Summarize live variables and saved `out[n]` buffers surviving in REPL RAM.
    async fn memory_manifest(&mut self, keep_vars: &[String]) -> Result<String>;
    /// Opt-in restoration of explicitly saved JSON-compatible variables without code replay.
    async fn restore_vars(
        &mut self,
        vars: &serde_json::Map<String, Value>,
    ) -> Result<VarRestoreReport> {
        Ok(VarRestoreReport {
            restored: Vec::new(),
            skipped: vars
                .keys()
                .map(|k| format!("{k} (unsupported in {} mode)", self.mode().as_str()))
                .collect(),
        })
    }
    async fn reset(&mut self) -> Result<()>;
    /// Terminate the REPL worker and its entire child process group cleanly.
    async fn shutdown(&mut self);
}

pub async fn spawn_repl(
    mode: ReplMode,
    cwd: &Path,
    trust_repo_env: bool,
) -> Result<Box<dyn ReplBackend>> {
    spawn_repl_with_sandbox(
        mode,
        cwd,
        trust_repo_env,
        crate::sandbox::SandboxMode::DangerFullAccess,
    )
    .await
}

pub async fn spawn_repl_with_sandbox(
    mode: ReplMode,
    cwd: &Path,
    trust_repo_env: bool,
    sandbox_mode: crate::sandbox::SandboxMode,
) -> Result<Box<dyn ReplBackend>> {
    match mode {
        ReplMode::Python => Ok(Box::new(
            python::PythonRepl::spawn_with_opts(cwd, trust_repo_env, sandbox_mode).await?,
        )),
        ReplMode::Bash => Ok(Box::new(
            bash::BashRepl::spawn_with_opts(cwd, trust_repo_env, sandbox_mode).await?,
        )),
        ReplMode::Js => Ok(Box::new(
            js::JsRepl::spawn_with_opts(cwd, trust_repo_env, sandbox_mode).await?,
        )),
    }
}
