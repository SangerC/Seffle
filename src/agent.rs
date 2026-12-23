use crate::config::{ReplMode, SeffleConfig, model_context_limit};
use crate::context::{BlockKind, ContextManager, ContextSnapshot, ContextStats, RewindReport};
use crate::jobs::JobSupervisor;
use crate::llm::{
    ContextItem, ImageAttachment, ModelClient, ModelRequest, ModelStreamEvent, ModelTurnOutput,
    TokenUsage,
};
use crate::mcp::McpManager;
use crate::prompt::{build_instructions, format_wake_event, truncate_label};
use crate::repl::{EvalOutput, HostBridge, ReplBackend, spawn_repl_with_sandbox};
use crate::sandbox::SandboxMode;
use crate::subagents::SubagentSupervisor;
use crate::wait::{SteerQueue, WaitSpec, WakeMux, WakeResult};
use crate::workspace::{
    AllowAllPolicy, PolicyEngine, ReadOnlyPolicy, WorkspaceBoundaryPolicy, WorkspaceFs,
};
use anyhow::{Result, bail};
use async_trait::async_trait;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{Mutex, RwLock, mpsc, watch};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    MaxSteps,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TextDelta { delta: String },
    ReasoningDelta { delta: String },
    /// Emitted when a transient mid-stream failure triggers a retry so consumers clear partial output.
    StreamReset,
    ReplStarted { call_id: String, step: usize, code: String },
    ReplFinished { call_id: String, step: usize, output: EvalOutput },
    ContextRewound { report: RewindReport },
    YieldWaiting { spec: WaitSpec },
    YieldWoke { result: WakeResult },
    SteeringInjected { text: String },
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
}

/// Thin prefix router delegating each capability family to its owning module.
/// Offloads synchronous filesystem I/O onto `spawn_blocking` and threads cooperative `cancel_rx`.
struct SessionBridge {
    workspace: WorkspaceFs,
    context: Arc<Mutex<ContextManager>>,
    jobs: JobSupervisor,
    subagents: SubagentSupervisor,
    wake_mux: WakeMux,
    mcp: McpManager,
    active_cancel: Arc<RwLock<Option<watch::Receiver<bool>>>>,
}

#[async_trait]
impl HostBridge for SessionBridge {
    async fn call(&self, method: &str, params: Value) -> Result<Value> {
        let cancel_rx = self.active_cancel.read().await.clone();
        if method.starts_with("fs.") {
            let ws = self.workspace.clone();
            let m = method.to_string();
            tokio::task::spawn_blocking(move || ws.dispatch_bridge(&m, &params))
                .await
                .map_err(|e| anyhow::anyhow!("fs bridge join error: {e}"))?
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
        }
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
    active_cancel: Arc<RwLock<Option<watch::Receiver<bool>>>>,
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
        let id = format!("sess_{}", uuid::Uuid::new_v4().simple());
        Self::build_internal(id, config, model, mcp, depth, None, None).await
    }

    pub async fn create_forked(
        config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        depth: usize,
        fork: ForkedPrefix,
    ) -> Result<Self> {
        let id = format!("sess_{}", uuid::Uuid::new_v4().simple());
        Self::build_internal(id, config, model, mcp, depth, None, Some(fork)).await
    }

    pub async fn restore_from_snapshot(
        id: String,
        config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        snapshot: ContextSnapshot,
    ) -> Result<Self> {
        Self::build_internal(id, config, model, mcp, 0, Some(snapshot), None).await
    }

    async fn build_internal(
        id: String,
        mut config: SeffleConfig,
        model: Arc<dyn ModelClient>,
        mcp: McpManager,
        depth: usize,
        snapshot: Option<ContextSnapshot>,
        fork: Option<ForkedPrefix>,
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
        let repl = spawn_repl_with_sandbox(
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
            if had_history && !already_marked {
                ctx_mgr.push_block(
                    BlockKind::Handoff,
                    "session_restored",
                    vec![ContextItem::developer_text(
                        "[seffle:session_restored] Conversation history was restored from the session journal; the REPL process restarted cleanly so prior in-memory variables and `out[n]` were cleared.",
                    )],
                );
            }
        }

        let context = Arc::new(Mutex::new(ctx_mgr));
        let mcp_names = mcp.configured_server_names().await;
        let instructions = inherited_instructions
            .unwrap_or_else(|| build_instructions(&config, &workspace, &mcp_names));
        let subagents = SubagentSupervisor::new(
            config.clone(),
            model.clone(),
            mcp.clone(),
            workspace.clone(),
            context.clone(),
            prompt_cache_key.clone(),
            instructions.clone(),
            depth,
        );
        let steer = SteerQueue::new();
        let wake_mux = WakeMux::new(jobs.clone(), subagents.clone(), steer.clone());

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
            active_cancel: Arc::new(RwLock::new(None)),
        })
    }

    pub fn steer_queue(&self) -> SteerQueue {
        self.steer.clone()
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
        self.jobs.kill_all().await;
        self.repl.shutdown().await;
    }

    fn make_bridge(&self) -> Arc<dyn HostBridge> {
        Arc::new(SessionBridge {
            workspace: self.workspace.clone(),
            context: self.context.clone(),
            jobs: self.jobs.clone(),
            subagents: self.subagents.clone(),
            wake_mux: self.wake_mux.clone(),
            mcp: self.mcp.clone(),
            active_cancel: self.active_cancel.clone(),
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
        self.push_initial_prompt(prompt, images).await;
        let bridge = self.make_bridge();

        let mut steps = 0usize;
        let mut repl_calls = 0usize;
        let mut rewinds = 0usize;
        let mut turn_usage = TokenUsage::default();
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
                if self
                    .maybe_hard_compact(&mut turn_usage, &event_tx, &mut cancel_rx)
                    .await
                {
                    rewinds += 1;
                    turn_state = None;
                }
                if self.drain_steering(&event_tx).await > 0 {
                    turn_state = None;
                }

                steps += 1;
                let step_started = Instant::now();
                let model_res = self
                    .request_model_step(&turn_state, &event_tx, &mut cancel_rx, true)
                    .await;
                let Some(model_out) = (match model_res {
                    Ok(opt) => opt,
                    Err(e) if is_context_overflow_error(&e) => {
                        let manifest = self.repl.memory_manifest(&[]).await.unwrap_or_default();
                        let compacted = self.context.lock().await.force_overflow_compact(&manifest);
                        if let Some(report) = compacted {
                            rewinds += 1;
                            turn_state = None;
                            if let Some(tx) = &event_tx {
                                let _ = tx.send(AgentEvent::ContextRewound { report });
                            }
                            self.request_model_step(&turn_state, &event_tx, &mut cancel_rx, true)
                                .await?
                        } else {
                            return Err(e);
                        }
                    }
                    Err(e) => return Err(e),
                }) else {
                    stop_reason = StopReason::Cancelled;
                    break;
                };
                let llm_ms = step_started.elapsed().as_millis() as u64;
                turn_state = model_out.turn_state.clone();
                turn_usage.add_assign(&model_out.usage);
                self.context.lock().await.record_usage(&model_out.usage);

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
                        "kind": "final", "llm_ms": llm_ms, "usage": model_out.usage,
                        "uncached_input": model_out.usage.uncached_input_tokens(),
                        "assistant_chars": final_text.len(),
                    }))
                    .await;
                    if self.drain_steering(&event_tx).await > 0 {
                        turn_state = None;
                        continue;
                    }
                    stop_reason = StopReason::EndTurn;
                    break;
                }

                let Some((tool_outputs, step_logs, any_failed)) = self
                    .execute_tool_calls(step, &model_out, &bridge, &event_tx, &mut cancel_rx)
                    .await
                else {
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
                repl_calls += model_out.tool_calls.len();
                self.rollup_subagent_usage(&mut turn_usage).await;

                let rewound_report = self
                    .commit_turn_or_rewind(
                        step,
                        model_out.output_items,
                        tool_outputs,
                        any_failed,
                        &event_tx,
                    )
                    .await?;
                if rewound_report.is_some() {
                    rewinds += 1;
                    turn_state = None;
                }

                self.log_trajectory(json!({
                    "ts": Utc::now().to_rfc3339(), "session_id": self.id, "step": step,
                    "kind": "tool_step", "llm_ms": llm_ms, "usage": model_out.usage,
                    "uncached_input": model_out.usage.uncached_input_tokens(),
                    "repl_calls": step_logs, "rewind": rewound_report,
                }))
                .await;

                if !self.handle_reactive_yield(&event_tx, &cancel_rx).await? {
                    stop_reason = StopReason::Cancelled;
                    break;
                }
                self.rollup_subagent_usage(&mut turn_usage).await;
            }

            // If we hit `max_steps_per_turn` without a final answer, spend ONE tool-free summary
            // turn on the warm cached prefix so capped agents/subagents never return empty text!
            if stop_reason == StopReason::MaxSteps
                && final_text.trim().is_empty()
                && !is_cancelled(&cancel_rx)
            {
                self.context.lock().await.push_block(
                    BlockKind::Handoff,
                    "step_cap_summary_request",
                    vec![ContextItem::developer_text(
                        "[seffle:step_cap] Step limit reached; tools are disabled for this final response. Summarize concisely what was accomplished, files modified, verification results, and any remaining items.",
                    )],
                );
                if let Ok(Some(sum_out)) = self
                    .request_model_step(&turn_state, &event_tx, &mut cancel_rx, false)
                    .await
                {
                    turn_usage.add_assign(&sum_out.usage);
                    self.context.lock().await.record_usage(&sum_out.usage);
                    final_text = sum_out.assistant_text.clone();
                    if !sum_out.output_items.is_empty() {
                        self.context.lock().await.push_block(
                            BlockKind::AssistantTurn,
                            "step_cap_summary",
                            sum_out.output_items,
                        );
                    }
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
        turn_usage: &mut TokenUsage,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel_rx: &mut Option<watch::Receiver<bool>>,
    ) -> bool {
        let should_compact = {
            let ctx = self.context.lock().await;
            let stats = ctx.stats();
            stats.hard_compact_required && stats.block_count > 2 && ctx.has_collapsible_history()
        };
        if !should_compact {
            return false;
        }
        let manifest = self.repl.memory_manifest(&[]).await.unwrap_or_default();

        // Spend ONE cache-warm, tool-free model turn to write a lossless handoff summary
        // (decisions, modified files, constraints, next steps) instead of losing state to
        // mechanical block labels! Falls back cleanly if the model call fails or returns empty.
        let model_summary = self
            .generate_compaction_handoff(&manifest, turn_usage, cancel_rx)
            .await;

        // Never destructively compact history if the user cancelled during handoff generation!
        if is_cancelled(cancel_rx) {
            return false;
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
            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::ContextRewound { report });
            }
            return true;
        }
        false
    }

    async fn generate_compaction_handoff(
        &self,
        repl_manifest: &str,
        turn_usage: &mut TokenUsage,
        cancel_rx: &mut Option<watch::Receiver<bool>>,
    ) -> Option<String> {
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
                (!trimmed.is_empty()).then_some(trimmed)
            }
            _ => None,
        }
    }

    async fn request_model_step(
        &self,
        turn_state: &Option<String>,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel_rx: &mut Option<watch::Receiver<bool>>,
        allow_tools: bool,
    ) -> Result<Option<ModelTurnOutput>> {
        let (input_items, cache_breakpoint_indices) =
            self.context.lock().await.to_items_with_breakpoints();
        let (m_tx, mut m_rx) = mpsc::unbounded_channel();
        let ev_clone = event_tx.clone();
        let forward_task = tokio::spawn(async move {
            while let Some(ev) = m_rx.recv().await {
                if let Some(tx) = &ev_clone {
                    match ev {
                        ModelStreamEvent::TextDelta(delta) => {
                            let _ = tx.send(AgentEvent::TextDelta { delta });
                        }
                        ModelStreamEvent::ReasoningDelta(delta) => {
                            let _ = tx.send(AgentEvent::ReasoningDelta { delta });
                        }
                        ModelStreamEvent::StreamReset => {
                            let _ = tx.send(AgentEvent::StreamReset);
                        }
                        ModelStreamEvent::ToolCallDelta { .. } => {}
                    }
                }
            }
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
        let _ = forward_task.await;
        Ok(out)
    }

    async fn execute_tool_calls(
        &mut self,
        step: usize,
        model_out: &ModelTurnOutput,
        bridge: &Arc<dyn HostBridge>,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
        cancel_rx: &mut Option<watch::Receiver<bool>>,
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
                None => return None,
            };

            if eval_res.error.is_some() || eval_res.timed_out || eval_res.state_lost {
                any_failed = true;
            }
            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::ReplFinished {
                    call_id: call.call_id.clone(),
                    step,
                    output: eval_res.clone(),
                });
            }

            let warn = self.context.lock().await.budget_warning();
            let formatted = eval_res.format_for_model(
                self.config.repl_mode,
                self.config.max_output_chars,
                warn.as_deref(),
            );
            logs.push(json!({
                "call_id": call.call_id, "cell_index": eval_res.cell_index,
                "code_chars": call.code.len(), "code": call.code,
                "output_chars": formatted.len(), "duration_ms": eval_res.duration_ms,
                "timed_out": eval_res.timed_out, "state_lost": eval_res.state_lost,
                "has_error": eval_res.error.is_some(),
            }));
            outputs.push(ContextItem::tool_result(
                &call.call_id,
                formatted,
                call.is_custom,
            ));
        }
        Some((outputs, logs, any_failed))
    }

    async fn commit_turn_or_rewind(
        &mut self,
        step: usize,
        mut model_items: Vec<ContextItem>,
        mut tool_outputs: Vec<ContextItem>,
        any_failed: bool,
        event_tx: &Option<mpsc::UnboundedSender<AgentEvent>>,
    ) -> Result<Option<RewindReport>> {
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
        let pending_op = self.context.lock().await.take_pending_op();
        if let Some(op) = pending_op {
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
            let report = self.context.lock().await.apply_rewind(op, &manifest)?;
            if let Some(tx) = event_tx {
                let _ = tx.send(AgentEvent::ContextRewound {
                    report: report.clone(),
                });
            }
            Ok(Some(report))
        } else {
            model_items.extend(tool_outputs);
            self.context.lock().await.push_block(
                BlockKind::ToolExchange,
                format!("repl_step_{step}"),
                model_items,
            );
            Ok(None)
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
        if wake_res.cancelled {
            return Ok(false);
        }
        if let Some(tx) = event_tx {
            let _ = tx.send(AgentEvent::YieldWoke {
                result: wake_res.clone(),
            });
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
