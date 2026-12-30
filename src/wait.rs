use crate::jobs::{JobProgress, JobSnapshot, JobSupervisor};
use crate::mcp::{McpManager, McpTaskSnapshot};
use crate::subagents::{SubagentSnapshot, SubagentSupervisor};
use anyhow::{Context, Result, bail};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use tokio::sync::{Mutex, watch};
use tokio::time::{Duration, Instant};

fn default_wait_timeout_ms() -> u64 {
    30_000
}

/// Lock-free wakeable steering queue: pushing a live user message bumps the generation `watch`
/// counter so ANY parked `WakeMux::wait` / `yield_until` wakes up in <1ms!
#[derive(Clone)]
pub struct SteerQueue {
    queue: Arc<Mutex<VecDeque<String>>>,
    gen_tx: Arc<watch::Sender<u64>>,
}

impl Default for SteerQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl SteerQueue {
    pub fn new() -> Self {
        let (gen_tx, _) = watch::channel(0u64);
        Self {
            queue: Arc::new(Mutex::new(VecDeque::new())),
            gen_tx: Arc::new(gen_tx),
        }
    }

    pub async fn push(&self, text: String) {
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.queue.lock().await.push_back(trimmed);
        let next = *self.gen_tx.borrow() + 1;
        let _ = self.gen_tx.send(next);
    }

    pub async fn has_pending(&self) -> bool {
        !self.queue.lock().await.is_empty()
    }

    pub async fn drain(&self) -> Vec<String> {
        self.queue.lock().await.drain(..).collect()
    }

    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.gen_tx.subscribe()
    }
}

/// Unified reactive wait specification across jobs, subagents, async MCP tasks, timers, and user steering.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WaitSpec {
    #[serde(default)]
    pub job_ids: Vec<String>,
    #[serde(default)]
    pub agent_ids: Vec<String>,
    #[serde(default)]
    pub mcp_ids: Vec<String>,
    #[serde(default)]
    pub until_regex: Option<String>,
    #[serde(default)]
    pub wait_all: bool,
    #[serde(default = "default_wait_timeout_ms")]
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WakeResult {
    pub triggered_by: String,
    pub timed_out: bool,
    pub cancelled: bool,
    pub matched_job: Option<String>,
    pub matched_line: Option<String>,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub jobs: Vec<JobSnapshot>,
    #[serde(default)]
    pub agents: Vec<SubagentSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mcp_tasks: Vec<McpTaskSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steering_messages: Vec<String>,
}

/// Unified event multiplexer replacing separate per-supervisor wait/yield loops.
/// Single `tokio::select!` over per-job `watch` receivers, subagent completion state,
/// async MCP task completion state, live `SteerQueue` wakeups, turn `cancel_rx`, and deadline timer.
#[derive(Clone)]
pub struct WakeMux {
    jobs: JobSupervisor,
    subagents: SubagentSupervisor,
    mcp: McpManager,
    steer: SteerQueue,
    pending_yield: Arc<Mutex<Option<WaitSpec>>>,
}

impl WakeMux {
    pub fn new(
        jobs: JobSupervisor,
        subagents: SubagentSupervisor,
        mcp: McpManager,
        steer: SteerQueue,
    ) -> Self {
        Self {
            jobs,
            subagents,
            mcp,
            steer,
            pending_yield: Arc::new(Mutex::new(None)),
        }
    }

    pub fn steer_queue(&self) -> &SteerQueue {
        &self.steer
    }

    pub async fn has_pending_yield(&self) -> bool {
        self.pending_yield.lock().await.is_some()
    }

    /// Stage (or merge into!) a turn-boundary reactive yield. Calling `jobs.yield_until(j1)` and
    /// `agents.yield_until(a1)` or `yield_until(mcp=m1)` in the same cell merges cleanly!
    pub async fn stage_yield(&self, mut spec: WaitSpec) -> Result<WaitSpec> {
        dedup_in_place(&mut spec.job_ids);
        dedup_in_place(&mut spec.agent_ids);
        dedup_in_place(&mut spec.mcp_ids);
        spec.until_regex = spec.until_regex.filter(|s| !s.is_empty());
        // Validate regex upfront inside the cell so an invalid pattern is a recoverable cell error,
        // NOT a post-cell turn abort!
        if let Some(pat) = &spec.until_regex {
            Regex::new(pat).with_context(|| format!("invalid yield_until regex '{pat}'"))?;
        }
        for id in &spec.job_ids {
            if !self.jobs.exists(id).await {
                bail!("unknown job id '{id}'");
            }
        }
        for id in &spec.agent_ids {
            if !self.subagents.exists(id).await {
                bail!("unknown subagent id '{id}'");
            }
        }
        for id in &spec.mcp_ids {
            if !self.mcp.task_exists(id).await {
                bail!("unknown MCP task id '{id}'");
            }
        }
        let mut slot = self.pending_yield.lock().await;
        let merged = if let Some(mut existing) = slot.take() {
            for id in spec.job_ids {
                if !existing.job_ids.contains(&id) {
                    existing.job_ids.push(id);
                }
            }
            for id in spec.agent_ids {
                if !existing.agent_ids.contains(&id) {
                    existing.agent_ids.push(id);
                }
            }
            for id in spec.mcp_ids {
                if !existing.mcp_ids.contains(&id) {
                    existing.mcp_ids.push(id);
                }
            }
            if let Some(new_rx) = spec.until_regex {
                existing.until_regex = match existing.until_regex {
                    None => Some(new_rx),
                    Some(old_rx) if old_rx == new_rx => Some(old_rx),
                    Some(old_rx) => Some(format!("(?:{old_rx})|(?:{new_rx})")),
                };
            }
            existing.timeout_ms = existing.timeout_ms.min(spec.timeout_ms);
            existing.wait_all = existing.wait_all || spec.wait_all;
            existing
        } else {
            spec
        };
        *slot = Some(merged.clone());
        Ok(merged)
    }

    pub async fn take_pending_yield(&self) -> Option<WaitSpec> {
        self.pending_yield.lock().await.take()
    }

    pub async fn clear_pending_yield(&self) {
        *self.pending_yield.lock().await = None;
    }

    pub async fn wait(
        &self,
        spec: &WaitSpec,
        mut cancel_rx: Option<watch::Receiver<bool>>,
        wake_on_steer: bool,
    ) -> Result<WakeResult> {
        let regex = match &spec.until_regex {
            Some(pat) if !pat.is_empty() => {
                Some(Regex::new(pat).with_context(|| format!("invalid regex '{pat}'"))?)
            }
            _ => None,
        };

        let mut job_ids = spec.job_ids.clone();
        dedup_in_place(&mut job_ids);
        let mut agent_ids = spec.agent_ids.clone();
        dedup_in_place(&mut agent_ids);
        let mut mcp_ids = spec.mcp_ids.clone();
        dedup_in_place(&mut mcp_ids);
        let mut norm_spec = spec.clone();
        norm_spec.job_ids = job_ids;
        norm_spec.agent_ids = agent_ids;
        norm_spec.mcp_ids = mcp_ids;
        let spec = &norm_spec;

        let mut job_watchers: Vec<(String, watch::Receiver<JobProgress>)> =
            Vec::with_capacity(spec.job_ids.len());
        for id in &spec.job_ids {
            job_watchers.push((id.clone(), self.jobs.subscribe(id).await?));
        }
        for id in &spec.agent_ids {
            if !self.subagents.exists(id).await {
                bail!("unknown subagent id '{id}'");
            }
        }
        for id in &spec.mcp_ids {
            if !self.mcp.task_exists(id).await {
                bail!("unknown MCP task id '{id}'");
            }
        }

        let mut agent_rx = self.subagents.subscribe_state();
        let mut mcp_rx = self.mcp.subscribe_task_state();
        let mut steer_rx = self.steer.subscribe();

        let start = Instant::now();
        let deadline = start + Duration::from_millis(spec.timeout_ms);
        let mut matched_jobs: HashSet<String> = HashSet::new();
        let mut last_match: Option<(String, String)> = None;

        loop {
            // 1. Immediate cancellation check
            if cancel_rx.as_ref().is_some_and(|c| *c.borrow()) {
                return Ok(self
                    .build_result("cancelled", false, true, None, None, start, spec, vec![])
                    .await);
            }

            // 2. Immediate live user steering wakeup (wakes parked yields in <1ms!)
            if wake_on_steer && self.steer.has_pending().await {
                let msgs = self.steer.drain().await;
                return Ok(self
                    .build_result("user_steer", false, false, None, None, start, spec, msgs)
                    .await);
            }

            // 3. Evaluate unified job + subagent readiness
            if let Some(res) = self
                .evaluate(
                    spec,
                    &job_watchers,
                    regex.as_ref(),
                    &mut matched_jobs,
                    &mut last_match,
                    start,
                )
                .await
            {
                return Ok(res);
            }

            // 4. Deadline check
            let now = Instant::now();
            if now >= deadline {
                return Ok(self
                    .build_result("timeout", true, false, None, None, start, spec, vec![])
                    .await);
            }
            let remaining = deadline - now;

            // 5. Single reactive select across jobs + subagents + steer + cancel + timer!
            let jobs_fut = async {
                if job_watchers.is_empty() {
                    std::future::pending::<()>().await;
                } else {
                    let mut futs: Vec<_> = job_watchers
                        .iter_mut()
                        .map(|(_, rx)| Box::pin(rx.changed()))
                        .collect();
                    let _ = futures_util::future::select_all(&mut futs).await;
                }
            };
            let agents_fut = async {
                if spec.agent_ids.is_empty() {
                    std::future::pending::<()>().await;
                } else {
                    let _ = agent_rx.changed().await;
                }
            };
            let mcp_fut = async {
                if spec.mcp_ids.is_empty() {
                    std::future::pending::<()>().await;
                } else {
                    let _ = mcp_rx.changed().await;
                }
            };
            let steer_fut = async {
                if !wake_on_steer {
                    std::future::pending::<()>().await;
                } else {
                    let _ = steer_rx.changed().await;
                }
            };
            let cancel_fut = async {
                if let Some(crx) = cancel_rx.as_mut() {
                    if crx.changed().await.is_err() {
                        // Sender dropped cleanly without signalling cancel; do not busy-spin!
                        std::future::pending::<()>().await;
                    }
                } else {
                    std::future::pending::<()>().await;
                }
            };

            tokio::select! {
                _ = jobs_fut => {}
                _ = agents_fut => {}
                _ = mcp_fut => {}
                _ = steer_fut => {}
                _ = cancel_fut => {}
                _ = tokio::time::sleep(remaining) => {}
            }
        }
    }

    async fn evaluate(
        &self,
        spec: &WaitSpec,
        job_watchers: &[(String, watch::Receiver<JobProgress>)],
        regex: Option<&Regex>,
        matched_jobs: &mut HashSet<String>,
        last_match: &mut Option<(String, String)>,
        start: Instant,
    ) -> Option<WakeResult> {
        let total_targets = job_watchers.len() + spec.agent_ids.len() + spec.mcp_ids.len();
        if total_targets == 0 {
            // Pure timer wait — only wakes on steer, cancel, or deadline.
            return None;
        }

        // Check regex matches on watched jobs
        if let Some(re) = regex {
            for (id, _) in job_watchers {
                if matched_jobs.contains(id) {
                    continue;
                }
                if let Some((_, line)) = self.jobs.find_regex_match(id, re, None).await {
                    matched_jobs.insert(id.clone());
                    *last_match = Some((id.clone(), line.clone()));
                    if !spec.wait_all {
                        return Some(
                            self.build_result(
                                "pattern",
                                false,
                                false,
                                Some(id.clone()),
                                Some(line),
                                start,
                                spec,
                                vec![],
                            )
                            .await,
                        );
                    }
                }
            }
        }

        let mut done_jobs = Vec::new();
        let mut jobs_resolved = 0usize;
        for (id, rx) in job_watchers {
            let done = rx.borrow().done;
            if done {
                done_jobs.push(id.clone());
            }
            if done || matched_jobs.contains(id) {
                jobs_resolved += 1;
            }
        }

        let mut done_agents = Vec::new();
        for id in &spec.agent_ids {
            if self.subagents.is_done(id).await {
                done_agents.push(id.clone());
            }
        }

        let mut done_mcp = Vec::new();
        for id in &spec.mcp_ids {
            if self.mcp.is_task_done(id).await {
                done_mcp.push(id.clone());
            }
        }

        if !spec.wait_all {
            if let Some(jid) = done_jobs.into_iter().next() {
                return Some(
                    self.build_result(
                        "exited",
                        false,
                        false,
                        Some(jid),
                        None,
                        start,
                        spec,
                        vec![],
                    )
                    .await,
                );
            }
            if !done_agents.is_empty() {
                return Some(
                    self.build_result("agent_done", false, false, None, None, start, spec, vec![])
                        .await,
                );
            }
            if !done_mcp.is_empty() {
                return Some(
                    self.build_result("mcp_done", false, false, None, None, start, spec, vec![])
                        .await,
                );
            }
            return None;
        }

        // `wait_all == true`: wake once EVERY watched job, subagent, AND async MCP task is satisfied!
        if jobs_resolved == job_watchers.len()
            && done_agents.len() == spec.agent_ids.len()
            && done_mcp.len() == spec.mcp_ids.len()
        {
            let (trigger, mid, mline) = if regex.is_some()
                && matched_jobs.len() == job_watchers.len()
                && spec.agent_ids.is_empty()
                && spec.mcp_ids.is_empty()
            {
                let (j, l) = last_match
                    .clone()
                    .unwrap_or_else(|| (spec.job_ids[0].clone(), String::new()));
                ("pattern_all", Some(j), (!l.is_empty()).then_some(l))
            } else if spec.agent_ids.is_empty() && spec.mcp_ids.is_empty() {
                ("all_exited", done_jobs.into_iter().next(), None)
            } else if job_watchers.is_empty() && spec.mcp_ids.is_empty() {
                ("all_completed", None, None)
            } else if job_watchers.is_empty() && spec.agent_ids.is_empty() {
                ("all_mcp_done", None, None)
            } else {
                (
                    "all_satisfied",
                    last_match.as_ref().map(|(j, _)| j.clone()),
                    last_match.as_ref().map(|(_, l)| l.clone()),
                )
            };
            return Some(
                self.build_result(trigger, false, false, mid, mline, start, spec, vec![])
                    .await,
            );
        }

        None
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_result(
        &self,
        triggered_by: &str,
        timed_out: bool,
        cancelled: bool,
        matched_job: Option<String>,
        matched_line: Option<String>,
        start: Instant,
        spec: &WaitSpec,
        steering_messages: Vec<String>,
    ) -> WakeResult {
        // Atomically snapshot AND mark completed targets as notified under each entry's mutex ONLY
        // when `!cancelled` (cancelled yields are not delivered to model context, so newly finished
        // background tasks must still surface on the next turn via `[seffle:bg_done]`).
        let mark = !cancelled;
        let jobs = self.jobs.snapshot_many_opts(&spec.job_ids, 40, mark).await;
        let agents = self
            .subagents
            .snapshot_many_opts(&spec.agent_ids, mark)
            .await;
        let mcp_tasks = self
            .mcp
            .snapshot_many_tasks_opts(&spec.mcp_ids, mark)
            .await;
        WakeResult {
            triggered_by: triggered_by.to_string(),
            timed_out,
            cancelled,
            matched_job,
            matched_line,
            elapsed_ms: start.elapsed().as_millis() as u64,
            jobs,
            agents,
            mcp_tasks,
            steering_messages,
        }
    }

    /// Unified HostBridge dispatcher for `wait.*`, `jobs.wait`/`yield_until`, and `agents.wait`/`yield_until`.
    pub async fn dispatch_bridge(
        &self,
        method: &str,
        params: &Value,
        cancel_rx: Option<watch::Receiver<bool>>,
    ) -> Result<Value> {
        let is_yield = matches!(
            method,
            "wait.yield_until" | "jobs.yield_until" | "agents.yield_until"
        );
        let default_wait_all = matches!(method, "agents.wait" | "agents.yield_until");
        let default_timeout = if is_yield {
            300_000
        } else if matches!(method, "agents.wait") {
            120_000
        } else {
            30_000
        };

        let spec = WaitSpec {
            job_ids: parse_id_list(params.get("job_ids").or_else(|| params.get("jobs"))),
            agent_ids: parse_id_list(params.get("agent_ids").or_else(|| params.get("agents"))),
            mcp_ids: parse_id_list(params.get("mcp_ids").or_else(|| params.get("mcp"))),
            until_regex: params
                .get("until_regex")
                .or_else(|| params.get("until"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(ToString::to_string),
            wait_all: params
                .get("wait_all")
                .and_then(|v| v.as_bool())
                .unwrap_or(default_wait_all),
            timeout_ms: params
                .get("timeout_ms")
                .and_then(|v| v.as_u64())
                .unwrap_or(default_timeout),
        };

        if is_yield {
            let merged = self.stage_yield(spec).await?;
            Ok(json!({
                "staged": true,
                "job_ids": merged.job_ids,
                "agent_ids": merged.agent_ids,
                "mcp_ids": merged.mcp_ids,
                "wait_all": merged.wait_all,
                "timeout_ms": merged.timeout_ms,
                "note": "Turn will yield after this cell and wake automatically on job/agent/mcp/timer/user-steer."
            }))
        } else {
            let res = self.wait(&spec, cancel_rx, false).await?;
            Ok(serde_json::to_value(res)?)
        }
    }
}

fn dedup_in_place(items: &mut Vec<String>) {
    let mut seen = HashSet::new();
    items.retain(|x| seen.insert(x.clone()));
}

fn parse_id_list(v: Option<&Value>) -> Vec<String> {
    if let Some(arr) = v.and_then(|x| x.as_array()) {
        return arr
            .iter()
            .filter_map(|item| item.as_str().map(ToString::to_string))
            .collect();
    }
    if let Some(s) = v.and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
        return vec![s.to_string()];
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SeffleConfig;
    use crate::llm::{ModelClient, ModelRequest, ModelStreamEvent, ModelTurnOutput};
    use crate::mcp::McpManager;
    use async_trait::async_trait;
    use std::sync::Arc;

    struct DummyModel;
    #[async_trait]
    impl ModelClient for DummyModel {
        async fn complete(
            &self,
            _req: ModelRequest,
            _stream_tx: Option<tokio::sync::mpsc::UnboundedSender<ModelStreamEvent>>,
        ) -> Result<ModelTurnOutput> {
            anyhow::bail!("unused")
        }
    }

    #[tokio::test]
    async fn stage_yield_validates_regex_dedups_ids_and_combines_patterns() {
        let dir = tempfile::tempdir().unwrap();
        let jobs = JobSupervisor::new(dir.path().to_path_buf());
        let ws = crate::workspace::WorkspaceFs::new(
            dir.path().to_path_buf(),
            Arc::new(crate::workspace::AllowAllPolicy),
        );
        let parent_ctx = Arc::new(tokio::sync::Mutex::new(
            crate::context::ContextManager::new(100_000, 0.75, 0.90),
        ));
        let mcp = McpManager::default();
        let subagents = SubagentSupervisor::new(
            "sess_test".to_string(),
            SeffleConfig::default(),
            Arc::new(DummyModel),
            mcp.clone(),
            ws,
            parent_ctx,
            String::new(),
            String::new(),
            0,
        );
        let steer = SteerQueue::new();
        let j1 = jobs.spawn("echo one".to_string(), None).await.unwrap().id;
        let j2 = jobs.spawn("echo two".to_string(), None).await.unwrap().id;
        let mux = WakeMux::new(jobs.clone(), subagents, mcp, steer);

        // Invalid regex must be rejected upfront during staging (recoverable cell error).
        let bad = mux
            .stage_yield(WaitSpec {
                job_ids: vec![j1.clone()],
                until_regex: Some("[unclosed".into()),
                ..Default::default()
            })
            .await;
        assert!(bad.is_err());

        // Deduplication + distinct pattern combination when staging two yields in one cell.
        let s1 = mux
            .stage_yield(WaitSpec {
                job_ids: vec![j1.clone(), j1.clone()],
                until_regex: Some("READY".into()),
                timeout_ms: 10_000,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(s1.job_ids, vec![j1.clone()]);

        let s2 = mux
            .stage_yield(WaitSpec {
                job_ids: vec![j1.clone(), j2.clone()],
                until_regex: Some("DONE".into()),
                timeout_ms: 20_000,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(s2.job_ids, vec![j1, j2]);
        assert_eq!(s2.until_regex.as_deref(), Some("(?:READY)|(?:DONE)"));
        assert_eq!(s2.timeout_ms, 10_000);
        jobs.kill_all().await;
    }
}
