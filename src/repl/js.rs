use crate::config::ReplMode;
use crate::repl::{EvalOutput, HostBridge, ReplBackend, VarRestoreReport};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::time::{Duration, Instant};

const JS_WORKER_SCRIPT: &str = include_str!("js_worker.mjs");

pub struct JsRepl {
    cwd: PathBuf,
    trust_repo_env: bool,
    sandbox_mode: crate::sandbox::SandboxMode,
    scratch_dir: Option<PathBuf>,
    child: Child,
    stdin: ChildStdin,
    stdout: tokio::io::Lines<BufReader<ChildStdout>>,
    next_cell: usize,
}

impl JsRepl {
    pub async fn spawn(cwd: &Path) -> Result<Self> {
        Self::spawn_with_opts(cwd, false, crate::sandbox::SandboxMode::DangerFullAccess).await
    }

    pub async fn spawn_with_trust(cwd: &Path, trust_repo_env: bool) -> Result<Self> {
        Self::spawn_with_opts(
            cwd,
            trust_repo_env,
            crate::sandbox::SandboxMode::DangerFullAccess,
        )
        .await
    }

    pub async fn spawn_with_opts(
        cwd: &Path,
        trust_repo_env: bool,
        sandbox_mode: crate::sandbox::SandboxMode,
    ) -> Result<Self> {
        let scratch_dir = if sandbox_mode.is_confined() {
            Some(crate::sandbox::make_private_scratch_dir("seffle-js")?)
        } else {
            None
        };
        let (child, stdin, stdout) =
            spawn_js_worker(cwd, trust_repo_env, sandbox_mode, scratch_dir.as_deref()).await?;
        Ok(Self {
            cwd: cwd.to_path_buf(),
            trust_repo_env,
            sandbox_mode,
            scratch_dir,
            child,
            stdin,
            stdout,
            next_cell: 0,
        })
    }

    async fn respawn(&mut self) -> Result<()> {
        let pid = self.child.id();
        crate::jobs::terminate_process_tree(pid, &mut self.child).await;
        if let Some(dir) = &self.scratch_dir {
            let _ = crate::sandbox::ensure_private_dir(dir);
        }
        let (child, stdin, stdout) = spawn_js_worker(
            &self.cwd,
            self.trust_repo_env,
            self.sandbox_mode,
            self.scratch_dir.as_deref(),
        )
        .await?;
        self.child = child;
        self.stdin = stdin;
        self.stdout = stdout;
        Ok(())
    }

    async fn send_json(&mut self, val: &Value) -> Result<()> {
        let mut line = serde_json::to_string(val)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }
}

async fn spawn_js_worker(
    cwd: &Path,
    trust_repo_env: bool,
    sandbox_mode: crate::sandbox::SandboxMode,
    scratch_dir: Option<&Path>,
) -> Result<(Child, ChildStdin, tokio::io::Lines<BufReader<ChildStdout>>)> {
    let detected = crate::workspace::DetectedEnv::detect_opts(cwd, trust_repo_env);
    let (mut cmd, _sb_guard) = crate::sandbox::confined_command(
        "node",
        ["--input-type=module", "-e", JS_WORKER_SCRIPT],
        cwd,
        scratch_dir,
        &[],
        sandbox_mode,
    )?;
    for key in crate::config::SCRUBBED_CHILD_ENV_KEYS {
        cmd.env_remove(key);
    }
    cmd.current_dir(cwd)
        .envs(detected.env_overrides())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .context("failed to launch `node` for JS REPL mode (is Node.js on PATH?)")?;
    let stdin = child.stdin.take().context("node worker missing stdin")?;
    let mut stdout =
        BufReader::new(child.stdout.take().context("node worker missing stdout")?).lines();

    let ready_line = tokio::time::timeout(Duration::from_secs(10), stdout.next_line())
        .await
        .context("timed out waiting for JS REPL worker ready frame")??
        .ok_or_else(|| anyhow::anyhow!("JS REPL worker exited before ready frame"))?;
    let val: Value = serde_json::from_str(ready_line.trim())?;
    if val.get("type").and_then(|v| v.as_str()) != Some("ready") {
        bail!("unexpected JS REPL ready frame: {ready_line}");
    }
    Ok((child, stdin, stdout))
}

fn host_call_timeout(method: &str, params: &Value) -> Duration {
    if matches!(method, "jobs.wait" | "jobs.run" | "agents.wait" | "wait.wait") {
        let default_ms = if method == "agents.wait" {
            120_000
        } else {
            60_000
        };
        let wait_ms = params
            .get("timeout_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(default_ms);
        return Duration::from_millis(wait_ms.saturating_add(15_000));
    }
    Duration::from_secs(45)
}

#[async_trait]
impl ReplBackend for JsRepl {
    fn mode(&self) -> ReplMode {
        ReplMode::Js
    }

    async fn eval(
        &mut self,
        code: &str,
        timeout_ms: u64,
        bridge: Arc<dyn HostBridge>,
    ) -> Result<EvalOutput> {
        let cell_index = self.next_cell;
        self.next_cell += 1;

        if let Err(e) = self
            .send_json(&json!({
                "type": "eval",
                "cell_index": cell_index,
                "code": code,
            }))
            .await
        {
            let _ = self.respawn().await;
            return Ok(EvalOutput {
                cell_index,
                stdout: String::new(),
                stderr: String::new(),
                value: None,
                error: Some(format!("failed to send code to JS worker: {e}")),
                duration_ms: 0,
                timed_out: false,
                state_lost: true,
            });
        }

        // Concurrent host-call dispatcher using cancel-safe `Lines::next_line()` + direct
        // `JoinSet::join_next()` polling (panic-safe and zero lost NDJSON bytes!).
        let mut host_tasks: tokio::task::JoinSet<(Value, Value)> = tokio::task::JoinSet::new();

        let start = Instant::now();
        let mut remaining_budget = Duration::from_millis(timeout_ms);

        loop {
            let has_in_flight = !host_tasks.is_empty();
            if !has_in_flight && remaining_budget.is_zero() {
                host_tasks.abort_all();
                let _ = self.respawn().await;
                return Ok(EvalOutput {
                    cell_index,
                    stdout: String::new(),
                    stderr: String::new(),
                    value: None,
                    error: None,
                    duration_ms: start.elapsed().as_millis() as u64,
                    timed_out: true,
                    state_lost: true,
                });
            }

            let tick_started = Instant::now();
            enum LoopEvent {
                Stdout(std::io::Result<Option<String>>),
                HostDone(Result<(Value, Value), tokio::task::JoinError>),
                TimedOut,
            }

            let ev = if has_in_flight {
                tokio::select! {
                    r = self.stdout.next_line() => LoopEvent::Stdout(r),
                    Some(res) = host_tasks.join_next() => LoopEvent::HostDone(res),
                }
            } else {
                tokio::select! {
                    r = self.stdout.next_line() => LoopEvent::Stdout(r),
                    _ = tokio::time::sleep(remaining_budget) => LoopEvent::TimedOut,
                }
            };

            if !has_in_flight {
                remaining_budget = remaining_budget.saturating_sub(tick_started.elapsed());
            }

            match ev {
                LoopEvent::HostDone(Ok((_id, resp))) => {
                    if let Err(e) = self.send_json(&resp).await {
                        host_tasks.abort_all();
                        let _ = self.respawn().await;
                        return Ok(EvalOutput {
                            cell_index,
                            stdout: String::new(),
                            stderr: String::new(),
                            value: None,
                            error: Some(format!("JS REPL host response write error: {e}")),
                            duration_ms: start.elapsed().as_millis() as u64,
                            timed_out: false,
                            state_lost: true,
                        });
                    }
                    continue;
                }
                LoopEvent::HostDone(Err(_panic)) => continue,
                LoopEvent::TimedOut => {
                    host_tasks.abort_all();
                    let _ = self.respawn().await;
                    return Ok(EvalOutput {
                        cell_index,
                        stdout: String::new(),
                        stderr: String::new(),
                        value: None,
                        error: None,
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: true,
                        state_lost: true,
                    });
                }
                LoopEvent::Stdout(Err(e)) => {
                    host_tasks.abort_all();
                    let _ = self.respawn().await;
                    return Ok(EvalOutput {
                        cell_index,
                        stdout: String::new(),
                        stderr: String::new(),
                        value: None,
                        error: Some(format!("JS REPL read error: {e}")),
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: false,
                        state_lost: true,
                    });
                }
                LoopEvent::Stdout(Ok(None)) => {
                    host_tasks.abort_all();
                    let _ = self.respawn().await;
                    return Ok(EvalOutput {
                        cell_index,
                        stdout: String::new(),
                        stderr: String::new(),
                        value: None,
                        error: Some("JS REPL worker exited unexpectedly".into()),
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: false,
                        state_lost: true,
                    });
                }
                LoopEvent::Stdout(Ok(Some(line))) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let msg: Value = match serde_json::from_str(trimmed) {
                        Ok(v) => v,
                        Err(e) => {
                            host_tasks.abort_all();
                            let _ = self.respawn().await;
                            return Ok(EvalOutput {
                                cell_index,
                                stdout: String::new(),
                                stderr: String::new(),
                                value: None,
                                error: Some(format!("JS REPL protocol desync ({e}): {trimmed}")),
                                duration_ms: start.elapsed().as_millis() as u64,
                                timed_out: false,
                                state_lost: true,
                            });
                        }
                    };
                    match msg.get("type").and_then(|v| v.as_str()) {
                        Some("host_call") => {
                            let id = msg.get("id").cloned().unwrap_or(Value::Null);
                            let method = msg
                                .get("method")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default()
                                .to_string();
                            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
                            let h_timeout = host_call_timeout(&method, &params);
                            let b = bridge.clone();
                            host_tasks.spawn(async move {
                                let resp = match tokio::time::timeout(
                                    h_timeout,
                                    b.call(&method, params),
                                )
                                .await
                                {
                                    Ok(Ok(result)) => {
                                        json!({ "type": "host_response", "id": id, "result": result })
                                    }
                                    Ok(Err(e)) => {
                                        json!({ "type": "host_response", "id": id, "error": format!("{e:#}") })
                                    }
                                    Err(_) => {
                                        json!({ "type": "host_response", "id": id, "error": format!("host call '{method}' timed out") })
                                    }
                                };
                                (id, resp)
                            });
                        }
                        Some("eval_result") => {
                            host_tasks.abort_all();
                            let mut res: EvalOutput = serde_json::from_value(
                                msg.get("result").cloned().unwrap_or(Value::Null),
                            )?;
                            if res.cell_index != cell_index {
                                bail!(
                                    "JS worker returned mismatched cell_index {} (expected {cell_index})",
                                    res.cell_index
                                );
                            }
                            res.duration_ms = start.elapsed().as_millis() as u64;
                            return Ok(res);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    async fn memory_manifest(&mut self, keep_vars: &[String]) -> Result<String> {
        self.send_json(&json!({ "type": "memory_manifest", "keep_vars": keep_vars }))
            .await?;
        let line = tokio::time::timeout(Duration::from_secs(5), self.stdout.next_line())
            .await??
            .ok_or_else(|| anyhow::anyhow!("JS worker closed while fetching memory_manifest"))?;
        let msg: Value = serde_json::from_str(line.trim())?;
        Ok(msg
            .get("manifest")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string())
    }

    async fn restore_vars(
        &mut self,
        vars: &serde_json::Map<String, Value>,
    ) -> Result<VarRestoreReport> {
        self.send_json(&json!({ "type": "restore_vars", "vars": vars }))
            .await?;
        let line = tokio::time::timeout(Duration::from_secs(5), self.stdout.next_line())
            .await??
            .ok_or_else(|| anyhow::anyhow!("JS worker closed while restoring vars"))?;
        let msg: Value = serde_json::from_str(line.trim())?;
        let restored = msg
            .get("restored")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let skipped = msg
            .get("skipped")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default();
        Ok(VarRestoreReport { restored, skipped })
    }

    async fn reset(&mut self) -> Result<()> {
        self.respawn().await
    }

    async fn shutdown(&mut self) {
        let pid = self.child.id();
        crate::jobs::terminate_process_tree(pid, &mut self.child).await;
    }
}

impl Drop for JsRepl {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        if let Some(dir) = &self.scratch_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
