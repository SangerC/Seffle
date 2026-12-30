use crate::config::ReplMode;
use crate::repl::{EvalOutput, HostBridge, ReplBackend};
use crate::workspace::DetectedEnv;
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::{oneshot, watch};
use tokio::time::{Duration, Instant};

const MAX_BASH_CAPTURE_BYTES: usize = 512 * 1024;

/// Persistent Bash REPL mode with **full HostBridge parity**:
/// exposes `seffle_call`, `apply_patch`, `ctx_stats`, `ctx_checkpoint`, `ctx_rewind`,
/// `ctx_compact`, `job_spawn`, `job_wait`, `job_yield`, `agent_spawn`, `agent_wait`,
/// `mcp_list`, and `mcp_call` over an authenticated per-eval loopback bridge!
pub struct BashRepl {
    cwd: PathBuf,
    trust_repo_env: bool,
    sandbox_mode: crate::sandbox::SandboxMode,
    /// Host-owned read-only output/script directory (`$SEFFLE_OUT`). NEVER writable by the confined
    /// shell so the worker cannot plant symlinks that the unconfined host follows!
    out_dir: PathBuf,
    /// Worker-writable private scratch directory (`$TMPDIR`), strictly separate from `out_dir`.
    scratch_dir: PathBuf,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_cell: usize,
}

impl BashRepl {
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
        let out_dir = crate::sandbox::make_private_scratch_dir("seffle-bash-out")?;
        let scratch_dir = crate::sandbox::make_private_scratch_dir("seffle-bash-tmp")?;
        let (child, stdin, stdout) =
            spawn_bash(cwd, &out_dir, &scratch_dir, trust_repo_env, sandbox_mode).await?;
        Ok(Self {
            cwd: cwd.to_path_buf(),
            trust_repo_env,
            sandbox_mode,
            out_dir,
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
        let _ = crate::sandbox::ensure_private_dir(&self.out_dir);
        let _ = crate::sandbox::ensure_private_dir(&self.scratch_dir);
        let (child, stdin, stdout) = spawn_bash(
            &self.cwd,
            &self.out_dir,
            &self.scratch_dir,
            self.trust_repo_env,
            self.sandbox_mode,
        )
        .await?;
        self.child = child;
        self.stdin = stdin;
        self.stdout = stdout;
        Ok(())
    }
}

async fn spawn_bash(
    cwd: &Path,
    out_dir: &Path,
    scratch_dir: &Path,
    trust_repo_env: bool,
    sandbox_mode: crate::sandbox::SandboxMode,
) -> Result<(Child, ChildStdin, BufReader<ChildStdout>)> {
    let detected_env = DetectedEnv::detect_opts(cwd, trust_repo_env);
    let self_bin = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "seffle".to_string());

    // Only `scratch_dir` (`$TMPDIR`) is writable by the worker; `out_dir` (`$SEFFLE_OUT`) stays
    // host-owned and read-only under `--sandbox` so symlink escapes are impossible!
    let (mut cmd, _sb_guard) = crate::sandbox::confined_command(
        "bash",
        ["--norc", "--noprofile"],
        cwd,
        Some(scratch_dir),
        &[],
        sandbox_mode,
    )?;
    for key in crate::config::SCRUBBED_CHILD_ENV_KEYS {
        cmd.env_remove(key);
    }
    cmd.current_dir(cwd)
        .envs(detected_env.env_overrides())
        .env("SEFFLE_OUT", out_dir)
        .env("SEFFLE_BIN", &self_bin)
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
        .context("failed to spawn persistent `bash` REPL process")?;
    let mut stdin = child.stdin.take().context("bash missing stdin")?;
    let stdout = BufReader::new(child.stdout.take().context("bash missing stdout")?);

    // Pre-define clean Bash helper functions bridged directly to Rust's HostBridge via `seffle _bridge-call`.
    let preamble = r#"
seffle_call() { local p="${2:-}"; [ -z "$p" ] && p='{}'; "$SEFFLE_BIN" _bridge-call "$1" "$p"; }
apply_patch() {
  local p; if [ $# -gt 0 ]; then p="$1"; else p="$(cat)"; fi
  "$SEFFLE_BIN" _bridge-call fs.apply_patch --patch-stdin <<< "$p"
}
ctx_stats() { seffle_call ctx.stats '{}'; }
ctx_checkpoint() { "$SEFFLE_BIN" _bridge-call ctx.checkpoint --arg name="$1"; }
ctx_rewind() { "$SEFFLE_BIN" _bridge-call ctx.rewind --arg target="$1" --arg summary="$2"; }
ctx_compact() { "$SEFFLE_BIN" _bridge-call ctx.compact --arg summary="$1"; }
job_spawn() { "$SEFFLE_BIN" _bridge-call jobs.spawn --arg command="$*"; }
job_wait() { "$SEFFLE_BIN" _bridge-call jobs.wait --arg job_id="$1" --arg until_regex="${2:-}"; }
job_yield() { "$SEFFLE_BIN" _bridge-call jobs.yield_until --arg job_id="$1" --arg until_regex="${2:-}"; }
agent_spawn() { "$SEFFLE_BIN" _bridge-call agents.spawn --arg task="$*"; }
agent_fork() { "$SEFFLE_BIN" _bridge-call agents.spawn --arg task="$*" --arg inherit_prefix=true; }
agent_wait() { "$SEFFLE_BIN" _bridge-call agents.wait --arg agent_id="$1"; }
agent_yield() { "$SEFFLE_BIN" _bridge-call agents.yield_until --arg agent_id="$1"; }
wait_any() { local p="${1:-}"; [ -z "$p" ] && p='{}'; seffle_call wait.wait "$p"; }
yield_any() { local p="${1:-}"; [ -z "$p" ] && p='{}'; seffle_call wait.yield_until "$p"; }
mcp_servers() { seffle_call mcp.servers '{}'; }
mcp_list() { "$SEFFLE_BIN" _bridge-call mcp.list --arg server="${1:-}" --arg query="${2:-}"; }
mcp_help() { "$SEFFLE_BIN" _bridge-call mcp.help --arg server="${1:-}" --arg tool="${2:-}" --arg query="${3:-}"; }
mcp_call() { local a="${3:-}"; [ -z "$a" ] && a='{}'; "$SEFFLE_BIN" _bridge-call mcp.call --arg server="${1:-}" --arg tool="${2:-}" --arg arguments="$a"; }
mcp_spawn() { local a="${3:-}"; [ -z "$a" ] && a='{}'; "$SEFFLE_BIN" _bridge-call mcp.spawn --arg server="${1:-}" --arg tool="${2:-}" --arg arguments="$a"; }
mcp_result() { "$SEFFLE_BIN" _bridge-call mcp.result --arg id="${1:-}"; }
mcp_cancel() { "$SEFFLE_BIN" _bridge-call mcp.cancel --arg id="${1:-}"; }
mcp_tasks() { seffle_call mcp.tasks '{}'; }
"#;
    stdin.write_all(preamble.as_bytes()).await?;
    stdin.flush().await?;

    Ok((child, stdin, stdout))
}

fn bash_bridge_timeout(method: &str, params: &Value) -> Duration {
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

/// Start an authenticated ephemeral loopback TCP listener bridging Bash `seffle _bridge-call`
/// invocations directly into Rust's `HostBridge` for the duration of this cell!
/// Uses `watch::channel(usize)` (zero lost wakeups!) to pause `BashRepl::eval`'s cell deadline
/// during active bridge calls, enforces per-call timeouts, and aborts all handlers on `stop_tx`.
async fn start_eval_bridge(
    bridge: Arc<dyn HostBridge>,
) -> Result<(String, String, watch::Receiver<usize>, oneshot::Sender<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?.to_string();
    let token = format!("b_{}", uuid::Uuid::new_v4().simple());
    let token_c = token.clone();
    let (active_tx, active_rx) = watch::channel(0usize);
    let active_tx = Arc::new(active_tx);
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();

    tokio::spawn(async move {
        let mut handlers = tokio::task::JoinSet::new();
        loop {
            tokio::select! {
                _ = &mut stop_rx => {
                    handlers.abort_all();
                    break;
                }
                Some(_) = handlers.join_next(), if !handlers.is_empty() => {}
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else {
                        handlers.abort_all();
                        break;
                    };
                    let b = bridge.clone();
                    let expected = token_c.clone();
                    let tx = active_tx.clone();
                    handlers.spawn(async move {
                        struct ActiveGuard(Arc<watch::Sender<usize>>);
                        impl Drop for ActiveGuard {
                            fn drop(&mut self) {
                                // Atomic inside `watch`'s lock — eliminates lost-update races!
                                self.0.send_modify(|c| *c = c.saturating_sub(1));
                            }
                        }
                        tx.send_modify(|c| *c += 1);
                        let _guard = ActiveGuard(tx);

                        let (r, mut w) = stream.into_split();
                        let mut line = String::new();
                        let mut reader = BufReader::new(r);
                        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                            return;
                        }
                        let resp = match serde_json::from_str::<Value>(line.trim()) {
                            Ok(val) => {
                                let tok = val.get("token").and_then(|v| v.as_str()).unwrap_or("");
                                if tok != expected {
                                    json!({ "error": "unauthorized bridge call" })
                                } else {
                                    let method = val.get("method").and_then(|v| v.as_str()).unwrap_or("");
                                    let params = val.get("params").cloned().unwrap_or_else(|| json!({}));
                                    let h_timeout = bash_bridge_timeout(method, &params);
                                    match tokio::time::timeout(h_timeout, b.call(method, params)).await {
                                        Ok(Ok(result)) => json!({ "result": result }),
                                        Ok(Err(e)) => json!({ "error": format!("{e:#}") }),
                                        Err(_) => json!({ "error": format!("bridge call '{method}' timed out") }),
                                    }
                                }
                            }
                            Err(e) => json!({ "error": format!("invalid bridge JSON: {e}") }),
                        };
                        let mut out = serde_json::to_string(&resp).unwrap_or_default();
                        out.push('\n');
                        let _ = w.write_all(out.as_bytes()).await;
                        let _ = w.flush().await;
                    });
                }
            }
        }
    });

    Ok((addr, token, active_rx, stop_tx))
}

#[async_trait]
impl ReplBackend for BashRepl {
    fn mode(&self) -> ReplMode {
        ReplMode::Bash
    }

    async fn eval(
        &mut self,
        code: &str,
        timeout_ms: u64,
        bridge: Arc<dyn HostBridge>,
    ) -> Result<EvalOutput> {
        let cell_index = self.next_cell;
        self.next_cell += 1;

        let (bridge_addr, bridge_token, mut bridge_rx, stop_bridge) =
            start_eval_bridge(bridge).await?;

        let marker = format!("__SEFFLE_END_{}__", uuid::Uuid::new_v4().simple());
        // Write the cell to a session-private (0700) temporary script and `source` it so unclosed
        // quotes, broken heredocs, or stray `}` produce a clean syntax error without hanging!
        let cell_script = self.out_dir.join(format!(
            "cell_{}_{}.sh",
            cell_index,
            uuid::Uuid::new_v4().simple()
        ));
        crate::sandbox::write_file_nofollow(&cell_script, code.as_bytes())
            .with_context(|| format!("failed to write bash cell script {}", cell_script.display()))?;
        let script_q = cell_script.display().to_string().replace('\'', "'\\''");
        let persistent_payload = format!(
            "export SEFFLE_BRIDGE_ADDR='{bridge_addr}' SEFFLE_BRIDGE_TOKEN='{bridge_token}'\nsource '{script_q}' </dev/null 2>&1\n__seffle_rc=$?\nprintf '\\n{marker}:%d\\n' \"$__seffle_rc\"\n"
        );

        if let Err(e) = self.stdin.write_all(persistent_payload.as_bytes()).await {
            let _ = stop_bridge.send(());
            let _ = self.respawn().await;
            return Ok(EvalOutput {
                cell_index,
                stdout: String::new(),
                stderr: String::new(),
                value: None,
                error: Some(format!("bash write error: {e}")),
                duration_ms: 0,
                timed_out: false,
                state_lost: true,
            });
        }
        let _ = self.stdin.flush().await;

        let start = Instant::now();
        let mut remaining_budget = Duration::from_millis(timeout_ms);
        let mut collected = String::new();
        // Cancel-safe buffer: NEVER clear `raw_line` until `read_until` completes a full line!
        let mut raw_line = Vec::<u8>::with_capacity(512);
        let exit_code: i32;

        loop {
            let in_bridge = *bridge_rx.borrow_and_update() > 0;
            if !in_bridge && remaining_budget.is_zero() {
                let _ = stop_bridge.send(());
                let _ = self.respawn().await;
                return Ok(EvalOutput {
                    cell_index,
                    stdout: collected,
                    stderr: String::new(),
                    value: None,
                    error: None,
                    duration_ms: start.elapsed().as_millis() as u64,
                    timed_out: true,
                    state_lost: true,
                });
            }

            let tick_started = Instant::now();
            enum BashEv {
                Line(std::io::Result<usize>),
                BridgeStateChanged,
                TimedOut,
            }
            let ev = if in_bridge {
                tokio::select! {
                    r = self.stdout.read_until(b'\n', &mut raw_line) => BashEv::Line(r),
                    changed = bridge_rx.changed() => {
                        if changed.is_err() {
                            // Bridge stopped; re-evaluate with timeout active.
                        }
                        BashEv::BridgeStateChanged
                    }
                }
            } else {
                tokio::select! {
                    r = self.stdout.read_until(b'\n', &mut raw_line) => BashEv::Line(r),
                    Ok(()) = bridge_rx.changed() => BashEv::BridgeStateChanged,
                    _ = tokio::time::sleep(remaining_budget) => BashEv::TimedOut,
                }
            };
            if !in_bridge {
                remaining_budget = remaining_budget.saturating_sub(tick_started.elapsed());
            }

            match ev {
                BashEv::BridgeStateChanged => continue,
                BashEv::TimedOut => {
                    let _ = stop_bridge.send(());
                    let _ = self.respawn().await;
                    return Ok(EvalOutput {
                        cell_index,
                        stdout: collected,
                        stderr: String::new(),
                        value: None,
                        error: None,
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: true,
                        state_lost: true,
                    });
                }
                BashEv::Line(Err(e)) => {
                    let _ = stop_bridge.send(());
                    let _ = self.respawn().await;
                    return Ok(EvalOutput {
                        cell_index,
                        stdout: collected,
                        stderr: String::new(),
                        value: None,
                        error: Some(format!("bash REPL read error: {e}")),
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: false,
                        state_lost: true,
                    });
                }
                BashEv::Line(Ok(0)) => {
                    let _ = stop_bridge.send(());
                    let _ = self.respawn().await;
                    return Ok(EvalOutput {
                        cell_index,
                        stdout: collected,
                        stderr: String::new(),
                        value: None,
                        error: Some("bash shell exited during cell execution".into()),
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: false,
                        state_lost: true,
                    });
                }
                BashEv::Line(Ok(_)) => {
                    let line = String::from_utf8_lossy(&raw_line);
                    let matched_rc = line
                        .trim()
                        .strip_prefix(&format!("{marker}:"))
                        .map(|rest| rest.trim().parse().unwrap_or(0));
                    if let Some(rc) = matched_rc {
                        raw_line.clear();
                        exit_code = rc;
                        break;
                    }
                    if collected.len() < MAX_BASH_CAPTURE_BYTES {
                        collected.push_str(&line);
                    }
                    raw_line.clear();
                }
            }
        }

        let _ = stop_bridge.send(());
        let _ = std::fs::remove_file(&cell_script);
        let _ = crate::sandbox::write_file_nofollow(
            &self.out_dir.join(format!("{cell_index}.txt")),
            collected.as_bytes(),
        );
        let error = if exit_code != 0 {
            Some(format!("exit code {exit_code}"))
        } else {
            None
        };

        Ok(EvalOutput {
            cell_index,
            stdout: collected,
            stderr: String::new(),
            value: None,
            error,
            duration_ms: start.elapsed().as_millis() as u64,
            timed_out: false,
            state_lost: false,
        })
    }

    async fn memory_manifest(&mut self, _keep_vars: &[String]) -> Result<String> {
        Ok(format!(
            "- persistent bash shell alive\n- saved cell outputs in $SEFFLE_OUT ({}) [0..{}]",
            self.out_dir.display(),
            self.next_cell.saturating_sub(1)
        ))
    }

    async fn reset(&mut self) -> Result<()> {
        self.respawn().await
    }

    async fn shutdown(&mut self) {
        let pid = self.child.id();
        crate::jobs::terminate_process_tree(pid, &mut self.child).await;
    }
}

impl Drop for BashRepl {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        let _ = std::fs::remove_dir_all(&self.out_dir);
        let _ = std::fs::remove_dir_all(&self.scratch_dir);
    }
}
