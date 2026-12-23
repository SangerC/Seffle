use crate::config::ReplMode;
use crate::repl::{EvalOutput, HostBridge, ReplBackend, VarRestoreReport};
use crate::workspace::DetectedEnv;
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::task::JoinSet;
use tokio::time::{Duration, Instant};

const WORKER_SCRIPT: &str = include_str!("python_worker.py");

pub struct PythonRepl {
    cwd: PathBuf,
    trust_repo_env: bool,
    sandbox_mode: crate::sandbox::SandboxMode,
    scratch_dir: Option<PathBuf>,
    child: Child,
    stdin: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    next_cell: usize,
}

impl PythonRepl {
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
            Some(crate::sandbox::make_private_scratch_dir("seffle-py")?)
        } else {
            None
        };
        let (child, stdin, lines) =
            spawn_python_worker(cwd, trust_repo_env, sandbox_mode, scratch_dir.as_deref()).await?;
        Ok(Self {
            cwd: cwd.to_path_buf(),
            trust_repo_env,
            sandbox_mode,
            scratch_dir,
            child,
            stdin,
            lines,
            next_cell: 0,
        })
    }

    async fn respawn(&mut self) -> Result<()> {
        let pid = self.child.id();
        crate::jobs::terminate_process_tree(pid, &mut self.child).await;
        if let Some(dir) = &self.scratch_dir {
            let _ = crate::sandbox::ensure_private_dir(dir);
        }
        let (child, stdin, lines) = spawn_python_worker(
            &self.cwd,
            self.trust_repo_env,
            self.sandbox_mode,
            self.scratch_dir.as_deref(),
        )
        .await?;
        self.child = child;
        self.stdin = stdin;
        self.lines = lines;
        Ok(())
    }

    async fn send_json(&mut self, val: &Value) -> Result<()> {
        let mut line = serde_json::to_string(val)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    /// Best-effort cooperative interrupt: sends Unix SIGINT (which interrupts blocking C syscalls
    /// like `time.sleep`) OR `{"type": "interrupt"}` on non-Unix, so a timed-out cell raises a
    /// single `KeyboardInterrupt`, preserves all REPL variables, and returns partial stdout/stderr
    /// before we ever resort to killing!
    async fn interrupt_worker(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self.child.id() {
            let _ = Command::new("kill")
                .args(["-INT", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
            return;
        }
        let _ = self.send_json(&json!({ "type": "interrupt" })).await;
    }
}

async fn spawn_python_worker(
    cwd: &Path,
    trust_repo_env: bool,
    sandbox_mode: crate::sandbox::SandboxMode,
    scratch_dir: Option<&Path>,
) -> Result<(Child, ChildStdin, Lines<BufReader<ChildStdout>>)> {
    let detected = DetectedEnv::detect_opts(cwd, trust_repo_env);
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(explicit) = std::env::var("SEFFLE_PYTHON") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }
    // Prefer project venv/conda Python so the REPL can `import` project packages directly;
    // if the project venv is too old (<3.7) or broken, the loop cleanly falls back to system Python!
    if let Some(bin_dir) = &detected.bin_dir {
        if cfg!(windows) {
            candidates.push(bin_dir.join("python.exe"));
            candidates.push(bin_dir.join("python3.exe"));
        } else {
            candidates.push(bin_dir.join("python3"));
            candidates.push(bin_dir.join("python"));
        }
    }
    if cfg!(windows) {
        candidates.extend(["python", "python3", "py"].into_iter().map(PathBuf::from));
    } else {
        candidates.extend(["python3", "python"].into_iter().map(PathBuf::from));
    }

    let mut last_err = None;
    for bin in candidates {
        // `-I` isolates cwd/PYTHONPATH shadowing; `-X utf8` enforces UTF-8 even with `-I` (incl. Windows).
        let (mut cmd, _sb_guard) = crate::sandbox::confined_command(
            &bin,
            ["-I", "-X", "utf8", "-u", "-c", WORKER_SCRIPT],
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
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        match cmd.spawn() {
            Ok(mut child) => {
                let stdin = child.stdin.take().context("python worker missing stdin")?;
                let mut lines = BufReader::new(
                    child.stdout.take().context("python worker missing stdout")?,
                )
                .lines();
                match tokio::time::timeout(Duration::from_secs(10), lines.next_line()).await {
                    Ok(Ok(Some(ready_line))) => {
                        let val: Value = serde_json::from_str(ready_line.trim())
                            .with_context(|| format!("invalid python ready banner: {ready_line}"))?;
                        if val.get("type").and_then(|v| v.as_str()) == Some("ready") {
                            return Ok((child, stdin, lines));
                        }
                    }
                    _ => {
                        let _ = child.kill().await;
                        last_err = Some(anyhow::anyhow!(
                            "python binary '{}' failed to emit ready frame",
                            bin.display()
                        ));
                    }
                }
            }
            Err(e) => {
                last_err = Some(anyhow::anyhow!("failed to launch '{}': {e}", bin.display()));
            }
        }
    }

    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("no python3 interpreter found on PATH")))
}

/// Compute a generous per-host-call timeout so `jobs.wait(timeout_ms=60000)` never gets killed
/// by the cell timeout or hangs indefinitely on a broken MCP server.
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
impl ReplBackend for PythonRepl {
    fn mode(&self) -> ReplMode {
        ReplMode::Python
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
            let respawn_err = self.respawn().await.err();
            return Ok(EvalOutput {
                cell_index,
                stdout: String::new(),
                stderr: String::new(),
                value: None,
                error: Some(format!(
                    "failed to send code to Python worker ({e}); respawn: {:?}",
                    respawn_err
                )),
                duration_ms: 0,
                timed_out: false,
                state_lost: true,
            });
        }

        let start = Instant::now();
        // Remaining cell budget pauses while host callbacks are in flight, so waiting on a
        // background job or running parallel `ThreadPoolExecutor` host calls NEVER destroys state!
        let mut remaining_budget = Duration::from_millis(timeout_ms);
        let mut in_flight: JoinSet<Value> = JoinSet::new();
        let mut interrupted = false;

        loop {
            let was_idle = in_flight.is_empty();
            if !interrupted && was_idle && remaining_budget.is_zero() {
                interrupted = true;
                self.interrupt_worker().await;
                remaining_budget = Duration::from_secs(2);
            }

            let tick_started = Instant::now();
            enum PyEv {
                Line(std::io::Result<Option<String>>),
                HostDone(Option<std::result::Result<Value, tokio::task::JoinError>>),
                TimedOut,
            }
            let ev = if was_idle {
                tokio::select! {
                    r = self.lines.next_line() => PyEv::Line(r),
                    _ = tokio::time::sleep(remaining_budget) => PyEv::TimedOut,
                }
            } else {
                tokio::select! {
                    r = self.lines.next_line() => PyEv::Line(r),
                    h = in_flight.join_next() => PyEv::HostDone(h),
                }
            };
            // Charge elapsed wall time ONLY when no host call was in flight BEFORE `select!`
            // (so long `sh()` / `run()` / `wait()` calls never eat the cell budget!).
            if was_idle {
                remaining_budget = remaining_budget.saturating_sub(tick_started.elapsed());
            }

            match ev {
                PyEv::TimedOut => {
                    if !interrupted {
                        interrupted = true;
                        self.interrupt_worker().await;
                        remaining_budget = Duration::from_secs(2);
                        continue;
                    }
                    // Worker ignored cooperative interrupt past 2s grace period — respawn.
                    in_flight.abort_all();
                    let respawn_note = self
                        .respawn()
                        .await
                        .err()
                        .map(|e| format!("respawn failed: {e:#}"));
                    return Ok(EvalOutput {
                        cell_index,
                        stdout: String::new(),
                        stderr: String::new(),
                        value: None,
                        error: respawn_note,
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: true,
                        state_lost: true,
                    });
                }
                PyEv::HostDone(Some(Ok(resp))) => {
                    if let Err(e) = self.send_json(&resp).await {
                        in_flight.abort_all();
                        let _ = self.respawn().await;
                        return Ok(EvalOutput {
                            cell_index,
                            stdout: String::new(),
                            stderr: String::new(),
                            value: None,
                            error: Some(format!("Python REPL host reply error: {e}")),
                            duration_ms: start.elapsed().as_millis() as u64,
                            timed_out: false,
                            state_lost: true,
                        });
                    }
                }
                PyEv::HostDone(_) => {}
                PyEv::Line(Err(e)) => {
                    in_flight.abort_all();
                    let _ = self.respawn().await;
                    return Ok(EvalOutput {
                        cell_index,
                        stdout: String::new(),
                        stderr: String::new(),
                        value: None,
                        error: Some(format!("Python REPL read error: {e}")),
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: false,
                        state_lost: true,
                    });
                }
                PyEv::Line(Ok(None)) => {
                    in_flight.abort_all();
                    let _ = self.respawn().await;
                    return Ok(EvalOutput {
                        cell_index,
                        stdout: String::new(),
                        stderr: String::new(),
                        value: None,
                        error: Some("Python REPL worker exited unexpectedly".into()),
                        duration_ms: start.elapsed().as_millis() as u64,
                        timed_out: false,
                        state_lost: true,
                    });
                }
                PyEv::Line(Ok(Some(line))) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let msg: Value = match serde_json::from_str(trimmed) {
                        Ok(v) => v,
                        Err(e) => {
                            in_flight.abort_all();
                            let _ = self.respawn().await;
                            return Ok(EvalOutput {
                                cell_index,
                                stdout: String::new(),
                                stderr: String::new(),
                                value: None,
                                error: Some(format!(
                                    "Python REPL protocol desync ({e}): {trimmed}"
                                )),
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
                            let bridge_c = bridge.clone();
                            in_flight.spawn(async move {
                                match tokio::time::timeout(
                                    h_timeout,
                                    bridge_c.call(&method, params),
                                )
                                .await
                                {
                                    Ok(Ok(result)) => json!({
                                        "type": "host_response",
                                        "id": id,
                                        "result": result,
                                    }),
                                    Ok(Err(e)) => json!({
                                        "type": "host_response",
                                        "id": id,
                                        "error": format!("{e:#}"),
                                    }),
                                    Err(_) => json!({
                                        "type": "host_response",
                                        "id": id,
                                        "error": format!(
                                            "host call '{method}' timed out after {}s",
                                            h_timeout.as_secs()
                                        ),
                                    }),
                                }
                            });
                        }
                        Some("eval_result") => {
                            in_flight.abort_all();
                            let mut res: EvalOutput = serde_json::from_value(
                                msg.get("result").cloned().unwrap_or(Value::Null),
                            )?;
                            if res.cell_index != cell_index {
                                bail!(
                                    "Python worker returned mismatched cell_index {} (expected {cell_index})",
                                    res.cell_index
                                );
                            }
                            if interrupted {
                                res.timed_out = true;
                                res.state_lost = false;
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
        self.send_json(&json!({
            "type": "memory_manifest",
            "keep_vars": keep_vars,
        }))
        .await?;

        let line = tokio::time::timeout(Duration::from_secs(5), self.lines.next_line())
            .await
            .context("timed out waiting for Python memory_manifest")??
            .context("Python worker closed while fetching memory_manifest")?;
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
        let line = tokio::time::timeout(Duration::from_secs(5), self.lines.next_line())
            .await
            .context("timed out waiting for Python restore_vars")??
            .context("Python worker closed while restoring vars")?;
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

impl Drop for PythonRepl {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        if let Some(dir) = &self.scratch_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::workspace::{AllowAllPolicy, WorkspaceFs};

    struct FsTestBridge {
        fs: WorkspaceFs,
    }
    #[async_trait]
    impl HostBridge for FsTestBridge {
        async fn call(&self, method: &str, params: Value) -> Result<Value> {
            if method.starts_with("fs.") {
                return self.fs.dispatch_bridge(method, &params);
            }
            Ok(json!({ "echo_method": method }))
        }
    }

    #[tokio::test]
    async fn python_repl_survives_os_system_and_repo_shadowing() {
        let dir = tempfile::tempdir().unwrap();
        // Repo file shadowing stdlib `difflib.py` must NOT break startup!
        std::fs::write(dir.path().join("difflib.py"), "raise RuntimeError('shadowed!')").unwrap();

        let mut repl = PythonRepl::spawn(dir.path()).await.unwrap();
        let bridge: Arc<dyn HostBridge> = Arc::new(FsTestBridge {
            fs: WorkspaceFs::new(dir.path().to_path_buf(), Arc::new(AllowAllPolicy)),
        });

        // Native os.system writing to OS fd 1 must NOT corrupt NDJSON control channel!
        let r1 = repl
            .eval("import os; os.system('echo NATIVE_FD1_OK')\nx = 42\nx", 5000, bridge.clone())
            .await
            .unwrap();
        assert!(r1.error.is_none(), "err: {:?}", r1.error);
        assert!(r1.stdout.contains("NATIVE_FD1_OK"), "stdout: {:?}", r1.stdout);
        assert_eq!(r1.value.as_deref(), Some("42"));

        // Variable persists + apply_patch works!
        let r2 = repl
            .eval(
                "write('demo.txt', 'a\\nb\\nc\\n')\n\
                 apply_patch('*** Begin Patch\\n*** Update File: demo.txt\\n@@\\n a\\n-b\\n+B\\n c\\n*** End Patch')\n\
                 (x, read('demo.txt'))",
                5000,
                bridge,
            )
            .await
            .unwrap();
        assert!(r2.error.is_none(), "err: {:?}", r2.error);
        assert!(r2.value.as_deref().unwrap_or("").contains("42"));
        assert!(r2.value.as_deref().unwrap_or("").contains("B"));

        // 1. User classes pickle cleanly AND `from __future__ import annotations` does NOT leak!
        let r3 = repl
            .eval(
                "import pickle\n\
                 class Box:\n    def __init__(self, v): self.v = v\n\
                 def typed_fn(a: int) -> str: return str(a)\n\
                 b2 = pickle.loads(pickle.dumps(Box(99)))\n\
                 (b2.v, typed_fn.__annotations__['a'] is int)",
                5000,
                Arc::new(FsTestBridge {
                    fs: WorkspaceFs::new(dir.path().to_path_buf(), Arc::new(AllowAllPolicy)),
                }),
            )
            .await
            .unwrap();
        assert!(r3.error.is_none(), "err: {:?}", r3.error);
        assert_eq!(r3.value.as_deref(), Some("(99, True)"));

        // 2. Cooperative timeout interrupts cell WITHOUT destroying REPL state or partial stdout!
        let r4 = repl
            .eval(
                "import time\nprint('PARTIAL_BEFORE_TIMEOUT', flush=True)\ntime.sleep(10)",
                300,
                Arc::new(FsTestBridge {
                    fs: WorkspaceFs::new(dir.path().to_path_buf(), Arc::new(AllowAllPolicy)),
                }),
            )
            .await
            .unwrap();
        assert!(r4.timed_out, "expected timed_out=true: {r4:?}");
        assert!(!r4.state_lost, "cooperative interrupt should preserve state: {r4:?}");
        assert!(
            r4.stdout.contains("PARTIAL_BEFORE_TIMEOUT"),
            "missing partial stdout: {:?}",
            r4.stdout
        );

        // Verify `x = 42` survived the timeout!
        let r5 = repl
            .eval(
                "x",
                5000,
                Arc::new(FsTestBridge {
                    fs: WorkspaceFs::new(dir.path().to_path_buf(), Arc::new(AllowAllPolicy)),
                }),
            )
            .await
            .unwrap();
        assert!(r5.error.is_none(), "err: {:?}", r5.error);
        assert_eq!(r5.value.as_deref(), Some("42"));
    }

    #[tokio::test]
    async fn python_repl_executes_threaded_host_calls_concurrently() {
        struct SlowBridge;
        #[async_trait]
        impl HostBridge for SlowBridge {
            async fn call(&self, _method: &str, params: Value) -> Result<Value> {
                tokio::time::sleep(Duration::from_millis(250)).await;
                Ok(params)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let mut repl = PythonRepl::spawn(dir.path()).await.unwrap();
        let started = Instant::now();
        let res = repl
            .eval(
                "from concurrent.futures import ThreadPoolExecutor\nwith ThreadPoolExecutor(max_workers=4) as ex:\n    out_list = list(ex.map(lambda i: read(f'f{i}'), range(4)))\nlen(out_list)",
                5000,
                Arc::new(SlowBridge),
            )
            .await
            .unwrap();
        let elapsed = started.elapsed();
        assert!(res.error.is_none(), "err: {:?}", res.error);
        assert_eq!(res.value.as_deref(), Some("4"));
        assert!(
            elapsed < Duration::from_millis(750),
            "4x 250ms threaded host calls should run concurrently, took {elapsed:?}"
        );

        // Sequential host calls totaling 750ms inside a 400ms cell budget MUST NOT time out!
        let seq_res = repl
            .eval(
                "vals = [read(f's{i}') for i in range(3)]\nlen(vals)",
                400,
                Arc::new(SlowBridge),
            )
            .await
            .unwrap();
        assert!(
            seq_res.error.is_none() && !seq_res.timed_out,
            "host call wall time must NOT be charged to cell budget: {seq_res:?}"
        );
        assert_eq!(seq_res.value.as_deref(), Some("3"));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[tokio::test]
    async fn os_sandbox_confines_python_repl_and_jobs() {
        use crate::jobs::{JobStatus, JobSupervisor};
        use crate::sandbox::SandboxMode;

        if crate::sandbox::backend_status().starts_with("unavailable") {
            return;
        }

        let ws = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_file = outside.path().join("escaped.txt");
        let inside_file = ws.path().join("allowed.txt");

        // 1. WorkspaceWrite: Python open() inside cwd succeeds; outside cwd fails with PermissionError!
        let mut repl = PythonRepl::spawn_with_opts(ws.path(), false, SandboxMode::WorkspaceWrite)
            .await
            .unwrap();
        let bridge: Arc<dyn HostBridge> = Arc::new(FsTestBridge {
            fs: WorkspaceFs::new(ws.path().to_path_buf(), Arc::new(AllowAllPolicy)),
        });

        let code = format!(
            "open({inside:?}, 'w').write('ok')\n\
try:\n    open({outside:?}, 'w').write('pwn')\n    escaped = True\nexcept PermissionError:\n    escaped = False\n(open({inside:?}).read(), escaped)",
            inside = inside_file.display().to_string(),
            outside = outside_file.display().to_string(),
        );
        let res = repl.eval(&code, 5000, bridge.clone()).await.unwrap();
        assert!(res.error.is_none(), "err: {:?}", res.error);
        assert_eq!(res.value.as_deref(), Some("('ok', False)"));
        assert!(!outside_file.exists(), "Landlock failed to block outside write!");

        // 2. JobSupervisor under WorkspaceWrite: child shell can write inside cwd, blocked outside!
        let jobs = JobSupervisor::new(ws.path().to_path_buf())
            .with_sandbox(SandboxMode::WorkspaceWrite);
        let job_out_file = outside.path().join("job_escaped.txt");
        let job_in_file = ws.path().join("job_ok.txt");
        let cmd = format!(
            "echo ok > '{}' && ! (echo pwn > '{}' 2>/dev/null)",
            job_in_file.display(),
            job_out_file.display()
        );
        let snap = jobs.spawn(cmd, None).await.unwrap();
        let wait_res = jobs
            .wait(&[snap.id.clone()], 5000, None, true)
            .await
            .unwrap();
        assert!(
            matches!(
                wait_res.jobs.first().map(|j| &j.status),
                Some(JobStatus::Exited { code: Some(0) })
            ),
            "job wait: {wait_res:?}"
        );
        assert!(job_in_file.exists());
        assert!(!job_out_file.exists(), "Landlock failed to block job outside write!");

        // 3. ReadOnly: Python open(..., 'w') even inside cwd fails with PermissionError!
        let mut ro_repl = PythonRepl::spawn_with_opts(ws.path(), false, SandboxMode::ReadOnly)
            .await
            .unwrap();
        let ro_code = format!(
            "existing = open({inside:?}).read()\n\
try:\n    open({blocked:?}, 'w').write('mutate')\n    wrote = True\nexcept PermissionError:\n    wrote = False\n(existing, wrote)",
            inside = inside_file.display().to_string(),
            blocked = ws.path().join("ro_blocked.txt").display().to_string(),
        );
        let ro_res = ro_repl.eval(&ro_code, 5000, bridge.clone()).await.unwrap();
        assert!(ro_res.error.is_none(), "ro err: {:?}", ro_res.error);
        assert_eq!(ro_res.value.as_deref(), Some("('ok', False)"));
        assert!(!ws.path().join("ro_blocked.txt").exists());

        // 4. Bash ReadOnly: planting a symlink in `$SEFFLE_OUT` MUST fail and NEVER overwrite outside!
        let bash_target = outside.path().join("victim.txt");
        std::fs::write(&bash_target, "UNTOUCHED").unwrap();
        let mut ro_bash =
            crate::repl::bash::BashRepl::spawn_with_opts(ws.path(), false, SandboxMode::ReadOnly)
                .await
                .unwrap();
        let bash_attack = format!(
            "ln -sf '{}' \"$SEFFLE_OUT/0.txt\" 2>/dev/null; echo PWNED",
            bash_target.display()
        );
        let b_res = ro_bash.eval(&bash_attack, 5000, bridge).await.unwrap();
        assert!(b_res.stdout.contains("PWNED"));
        assert_eq!(
            std::fs::read_to_string(&bash_target).unwrap(),
            "UNTOUCHED",
            "Bash $SEFFLE_OUT symlink escape must be blocked!"
        );

        // 5. PTY job under WorkspaceWrite succeeds (O_PATH /dev/ptmx + /dev/tty rules work!)
        if Path::new("/usr/bin/script").is_file() {
            let pty_out = jobs
                .run_command("echo PTY_OK".to_string(), 5000, None, true)
                .await
                .unwrap();
            assert!(pty_out.completed, "pty job failed: {pty_out:?}");
            assert!(!pty_out.running);
            assert!(pty_out.log_path.is_none(), "reaped job must not expose deleted log_path");
            assert!(pty_out.stdout.contains("PTY_OK"), "pty stdout: {:?}", pty_out.stdout);
        }

        // 6. `kill_on_timeout=true` reports `running=false`, `completed=false`, `log_path=None`.
        let killed = jobs
            .run_command_opts("sleep 10".to_string(), 150, None, false, true, None)
            .await
            .unwrap();
        assert!(!killed.completed);
        assert!(!killed.running, "killed job must report running=false: {killed:?}");
        assert!(killed.log_path.is_none());
    }
}
