use crate::agent::AgentSession;
use crate::config::{ReplMode, SeffleConfig};
use crate::llm::{ModelClient, TokenUsage};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchSuite {
    pub name: String,
    pub tasks: Vec<BenchTask>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchTask {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub setup_files: BTreeMap<String, String>,
    pub verify_cmd: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchRunResult {
    pub task_id: String,
    pub runner: String,
    pub model: String,
    pub passed: bool,
    pub wall_ms: u64,
    pub steps: usize,
    pub repl_calls: usize,
    pub rewinds: usize,
    pub usage: TokenUsage,
    pub verify_output: String,
    pub error: Option<String>,
}

pub async fn run_suite(
    suite_path: &Path,
    runners: &[String],
    base_config: &SeffleConfig,
    model: Arc<dyn ModelClient>,
) -> Result<Vec<BenchRunResult>> {
    let raw = std::fs::read_to_string(suite_path)
        .with_context(|| format!("failed to read benchmark suite {}", suite_path.display()))?;
    let suite: BenchSuite = serde_json::from_str(&raw)?;

    let mut results = Vec::new();
    for task in &suite.tasks {
        for runner in runners {
            let workdir = std::env::temp_dir().join(format!(
                "seffle-bench-{}-{}-{}",
                task.id,
                runner.replace(':', "_"),
                uuid::Uuid::new_v4().simple()
            ));
            std::fs::create_dir_all(&workdir)?;
            materialize_task(&workdir, task)?;

            let res = if runner == "codex" {
                run_codex_task(&workdir, task, &base_config.model).await
            } else if let Some(mode_str) = runner.strip_prefix("seffle:") {
                let mode: ReplMode = mode_str.parse().map_err(anyhow::Error::msg)?;
                run_seffle_task(&workdir, task, mode, base_config, model.clone()).await
            } else if runner == "seffle" {
                run_seffle_task(&workdir, task, base_config.repl_mode, base_config, model.clone())
                    .await
            } else {
                anyhow::bail!(
                    "unknown runner '{runner}' (expected `seffle`, `seffle:python`, `seffle:bash`, `seffle:js`, or `codex`)"
                );
            };

            let _ = std::fs::remove_dir_all(&workdir);
            results.push(res);
        }
    }

    print_summary_table(&suite.name, &results);
    Ok(results)
}

fn materialize_task(workdir: &Path, task: &BenchTask) -> Result<()> {
    for (rel, content) in &task.setup_files {
        let full = workdir.join(rel);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&full, content)?;
    }
    Ok(())
}

async fn run_seffle_task(
    workdir: &Path,
    task: &BenchTask,
    mode: ReplMode,
    base_config: &SeffleConfig,
    model: Arc<dyn ModelClient>,
) -> BenchRunResult {
    let runner_label = format!("seffle:{}", mode.as_str());
    let mut cfg = base_config.clone();
    cfg.cwd = workdir.to_path_buf();
    cfg.repl_mode = mode;

    let started = Instant::now();
    let outcome = async {
        let mut session = AgentSession::create(cfg, model).await?;
        let res = session.run_prompt(&task.prompt, None).await;
        session.shutdown().await;
        res
    }
    .await;
    let wall_ms = started.elapsed().as_millis() as u64;

    let (passed, verify_output) = run_verify(workdir, &task.verify_cmd).await;

    match outcome {
        Ok(summary) => BenchRunResult {
            task_id: task.id.clone(),
            runner: runner_label,
            model: base_config.model.clone(),
            passed,
            wall_ms,
            steps: summary.steps,
            repl_calls: summary.repl_calls,
            rewinds: summary.rewinds,
            usage: summary.turn_usage,
            verify_output,
            error: None,
        },
        Err(e) => BenchRunResult {
            task_id: task.id.clone(),
            runner: runner_label,
            model: base_config.model.clone(),
            passed,
            wall_ms,
            steps: 0,
            repl_calls: 0,
            rewinds: 0,
            usage: TokenUsage::default(),
            verify_output,
            error: Some(format!("{e:#}")),
        },
    }
}

async fn run_codex_task(workdir: &Path, task: &BenchTask, model: &str) -> BenchRunResult {
    let started = Instant::now();
    let codex_bin = std::env::var("CODEX_BIN").unwrap_or_else(|_| "codex".to_string());

    let out = Command::new(&codex_bin)
        .args([
            "exec",
            "--json",
            "--full-auto",
            "--skip-git-repo-check",
            "-m",
            model,
            &task.prompt,
        ])
        .current_dir(workdir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await;

    let wall_ms = started.elapsed().as_millis() as u64;
    let (passed, verify_output) = run_verify(workdir, &task.verify_cmd).await;

    match out {
        Ok(proc) => {
            let stdout = String::from_utf8_lossy(&proc.stdout);
            let mut usage = TokenUsage::default();
            let mut steps = 0usize;
            for line in stdout.lines() {
                if let Ok(v) = serde_json::from_str::<Value>(line) {
                    if v.get("type").and_then(|t| t.as_str()) == Some("turn.completed") {
                        steps += 1;
                        if let Some(u) = v.get("usage") {
                            let inp = u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                            let cached = u
                                .get("cached_input_tokens")
                                .and_then(|x| x.as_u64())
                                .unwrap_or(0) as usize;
                            let out_t = u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                            usage.input_tokens += inp;
                            usage.cached_input_tokens += cached;
                            usage.output_tokens += out_t;
                            usage.total_tokens += inp + out_t;
                        }
                    }
                }
            }
            let error = if !proc.status.success() {
                Some(String::from_utf8_lossy(&proc.stderr).trim().to_string())
            } else {
                None
            };
            BenchRunResult {
                task_id: task.id.clone(),
                runner: "codex".to_string(),
                model: model.to_string(),
                passed,
                wall_ms,
                steps,
                repl_calls: 0,
                rewinds: 0,
                usage,
                verify_output,
                error,
            }
        }
        Err(e) => BenchRunResult {
            task_id: task.id.clone(),
            runner: "codex".to_string(),
            model: model.to_string(),
            passed: false,
            wall_ms,
            steps: 0,
            repl_calls: 0,
            rewinds: 0,
            usage: TokenUsage::default(),
            verify_output,
            error: Some(format!("failed to spawn `{codex_bin}`: {e}")),
        },
    }
}

async fn run_verify(workdir: &Path, verify_cmd: &str) -> (bool, String) {
    #[cfg(windows)]
    let mut cmd = {
        let mut c = Command::new("powershell");
        c.args(["-NoProfile", "-Command", verify_cmd]);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = Command::new("bash");
        c.args(["-lc", verify_cmd]);
        c
    };

    match cmd.current_dir(workdir).output().await {
        Ok(out) => {
            let combined = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            (out.status.success(), combined.trim().to_string())
        }
        Err(e) => (false, format!("verify error: {e}")),
    }
}

fn print_summary_table(suite_name: &str, results: &[BenchRunResult]) {
    eprintln!("\n=== Seffle Benchmark: {suite_name} ===");
    eprintln!(
        "{:<18} {:<15} {:<6} {:>8} {:>5} {:>10} {:>10} {:>8}",
        "TASK", "RUNNER", "PASS", "TIME_MS", "STEPS", "IN_TOK", "CACHED", "OUT_TOK"
    );
    eprintln!("{}", "-".repeat(88));
    for r in results {
        eprintln!(
            "{:<18} {:<15} {:<6} {:>8} {:>5} {:>10} {:>10} {:>8}",
            r.task_id,
            r.runner,
            if r.passed { "PASS" } else { "FAIL" },
            r.wall_ms,
            r.steps,
            r.usage.input_tokens,
            r.usage.cached_input_tokens,
            r.usage.output_tokens,
        );
        if let Some(err) = &r.error {
            eprintln!("  error: {err}");
        }
    }
}
