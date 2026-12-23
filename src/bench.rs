use crate::agent::{AgentSession, CompactionEvent, OutputTruncationStats};
use crate::config::{ReplMode, SeffleConfig};
use crate::llm::{ModelClient, TokenUsage};
use crate::sandbox::SandboxMode;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;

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
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// True ONLY when the runner completed without error AND the verifier exited 0.
    pub passed: bool,
    /// Separate verifier result (`None` when skipped due to a runner startup/execution error).
    #[serde(default)]
    pub verify_passed: Option<bool>,
    pub wall_ms: u64,
    pub steps: usize,
    pub repl_calls: usize,
    pub rewinds: usize,
    pub usage: TokenUsage,
    pub verify_output: String,
    /// Runner startup/execution error, kept distinct from task verification failure.
    pub error: Option<String>,
    #[serde(default)]
    pub compaction_events: Vec<CompactionEvent>,
    #[serde(default)]
    pub truncation_stats: OutputTruncationStats,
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
                run_codex_task(
                    &workdir,
                    task,
                    &base_config.model,
                    base_config.reasoning_effort.as_deref(),
                    base_config.sandbox_mode,
                )
                .await
            } else if let Some(mode_str) = runner.strip_prefix("seffle:") {
                let mode: ReplMode = mode_str.parse().map_err(anyhow::Error::msg)?;
                run_seffle_task(&workdir, task, mode, base_config, model.clone()).await
            } else if runner == "seffle" {
                run_seffle_task(
                    &workdir,
                    task,
                    base_config.repl_mode,
                    base_config,
                    model.clone(),
                )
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

    match outcome {
        Ok(summary) => {
            let (verify_ok, verify_output) =
                run_verify(workdir, &task.verify_cmd, base_config.sandbox_mode).await;
            BenchRunResult {
                task_id: task.id.clone(),
                runner: runner_label,
                model: base_config.model.clone(),
                reasoning_effort: base_config.reasoning_effort.clone(),
                passed: verify_ok,
                verify_passed: Some(verify_ok),
                wall_ms,
                steps: summary.steps,
                repl_calls: summary.repl_calls,
                rewinds: summary.rewinds,
                usage: summary.turn_usage,
                verify_output,
                error: None,
                compaction_events: summary.compaction_events,
                truncation_stats: summary.truncation_stats,
            }
        }
        Err(e) => BenchRunResult {
            task_id: task.id.clone(),
            runner: runner_label,
            model: base_config.model.clone(),
            reasoning_effort: base_config.reasoning_effort.clone(),
            // A runner startup/execution failure must NEVER count as a solve, even if initial files pass!
            passed: false,
            verify_passed: None,
            wall_ms,
            steps: 0,
            repl_calls: 0,
            rewinds: 0,
            usage: TokenUsage::default(),
            verify_output: String::new(),
            error: Some(format!("{e:#}")),
            compaction_events: Vec::new(),
            truncation_stats: OutputTruncationStats::default(),
        },
    }
}

/// Build the CLI argument list for `codex exec` compatible with Codex CLI 0.179+ (which removed
/// `--full-auto` in favor of explicit `--sandbox workspace-write`).
fn build_codex_exec_args(
    model: &str,
    reasoning_effort: Option<&str>,
    prompt: &str,
) -> Vec<String> {
    let mut args = vec![
        "exec".to_string(),
        "--sandbox".to_string(),
        "workspace-write".to_string(),
        "--skip-git-repo-check".to_string(),
        "--json".to_string(),
        "-m".to_string(),
        model.to_string(),
    ];
    if let Some(effort) = reasoning_effort.filter(|s| !s.trim().is_empty()) {
        args.push("-c".to_string());
        args.push(format!("model_reasoning_effort=\"{}\"", effort.trim()));
    }
    args.push(prompt.to_string());
    args
}

async fn run_codex_task(
    workdir: &Path,
    task: &BenchTask,
    model: &str,
    reasoning_effort: Option<&str>,
    verify_sandbox: SandboxMode,
) -> BenchRunResult {
    let codex_bin = std::env::var("CODEX_BIN").unwrap_or_else(|_| "codex".to_string());
    run_codex_task_with_bin(
        &codex_bin,
        workdir,
        task,
        model,
        reasoning_effort,
        verify_sandbox,
    )
    .await
}

async fn run_codex_task_with_bin(
    codex_bin: &str,
    workdir: &Path,
    task: &BenchTask,
    model: &str,
    reasoning_effort: Option<&str>,
    verify_sandbox: SandboxMode,
) -> BenchRunResult {
    let started = Instant::now();
    let args = build_codex_exec_args(model, reasoning_effort, &task.prompt);

    let out = tokio::process::Command::new(codex_bin)
        .args(&args)
        .current_dir(workdir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await;

    let wall_ms = started.elapsed().as_millis() as u64;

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
                            let inp =
                                u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0)
                                    as usize;
                            let cached = u
                                .get("cached_input_tokens")
                                .and_then(|x| x.as_u64())
                                .unwrap_or(0) as usize;
                            let out_t = u
                                .get("output_tokens")
                                .and_then(|x| x.as_u64())
                                .unwrap_or(0) as usize;
                            usage.input_tokens += inp;
                            usage.cached_input_tokens += cached;
                            usage.output_tokens += out_t;
                            usage.total_tokens += inp + out_t;
                        }
                    }
                }
            }

            if !proc.status.success() {
                let stderr = String::from_utf8_lossy(&proc.stderr).trim().to_string();
                let err_msg = if stderr.is_empty() {
                    format!(
                        "`{codex_bin}` exited with status {}",
                        proc.status
                            .code()
                            .map(|c| c.to_string())
                            .unwrap_or_else(|| "signal".to_string())
                    )
                } else {
                    stderr
                };
                return BenchRunResult {
                    task_id: task.id.clone(),
                    runner: "codex".to_string(),
                    model: model.to_string(),
                    reasoning_effort: reasoning_effort.map(ToString::to_string),
                    passed: false,
                    verify_passed: None,
                    wall_ms,
                    steps,
                    repl_calls: 0,
                    rewinds: 0,
                    usage,
                    verify_output: String::new(),
                    error: Some(err_msg),
                    compaction_events: Vec::new(),
                    truncation_stats: OutputTruncationStats::default(),
                };
            }

            if steps == 0 {
                return BenchRunResult {
                    task_id: task.id.clone(),
                    runner: "codex".to_string(),
                    model: model.to_string(),
                    reasoning_effort: reasoning_effort.map(ToString::to_string),
                    passed: false,
                    verify_passed: None,
                    wall_ms,
                    steps: 0,
                    repl_calls: 0,
                    rewinds: 0,
                    usage,
                    verify_output: String::new(),
                    error: Some(format!(
                        "`{codex_bin}` exited 0 without emitting a `turn.completed` event"
                    )),
                    compaction_events: Vec::new(),
                    truncation_stats: OutputTruncationStats::default(),
                };
            }

            let (verify_ok, verify_output) =
                run_verify(workdir, &task.verify_cmd, verify_sandbox).await;
            BenchRunResult {
                task_id: task.id.clone(),
                runner: "codex".to_string(),
                model: model.to_string(),
                reasoning_effort: reasoning_effort.map(ToString::to_string),
                passed: verify_ok,
                verify_passed: Some(verify_ok),
                wall_ms,
                steps,
                repl_calls: 0,
                rewinds: 0,
                usage,
                verify_output,
                error: None,
                compaction_events: Vec::new(),
                truncation_stats: OutputTruncationStats::default(),
            }
        }
        Err(e) => BenchRunResult {
            task_id: task.id.clone(),
            runner: "codex".to_string(),
            model: model.to_string(),
            reasoning_effort: reasoning_effort.map(ToString::to_string),
            passed: false,
            verify_passed: None,
            wall_ms,
            steps: 0,
            repl_calls: 0,
            rewinds: 0,
            usage: TokenUsage::default(),
            verify_output: String::new(),
            error: Some(format!("failed to spawn `{codex_bin}`: {e}")),
            compaction_events: Vec::new(),
            truncation_stats: OutputTruncationStats::default(),
        },
    }
}

async fn run_verify(workdir: &Path, verify_cmd: &str, sandbox_mode: SandboxMode) -> (bool, String) {
    let scratch = if sandbox_mode.is_confined() {
        match crate::sandbox::make_private_scratch_dir("seffle-verify") {
            Ok(d) => Some(d),
            Err(e) => return (false, format!("verify sandbox error: {e}")),
        }
    } else {
        None
    };

    #[cfg(windows)]
    let (prog, args): (&str, Vec<&str>) = ("powershell", vec!["-NoProfile", "-Command", verify_cmd]);
    #[cfg(not(windows))]
    let (prog, args): (&str, Vec<&str>) = ("bash", vec!["-lc", verify_cmd]);

    let built = crate::sandbox::confined_command(
        prog,
        args,
        workdir,
        scratch.as_deref(),
        &[],
        sandbox_mode,
    );
    let (mut cmd, _sb_guard) = match built {
        Ok(pair) => pair,
        Err(e) => {
            if let Some(d) = scratch {
                let _ = std::fs::remove_dir_all(d);
            }
            return (false, format!("verify sandbox error: {e}"));
        }
    };
    for key in crate::config::SCRUBBED_CHILD_ENV_KEYS {
        cmd.env_remove(key);
    }
    let out = cmd.current_dir(workdir).stdin(Stdio::null()).output().await;
    if let Some(d) = scratch {
        let _ = std::fs::remove_dir_all(d);
    }

    match out {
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
        "{:<18} {:<15} {:<7} {:>8} {:>5} {:>10} {:>10} {:>8}",
        "TASK", "RUNNER", "STATUS", "TIME_MS", "STEPS", "IN_TOK", "CACHED", "OUT_TOK"
    );
    eprintln!("{}", "-".repeat(89));
    for r in results {
        let status = if r.error.is_some() {
            "ERROR"
        } else if r.passed {
            "PASS"
        } else {
            "FAIL"
        };
        eprintln!(
            "{:<18} {:<15} {:<7} {:>8} {:>5} {:>10} {:>10} {:>8}",
            r.task_id,
            r.runner,
            status,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codex_exec_args_omit_full_auto_and_forward_effort() {
        let args = build_codex_exec_args("gpt-6.2-sol", Some("high"), "fix bug");
        assert!(!args.iter().any(|a| a == "--full-auto"));
        assert!(args.windows(2).any(|w| w == ["--sandbox", "workspace-write"]));
        assert!(args.iter().any(|a| a == "--skip-git-repo-check"));
        assert!(args.iter().any(|a| a == "--json"));
        assert!(args.windows(2).any(|w| w == ["-m", "gpt-6.2-sol"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["-c", "model_reasoning_effort=\"high\""])
        );
        assert_eq!(args.last().map(String::as_str), Some("fix bug"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_runner_stub_parses_success_and_rejects_nonzero_even_when_verifier_passes() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let ws_ok = dir.path().join("ws_ok");
        let ws_err = dir.path().join("ws_err");
        std::fs::create_dir_all(&ws_ok).unwrap();
        std::fs::create_dir_all(&ws_err).unwrap();

        let stub_ok = dir.path().join("codex-ok.sh");
        std::fs::write(
            &stub_ok,
            r#"#!/usr/bin/env bash
set -euo pipefail
# Verify CLI 0.179+ flags (no --full-auto, explicit --sandbox workspace-write & effort)
case " $* " in
  *" --full-auto "*) echo "unexpected --full-auto" >&2; exit 2 ;;
esac
case " $* " in
  *" --sandbox workspace-write "*) ;;
  *) echo "missing --sandbox workspace-write" >&2; exit 2 ;;
esac
case " $* " in
  *' model_reasoning_effort="medium" '*) ;;
  *) echo "missing effort" >&2; exit 2 ;;
esac
echo fixed > result.txt
echo '{"type":"turn.completed","usage":{"input_tokens":120,"cached_input_tokens":80,"output_tokens":30}}'
"#,
        )
        .unwrap();
        std::fs::set_permissions(&stub_ok, std::fs::Permissions::from_mode(0o755)).unwrap();

        let stub_fail = dir.path().join("codex-fail.sh");
        std::fs::write(
            &stub_fail,
            "#!/usr/bin/env bash\necho 'error: unexpected argument' >&2\nexit 2\n",
        )
        .unwrap();
        std::fs::set_permissions(&stub_fail, std::fs::Permissions::from_mode(0o755)).unwrap();

        let task_ok = BenchTask {
            id: "stub_ok".to_string(),
            prompt: "solve it".to_string(),
            setup_files: BTreeMap::new(),
            verify_cmd: "test \"$(cat result.txt)\" = fixed".to_string(),
        };
        let res_ok = run_codex_task_with_bin(
            stub_ok.to_str().unwrap(),
            &ws_ok,
            &task_ok,
            "gpt-6.2-sol",
            Some("medium"),
            SandboxMode::DangerFullAccess,
        )
        .await;
        assert!(res_ok.passed, "expected pass: {res_ok:?}");
        assert_eq!(res_ok.verify_passed, Some(true));
        assert!(res_ok.error.is_none());
        assert_eq!(res_ok.steps, 1);
        assert_eq!(res_ok.usage.input_tokens, 120);
        assert_eq!(res_ok.usage.cached_input_tokens, 80);
        assert_eq!(res_ok.usage.output_tokens, 30);
        assert_eq!(res_ok.reasoning_effort.as_deref(), Some("medium"));

        // Nonzero exit MUST NOT count as PASS even with an always-passing verifier (`true`)!
        let task_fail = BenchTask {
            id: "stub_fail".to_string(),
            prompt: "solve it".to_string(),
            setup_files: BTreeMap::new(),
            verify_cmd: "true".to_string(),
        };
        let res_fail = run_codex_task_with_bin(
            stub_fail.to_str().unwrap(),
            &ws_err,
            &task_fail,
            "gpt-6.2-sol",
            Some("medium"),
            SandboxMode::DangerFullAccess,
        )
        .await;
        assert!(!res_fail.passed, "startup failure must never pass: {res_fail:?}");
        assert_eq!(res_fail.verify_passed, None);
        assert!(
            res_fail
                .error
                .as_deref()
                .unwrap_or("")
                .contains("unexpected argument")
        );
    }
}
