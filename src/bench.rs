use crate::agent::{AgentSession, CompactionEvent, OutputTruncationStats, TimingBreakdown};
use crate::config::{PromptProfile, ReplMode, SeffleConfig};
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
pub struct ExpectedFinding {
    /// File path expected to be cited in a review finding.
    pub file: String,
    /// One or more case-insensitive keywords identifying the issue in that file.
    #[serde(default)]
    pub keywords: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchTask {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub setup_files: BTreeMap<String, String>,
    /// Optional shell verification command (used for coding/fix tasks).
    #[serde(default)]
    pub verify_cmd: Option<String>,
    /// Optional reference findings for code-review A/B benchmarks (Issue #7).
    #[serde(default)]
    pub expected_findings: Vec<ExpectedFinding>,
    /// True for a clean-PR control task where reporting bugs counts as a false alarm.
    #[serde(default)]
    pub is_clean_control: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReviewEvalResult {
    pub matched_findings: usize,
    pub expected_findings: usize,
    pub false_alarms: usize,
    pub is_clean_control: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchRunResult {
    pub task_id: String,
    pub runner: String,
    pub model: String,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub prompt_profile: String,
    /// True ONLY when the runner completed without error AND the verifier/review check passed.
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
    #[serde(default)]
    pub timing: TimingBreakdown,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review: Option<ReviewEvalResult>,
}

/// Parse a Seffle runner specifier:
/// - `seffle` -> `(base_mode, base_profile)`
/// - `seffle:python` -> `(Python, base_profile)`
/// - `seffle:python+grouped` / `seffle:python+grouped-reads` -> `(Python, GroupedReads)`
/// - `seffle:python+default` -> `(Python, Default)`
fn parse_seffle_runner_spec(
    spec: &str,
    base_mode: ReplMode,
    base_profile: PromptProfile,
) -> Result<(ReplMode, PromptProfile)> {
    if spec == "seffle" {
        return Ok((base_mode, base_profile));
    }
    let Some(rest) = spec.strip_prefix("seffle:") else {
        anyhow::bail!(
            "unknown runner '{spec}' (expected `seffle`, `seffle:python`, `seffle:python+grouped`, `seffle:bash`, `seffle:js`, or `codex`)"
        );
    };
    if let Some((mode_s, prof_s)) = rest.split_once('+') {
        let mode: ReplMode = mode_s.parse().map_err(anyhow::Error::msg)?;
        let profile: PromptProfile = prof_s.parse().map_err(anyhow::Error::msg)?;
        Ok((mode, profile))
    } else {
        let mode: ReplMode = rest.parse().map_err(anyhow::Error::msg)?;
        Ok((mode, base_profile))
    }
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
                runner.replace([':', '+'], "_"),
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
            } else {
                let (mode, profile) = parse_seffle_runner_spec(
                    runner,
                    base_config.repl_mode,
                    base_config.prompt_profile,
                )?;
                run_seffle_task(&workdir, task, mode, profile, base_config, model.clone()).await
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

/// Evaluate a code-review response against `expected_findings` or a clean-control check.
/// Supports either JSON `{"findings": [{"file": "...", "summary": "..."}]}` or plain markdown text.
pub fn evaluate_review_output(task: &BenchTask, assistant_text: &str) -> ReviewEvalResult {
    let lower = assistant_text.to_ascii_lowercase();
    let parsed_findings: Option<Vec<Value>> = extract_json_findings(assistant_text);

    if task.is_clean_control {
        let false_alarms = if let Some(arr) = &parsed_findings {
            arr.len()
        } else {
            let explicitly_clean = lower.contains("no issues found")
                || lower.contains("no bugs found")
                || lower.contains("no findings")
                || lower.contains("lgtm")
                || lower.contains("looks good")
                || lower.contains("\"findings\": []")
                || lower.contains("\"findings\":[]");
            if explicitly_clean {
                0
            } else {
                // Count bullet/numbered findings mentioning severity markers
                let flagged = assistant_text
                    .lines()
                    .filter(|l| {
                        let t = l.trim().to_ascii_lowercase();
                        (t.starts_with('-') || t.starts_with('*') || t.starts_with("p0") || t.starts_with("p1"))
                            && (t.contains("bug")
                                || t.contains("issue")
                                || t.contains("vulnerability")
                                || t.contains("p0")
                                || t.contains("p1")
                                || t.contains("error"))
                    })
                    .count();
                flagged.max(1)
            }
        };
        return ReviewEvalResult {
            matched_findings: 0,
            expected_findings: 0,
            false_alarms,
            is_clean_control: true,
        };
    }

    let mut matched = 0usize;
    for ef in &task.expected_findings {
        let file_lc = ef.file.to_ascii_lowercase();
        let file_base = Path::new(&ef.file)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&ef.file)
            .to_ascii_lowercase();

        let is_match = if let Some(arr) = &parsed_findings {
            arr.iter().any(|item| {
                let item_str = item.to_string().to_ascii_lowercase();
                let item_file = item
                    .get("file")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let file_hit = item_file.contains(&file_lc)
                    || item_file.contains(&file_base)
                    || item_str.contains(&file_lc);
                let kw_hit = ef.keywords.is_empty()
                    || ef
                        .keywords
                        .iter()
                        .any(|kw| item_str.contains(&kw.to_ascii_lowercase()));
                file_hit && kw_hit
            })
        } else {
            let file_hit = lower.contains(&file_lc) || lower.contains(&file_base);
            let kw_hit = ef.keywords.is_empty()
                || ef
                    .keywords
                    .iter()
                    .any(|kw| lower.contains(&kw.to_ascii_lowercase()));
            file_hit && kw_hit
        };
        if is_match {
            matched += 1;
        }
    }

    ReviewEvalResult {
        matched_findings: matched,
        expected_findings: task.expected_findings.len(),
        false_alarms: 0,
        is_clean_control: false,
    }
}

fn extract_json_findings(text: &str) -> Option<Vec<Value>> {
    // Direct JSON object or ```json ... ``` fenced block with a `findings` array.
    let candidate = if let Some(idx) = text.find("```json") {
        let rest = &text[idx + 7..];
        rest.split("```").next().unwrap_or(rest).trim()
    } else {
        text.trim()
    };
    let val: Value = serde_json::from_str(candidate).ok()?;
    val.get("findings").and_then(|v| v.as_array()).cloned()
}

async fn run_seffle_task(
    workdir: &Path,
    task: &BenchTask,
    mode: ReplMode,
    profile: PromptProfile,
    base_config: &SeffleConfig,
    model: Arc<dyn ModelClient>,
) -> BenchRunResult {
    let runner_label = if profile == PromptProfile::Default {
        format!("seffle:{}", mode.as_str())
    } else {
        format!("seffle:{}+{}", mode.as_str(), profile.as_str())
    };
    let mut cfg = base_config.clone();
    cfg.cwd = workdir.to_path_buf();
    cfg.repl_mode = mode;
    cfg.prompt_profile = profile;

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
            let (verify_ok, verify_output, review) = evaluate_task_outcome(
                workdir,
                task,
                &summary.assistant_text,
                base_config.sandbox_mode,
            )
            .await;
            BenchRunResult {
                task_id: task.id.clone(),
                runner: runner_label,
                model: base_config.model.clone(),
                reasoning_effort: base_config.reasoning_effort.clone(),
                prompt_profile: profile.as_str().to_string(),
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
                timing: summary.timing,
                review,
            }
        }
        Err(e) => BenchRunResult {
            task_id: task.id.clone(),
            runner: runner_label,
            model: base_config.model.clone(),
            reasoning_effort: base_config.reasoning_effort.clone(),
            prompt_profile: profile.as_str().to_string(),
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
            timing: TimingBreakdown::default(),
            review: None,
        },
    }
}

async fn evaluate_task_outcome(
    workdir: &Path,
    task: &BenchTask,
    assistant_text: &str,
    sandbox_mode: SandboxMode,
) -> (bool, String, Option<ReviewEvalResult>) {
    if let Some(cmd) = task.verify_cmd.as_deref().filter(|c| !c.trim().is_empty()) {
        let (ok, out) = run_verify(workdir, cmd, sandbox_mode).await;
        return (ok, out, None);
    }
    if task.is_clean_control || !task.expected_findings.is_empty() {
        let rev = evaluate_review_output(task, assistant_text);
        let ok = if rev.is_clean_control {
            rev.false_alarms == 0
        } else {
            rev.matched_findings == rev.expected_findings
        };
        let note = if rev.is_clean_control {
            format!("clean_control false_alarms={}", rev.false_alarms)
        } else {
            format!(
                "review matched={}/{}",
                rev.matched_findings, rev.expected_findings
            )
        };
        return (ok, note, Some(rev));
    }
    (true, String::new(), None)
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
            let mut assistant_text = String::new();
            for line in stdout.lines() {
                if let Ok(v) = serde_json::from_str::<Value>(line) {
                    let etype = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    if etype == "item.completed" {
                        if let Some(item) = v.get("item") {
                            if item.get("type").and_then(|t| t.as_str()) == Some("agent_message") {
                                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                                    assistant_text = t.to_string();
                                }
                            }
                        }
                    } else if etype == "turn.completed" {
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
                    prompt_profile: "codex".to_string(),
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
                    timing: TimingBreakdown::default(),
                    review: None,
                };
            }

            if steps == 0 {
                return BenchRunResult {
                    task_id: task.id.clone(),
                    runner: "codex".to_string(),
                    model: model.to_string(),
                    reasoning_effort: reasoning_effort.map(ToString::to_string),
                    prompt_profile: "codex".to_string(),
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
                    timing: TimingBreakdown::default(),
                    review: None,
                };
            }

            let (verify_ok, verify_output, review) =
                evaluate_task_outcome(workdir, task, &assistant_text, verify_sandbox).await;
            BenchRunResult {
                task_id: task.id.clone(),
                runner: "codex".to_string(),
                model: model.to_string(),
                reasoning_effort: reasoning_effort.map(ToString::to_string),
                prompt_profile: "codex".to_string(),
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
                timing: TimingBreakdown::default(),
                review,
            }
        }
        Err(e) => BenchRunResult {
            task_id: task.id.clone(),
            runner: "codex".to_string(),
            model: model.to_string(),
            reasoning_effort: reasoning_effort.map(ToString::to_string),
            prompt_profile: "codex".to_string(),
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
            timing: TimingBreakdown::default(),
            review: None,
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
        "{:<18} {:<24} {:<6} {:>7} {:>6} {:>7} {:>7} {:>9} {:>9} {:>7} {:>8}",
        "TASK",
        "RUNNER",
        "STATUS",
        "WALL_MS",
        "ROUNDS",
        "TTFT_MS",
        "REPL_MS",
        "UNCACHED",
        "CACHED",
        "OUT_TOK",
        "TRUNC_B"
    );
    eprintln!("{}", "-".repeat(120));
    for r in results {
        let status = if r.error.is_some() {
            "ERROR"
        } else if r.passed {
            "PASS"
        } else {
            "FAIL"
        };
        eprintln!(
            "{:<18} {:<24} {:<6} {:>7} {:>6} {:>7} {:>7} {:>9} {:>9} {:>7} {:>8}",
            r.task_id,
            r.runner,
            status,
            r.wall_ms,
            r.timing.inspection_rounds,
            r.timing.llm_ttft_total_ms,
            r.timing.repl_exec_total_ms,
            r.usage.uncached_input_tokens(),
            r.usage.cached_input_tokens,
            r.usage.output_tokens,
            r.truncation_stats.truncated_bytes,
        );
        if let Some(rev) = &r.review {
            if rev.is_clean_control {
                eprintln!("  review(control): false_alarms={}", rev.false_alarms);
            } else {
                eprintln!(
                    "  review: matched={}/{}",
                    rev.matched_findings, rev.expected_findings
                );
            }
        }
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

    #[test]
    fn parses_grouped_runner_spec_and_scores_review_and_clean_control() {
        assert_eq!(
            parse_seffle_runner_spec("seffle:python+grouped", ReplMode::Bash, PromptProfile::Default)
                .unwrap(),
            (ReplMode::Python, PromptProfile::GroupedReads)
        );
        assert_eq!(
            parse_seffle_runner_spec("seffle:python", ReplMode::Bash, PromptProfile::Default)
                .unwrap(),
            (ReplMode::Python, PromptProfile::Default)
        );

        let buggy = BenchTask {
            id: "pr_bug".to_string(),
            prompt: "review".to_string(),
            setup_files: BTreeMap::new(),
            verify_cmd: None,
            expected_findings: vec![
                ExpectedFinding {
                    file: "src/pool.js".to_string(),
                    keywords: vec!["leak".to_string(), "release".to_string()],
                },
                ExpectedFinding {
                    file: "src/auth.js".to_string(),
                    keywords: vec!["timing".to_string()],
                },
            ],
            is_clean_control: false,
        };
        let rev = evaluate_review_output(
            &buggy,
            r#"{"findings":[{"file":"src/pool.js","summary":"Connection leak when release() is skipped on error"}]}"#,
        );
        assert_eq!(rev.matched_findings, 1);
        assert_eq!(rev.expected_findings, 2);
        assert_eq!(rev.false_alarms, 0);

        let clean = BenchTask {
            id: "pr_clean".to_string(),
            prompt: "review".to_string(),
            setup_files: BTreeMap::new(),
            verify_cmd: None,
            expected_findings: Vec::new(),
            is_clean_control: true,
        };
        let clean_ok = evaluate_review_output(&clean, r#"{"findings":[]}"#);
        assert_eq!(clean_ok.false_alarms, 0);
        let clean_fp = evaluate_review_output(
            &clean,
            r#"{"findings":[{"file":"src/app.js","summary":"imagined issue"}]}"#,
        );
        assert_eq!(clean_fp.false_alarms, 1);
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
            verify_cmd: Some("test \"$(cat result.txt)\" = fixed".to_string()),
            expected_findings: Vec::new(),
            is_clean_control: false,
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
            verify_cmd: Some("true".to_string()),
            expected_findings: Vec::new(),
            is_clean_control: false,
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
