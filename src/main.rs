use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use seffle::agent::{AgentEvent, AgentSession};
use seffle::auth::{resolve_auth, resolve_auth_with_wire_api};
use seffle::bench::{export_sft_dataset, run_suite_opts};
use seffle::config::{
    AuthPreference, PromptProfile, ProviderPreference, ReplMode, SeffleConfig, ToolFormat,
    WireApi, discover_mcp_servers_opts, model_context_limit,
};
use seffle::daemon::SessionManager;
use seffle::llm::anthropic::AnthropicMessagesClient;
use seffle::llm::openai::OpenAiResponsesClient;
use base64::Engine;
use seffle::llm::{ImageAttachment, ModelClient, ModelRequest, ModelStreamEvent, ModelTurnOutput};
use seffle::sandbox::SandboxMode;
use seffle::server::acp::AcpServer;
use seffle::server::jsonrpc::SeffleDaemon;
use serde_json::{Map, Value, json};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

#[derive(Parser, Debug)]
#[command(
    name = "seffle",
    version,
    about = "Minimal, high-leverage LLM harness built around a stateful REPL"
)]
struct Cli {
    /// Model provider: auto | openai | anthropic
    #[arg(long, env = "SEFFLE_PROVIDER", default_value = "auto")]
    provider: ProviderPreference,

    /// Model name (e.g. gpt-6.2-sol, gpt-6.3-astra, gpt-5.4, claude-sonnet-4-6, claude-opus-4-6)
    #[arg(long, env = "SEFFLE_MODEL", default_value = "gpt-6.2-sol")]
    model: String,

    /// Optional reasoning effort (low, medium, high, xhigh)
    #[arg(long, env = "SEFFLE_REASONING_EFFORT")]
    reasoning_effort: Option<String>,

    /// Optional text verbosity (low, medium, high)
    #[arg(long, env = "SEFFLE_VERBOSITY")]
    verbosity: Option<String>,

    /// REPL language mode: python | bash | js
    #[arg(long, env = "SEFFLE_REPL_MODE", default_value = "python")]
    mode: ReplMode,

    /// Opt-in prompt profile: default | grouped-reads
    #[arg(long, env = "SEFFLE_PROMPT_PROFILE", default_value = "default")]
    prompt_profile: PromptProfile,

    /// Tool format: auto (custom on GPT-5/GPT-6/Codex, function elsewhere) | function | custom
    #[arg(long, env = "SEFFLE_TOOL_FORMAT", default_value = "auto")]
    tool_format: ToolFormat,

    /// OpenAI wire API: auto (responses on OpenAI/Codex, chat-completions on local/custom base-url) | responses | chat-completions
    #[arg(long, env = "SEFFLE_WIRE_API", default_value = "auto")]
    wire_api: WireApi,

    /// Auth source: auto | codex | api-key
    #[arg(long, env = "SEFFLE_AUTH", default_value = "auto")]
    auth: AuthPreference,

    /// Explicit path to Codex auth.json
    #[arg(long, env = "SEFFLE_AUTH_FILE")]
    auth_file: Option<PathBuf>,

    /// Override Responses API base URL (only used with API key auth)
    #[arg(long, env = "SEFFLE_BASE_URL")]
    base_url: Option<String>,

    /// Optional JSONL trajectory output path (records per-step code, usage, timing)
    #[arg(long, env = "SEFFLE_TRAJECTORY")]
    trajectory: Option<PathBuf>,

    /// Explicit MCP config file (`.mcp.json` format); `~/.seffle/mcp.json` is also auto-loaded
    #[arg(long, env = "SEFFLE_MCP_CONFIG")]
    mcp_config: Option<PathBuf>,

    /// Opt in to loading repo-local `<cwd>/.mcp.json` and `<cwd>/.seffle/mcp.json` (disabled by default for security)
    #[arg(long, env = "SEFFLE_TRUST_REPO_MCP", value_parser = clap::builder::BoolishValueParser::new())]
    trust_repo_mcp: bool,

    /// Opt in to activating repo-local `<cwd>/.venv` / `venv` / `.env` interpreters (disabled by default for security)
    #[arg(long, env = "SEFFLE_TRUST_REPO_ENV", value_parser = clap::builder::BoolishValueParser::new())]
    trust_repo_env: bool,

    /// Convenience flag enabling both `--trust-repo-mcp` and `--trust-repo-env` for trusted repositories
    #[arg(long, env = "SEFFLE_TRUST_REPO", value_parser = clap::builder::BoolishValueParser::new())]
    trust_repo: bool,

    /// Fail-closed OS sandbox confinement: off | workspace-write | read-only (Linux Landlock / macOS Seatbelt)
    #[arg(long, env = "SEFFLE_SANDBOX", default_value = "off")]
    sandbox: SandboxMode,

    /// Disable persistent session journaling under `~/.seffle/sessions`
    #[arg(long)]
    no_journal: bool,

    /// Workspace directory
    #[arg(long)]
    cwd: Option<PathBuf>,

    /// Explicit trusted ancestor root for hierarchical `AGENTS.md` / `SKILL.md` discovery across multi-repo workspaces
    #[arg(long, env = "SEFFLE_INSTRUCTION_ROOT")]
    instruction_root: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a single prompt turn and print the result
    Run {
        prompt: String,
        /// Emit structured JSON summary to stdout (ideal for Harbor / automated benchmarks)
        #[arg(long)]
        json: bool,
        /// Resume an existing persisted session by ID before running this prompt
        #[arg(long)]
        resume: Option<String>,
        /// Attach one or more local image files (PNG/JPEG/WebP/GIF) to the prompt
        #[arg(long = "image")]
        images: Vec<PathBuf>,
    },
    /// Start an interactive multi-turn CLI session
    Chat {
        /// Resume an existing persisted session by ID
        #[arg(long)]
        resume: Option<String>,
    },
    /// Open an interactive direct REPL session (no LLM calls; useful for testing helpers/ctx/jobs)
    Repl,
    /// List persisted sessions stored in the local session journal
    Sessions,
    /// Start the native Seffle JSON-RPC 2.0 daemon (stdio by default, --socket unix path, or authenticated TCP with --listen)
    Daemon {
        #[arg(long)]
        listen: Option<String>,
        /// Unix domain socket path (Unix only; preferred over TCP for local clients)
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Authentication token for TCP mode (auto-generated if omitted)
        #[arg(long, env = "SEFFLE_DAEMON_TOKEN")]
        token: Option<String>,
    },
    /// Start the Agent Client Protocol (ACP) JSON-RPC 2.0 stdio server
    Acp,
    /// Run a head-to-head benchmark suite comparing Seffle modes and/or Codex CLI
    Bench {
        #[arg(long, default_value = "benchmarks/sample_suite.json")]
        suite: PathBuf,
        /// Comma-separated runners: seffle:python,seffle:python+grouped,seffle:bash,seffle:js,codex
        #[arg(long, value_delimiter = ',', default_values_t = vec!["seffle:python".to_string(), "codex".to_string()])]
        runners: Vec<String>,
        /// Optional path to save JSON benchmark report
        #[arg(long)]
        out: Option<PathBuf>,
        /// Optional directory to save full per-task rollouts (for SFT/RL trajectory harvesting)
        #[arg(long)]
        save_rollouts: Option<PathBuf>,
    },
    /// Export saved benchmark rollouts into ChatML/OpenAI SFT JSONL for local QLoRA/TRL/Unsloth training
    ExportSft {
        /// Directory containing saved rollout JSON files (produced by `seffle bench --save-rollouts`)
        #[arg(long = "in")]
        input_dir: PathBuf,
        /// Output JSONL file path
        #[arg(long)]
        out: PathBuf,
        /// Include only verified passing rollouts without errors (rejection-sampled SFT)
        #[arg(long)]
        only_passed: bool,
        /// Optional maximum inspection rounds filter (e.g. 6 to train on concise trajectories)
        #[arg(long)]
        max_rounds: Option<usize>,
    },
    /// Inspect resolved authentication mode and endpoint (never prints secrets)
    AuthStatus,
    /// Check local environment health (auth, REPL runtimes, ripgrep, PTY support, MCP configs)
    Doctor,
    /// Internal loopback bridge client invoked by Bash REPL helper functions
    #[command(name = "_bridge-call", hide = true)]
    BridgeCall {
        method: String,
        /// Optional JSON object payload
        payload: Option<String>,
        /// Read raw patch text from stdin into `{"patch": ...}`
        #[arg(long)]
        patch_stdin: bool,
        /// Key=value arguments (repeatable)
        #[arg(long = "arg")]
        args: Vec<String>,
    },
}

/// Multi-provider routing client: routes `claude*` models to Anthropic Messages API and OpenAI/Codex
/// models to OpenAI Responses API, allowing seamless mid-session model switching over canonical `ContextItem` IR!
struct MultiProviderClient {
    preference: ProviderPreference,
    openai: Option<Arc<OpenAiResponsesClient>>,
    anthropic: Option<Arc<AnthropicMessagesClient>>,
}

#[async_trait::async_trait]
impl ModelClient for MultiProviderClient {
    async fn complete(
        &self,
        req: ModelRequest,
        stream_tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    ) -> Result<ModelTurnOutput> {
        let use_anthropic = match self.preference {
            ProviderPreference::Anthropic => true,
            ProviderPreference::OpenAi => false,
            ProviderPreference::Auto => req.model.to_ascii_lowercase().starts_with("claude"),
        };
        if use_anthropic {
            let client = self.anthropic.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "model '{}' requires Anthropic credentials (set ANTHROPIC_API_KEY)",
                    req.model
                )
            })?;
            client.complete(req, stream_tx).await
        } else {
            let client = self.openai.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "model '{}' requires OpenAI/Codex credentials (login with `codex` or set OPENAI_API_KEY)",
                    req.model
                )
            })?;
            client.complete(req, stream_tx).await
        }
    }
}

fn build_config(cli: &Cli) -> Result<SeffleConfig> {
    let mut cfg = SeffleConfig::default();
    cfg.provider = cli.provider;
    cfg.model = cli.model.clone();
    cfg.context_limit_tokens = model_context_limit(&cfg.model);
    cfg.reasoning_effort = cli.reasoning_effort.clone();
    cfg.verbosity = cli.verbosity.clone();
    cfg.repl_mode = cli.mode;
    cfg.prompt_profile = cli.prompt_profile;
    cfg.tool_format = cli.tool_format;
    cfg.wire_api = cli.wire_api;
    cfg.auth = cli.auth;
    cfg.auth_file = cli.auth_file.clone();
    cfg.base_url = cli.base_url.clone().or(cfg.base_url);
    cfg.trajectory_path = cli.trajectory.clone().or(cfg.trajectory_path);
    cfg.trust_repo_mcp = cli.trust_repo || cli.trust_repo_mcp;
    cfg.trust_repo_env = cli.trust_repo || cli.trust_repo_env;
    cfg.sandbox_mode = cli.sandbox;
    if cli.no_journal {
        cfg.journal_dir = None;
    }
    if let Some(cwd) = &cli.cwd {
        let abs = if cwd.is_absolute() {
            cwd.clone()
        } else {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(cwd)
        };
        cfg.cwd = std::fs::canonicalize(&abs).unwrap_or(abs);
    } else if let Ok(canon) = std::fs::canonicalize(&cfg.cwd) {
        cfg.cwd = canon;
    }
    cfg.instruction_root = cli.instruction_root.clone().or(cfg.instruction_root);
    if let Some(root) = &cfg.instruction_root {
        let validated = seffle::prompt::resolve_instruction_root(&cfg.cwd, Some(root))?;
        cfg.instruction_root = Some(validated);
    }
    cfg.explicit_mcp_config = cli.mcp_config.clone();
    cfg.mcp_servers =
        discover_mcp_servers_opts(&cfg.cwd, cli.mcp_config.as_deref(), cfg.trust_repo_mcp);
    Ok(cfg)
}

fn build_model(cfg: &SeffleConfig) -> Result<Arc<dyn ModelClient>> {
    let anthropic_url = match cfg.provider {
        ProviderPreference::Anthropic => cfg.base_url.as_deref(),
        _ => None,
    };
    let anthropic = AnthropicMessagesClient::from_env(anthropic_url)
        .ok()
        .map(Arc::new);
    let openai = resolve_auth_with_wire_api(
        cfg.auth,
        cfg.auth_file.as_deref(),
        cfg.base_url.as_deref(),
        cfg.wire_api,
    )
    .and_then(|creds| OpenAiResponsesClient::new_with_wire_api(creds, cfg.wire_api))
    .ok()
    .map(Arc::new);

    match cfg.provider {
        ProviderPreference::Anthropic => {
            let c = anthropic.ok_or_else(|| {
                anyhow::anyhow!("Anthropic provider requested but ANTHROPIC_API_KEY is not set")
            })?;
            Ok(c)
        }
        ProviderPreference::OpenAi => {
            let creds = resolve_auth_with_wire_api(
                cfg.auth,
                cfg.auth_file.as_deref(),
                cfg.base_url.as_deref(),
                cfg.wire_api,
            )?;
            Ok(Arc::new(OpenAiResponsesClient::new_with_wire_api(
                creds,
                cfg.wire_api,
            )?))
        }
        ProviderPreference::Auto => {
            if openai.is_none() && anthropic.is_none() {
                // Surface the standard OpenAI/Codex auth error with helpful hint.
                let err = resolve_auth_with_wire_api(
                    cfg.auth,
                    cfg.auth_file.as_deref(),
                    cfg.base_url.as_deref(),
                    cfg.wire_api,
                )
                .err()
                .unwrap_or_else(|| anyhow::anyhow!("no provider credentials found"));
                return Err(err);
            }
            Ok(Arc::new(MultiProviderClient {
                preference: ProviderPreference::Auto,
                openai,
                anthropic,
            }))
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(io::stderr)
        .init();

    let cli = Cli::parse();

    // Fast path for Bash REPL `_bridge-call` (avoids any auth/config overhead).
    if let Commands::BridgeCall {
        method,
        payload,
        patch_stdin,
        args,
    } = cli.command
    {
        return run_bridge_call(&method, payload.as_deref(), patch_stdin, &args).await;
    }

    let cfg = build_config(&cli)?;

    match cli.command {
        Commands::BridgeCall { .. } => unreachable!(),
        Commands::AuthStatus => {
            let mut any_ok = false;
            match resolve_auth(cfg.auth, cfg.auth_file.as_deref(), cfg.base_url.as_deref()) {
                Ok(creds) => {
                    any_ok = true;
                    println!("openai_auth : {}", creds.mode_label());
                    println!("openai_url  : {}", creds.endpoint());
                    println!("account_id  : {}", creds.account_id().unwrap_or("(none)"));
                }
                Err(e) => {
                    println!("openai_auth : not configured ({e})");
                }
            }
            if std::env::var("ANTHROPIC_API_KEY")
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false)
            {
                any_ok = true;
                let base = std::env::var("ANTHROPIC_BASE_URL")
                    .unwrap_or_else(|_| "https://api.anthropic.com".to_string());
                println!("anthropic   : api-key ({base}/v1/messages)");
            } else {
                println!("anthropic   : not configured (set ANTHROPIC_API_KEY)");
            }
            if !any_ok {
                std::process::exit(1);
            }
        }
        Commands::Doctor => {
            run_doctor(&cfg);
        }
        Commands::Sessions => {
            let journal = seffle::daemon::SessionJournal::new(cfg.journal_dir.clone());
            let list = journal.list();
            if list.is_empty() {
                println!("No persisted sessions found.");
            } else {
                for s in list {
                    println!(
                        "{}  [{} | {} | {} blocks]  {}  — {}",
                        s.session_id,
                        s.model,
                        s.repl_mode.as_str(),
                        s.block_count,
                        s.cwd.display(),
                        s.preview
                    );
                }
            }
        }
        Commands::Repl => {
            run_direct_repl(cfg).await?;
        }
        Commands::Run {
            prompt,
            json: emit_json,
            resume,
            images,
        } => {
            let attachments = load_image_attachments(&images)?;
            let model = build_model(&cfg)?;
            let mgr = Arc::new(SessionManager::new(cfg.clone(), model));
            let info = if let Some(sid) = resume {
                mgr.load_session(&sid, cli.cwd.clone(), &[]).await?
            } else {
                mgr.create_session(cfg).await?
            };
            // Cancel active turn & clean up child subagents/background jobs cleanly on SIGINT or SIGTERM!
            let mgr_sig = mgr.clone();
            let sid_sig = info.session_id.clone();
            let sig_task = tokio::spawn(async move {
                #[cfg(unix)]
                {
                    let mut term = tokio::signal::unix::signal(
                        tokio::signal::unix::SignalKind::terminate(),
                    )
                    .ok();
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = async {
                            if let Some(ref mut t) = term {
                                t.recv().await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        } => {}
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = tokio::signal::ctrl_c().await;
                }
                let _ = mgr_sig.cancel(&sid_sig).await;
            });
            let repl_mode = info.repl_mode;
            let prompt_res = if emit_json {
                mgr.prompt_with_images(&info.session_id, &prompt, attachments, None)
                    .await
            } else {
                let (tx, rx) = mpsc::unbounded_channel();
                let printer = tokio::spawn(print_cli_events(rx, repl_mode));
                let s = mgr
                    .prompt_with_images(&info.session_id, &prompt, attachments, Some(tx))
                    .await;
                let _ = printer.await;
                s
            };
            sig_task.abort();
            // ALWAYS close session (killing background jobs & REPL tree) even on LLM/runtime error!
            mgr.close_session(&info.session_id).await;
            let summary = prompt_res?;
            if emit_json {
                println!("{}", serde_json::to_string(&summary)?);
            } else {
                eprintln!(
                    "\n[seffle done ({:?}): {} steps, {} repl calls, {} rewinds, {}ms | in={} (uncached={}, cached={:.0}%), out={}]",
                    summary.stop_reason,
                    summary.steps,
                    summary.repl_calls,
                    summary.rewinds,
                    summary.duration_ms,
                    summary.turn_usage.input_tokens,
                    summary.turn_usage.uncached_input_tokens(),
                    summary.turn_usage.cache_hit_ratio() * 100.0,
                    summary.turn_usage.output_tokens,
                );
            }
        }
        Commands::Chat { resume } => {
            let model = build_model(&cfg)?;
            let mgr = SessionManager::new(cfg.clone(), model);
            let info = if let Some(sid) = resume {
                mgr.load_session(&sid, cli.cwd.clone(), &[]).await?
            } else {
                mgr.create_session(cfg).await?
            };
            let repl_mode = info.repl_mode;
            eprintln!(
                "Seffle chat ready (session={}, mode={}, model={}). Ctrl-D or /exit to quit.",
                info.session_id,
                info.repl_mode.as_str(),
                info.model
            );
            let stdin = io::stdin();
            let mut line = String::new();
            loop {
                eprint!("\nseffle> ");
                let _ = io::stderr().flush();
                line.clear();
                if stdin.lock().read_line(&mut line)? == 0 {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == "/exit" || trimmed == "/quit" {
                    break;
                }
                if trimmed == "/stats" {
                    let stats = mgr.context_stats(&info.session_id).await?;
                    println!("{}", serde_json::to_string_pretty(&stats)?);
                    continue;
                }
                let (tx, rx) = mpsc::unbounded_channel();
                let printer = tokio::spawn(print_cli_events(rx, repl_mode));
                let res = mgr.prompt(&info.session_id, trimmed, Some(tx)).await;
                let _ = printer.await;
                match res {
                    Ok(summary) => {
                        eprintln!(
                            "\n[steps={}, repl={}, rewinds={}, {}ms | in={} (uncached={}), out={}]",
                            summary.steps,
                            summary.repl_calls,
                            summary.rewinds,
                            summary.duration_ms,
                            summary.turn_usage.input_tokens,
                            summary.turn_usage.uncached_input_tokens(),
                            summary.turn_usage.output_tokens,
                        );
                    }
                    Err(e) => {
                        eprintln!("\n[error] {e:#}");
                    }
                }
            }
            mgr.close_session(&info.session_id).await;
        }
        Commands::Daemon {
            listen,
            socket,
            token,
        } => {
            let model = build_model(&cfg)?;
            let daemon = Arc::new(SeffleDaemon::new(cfg, model, token));
            if let Some(sock_path) = socket {
                #[cfg(unix)]
                {
                    daemon.serve_unix(&sock_path).await?;
                }
                #[cfg(not(unix))]
                {
                    let _ = sock_path;
                    bail!("--socket Unix domain sockets are only supported on Unix");
                }
            } else if let Some(addr) = listen {
                daemon.serve_tcp(&addr).await?;
            } else {
                daemon.serve_stdio().await?;
            }
        }
        Commands::Acp => {
            let model = build_model(&cfg)?;
            let server = Arc::new(AcpServer::new(cfg, model));
            server.serve_stdio().await?;
        }
        Commands::Bench {
            suite,
            runners,
            out,
            save_rollouts,
        } => {
            let model = build_model(&cfg)?;
            let results =
                run_suite_opts(&suite, &runners, &cfg, model, save_rollouts.as_deref()).await?;
            if let Some(out_path) = out {
                std::fs::write(&out_path, serde_json::to_string_pretty(&results)?)?;
                eprintln!("Saved benchmark JSON to {}", out_path.display());
            }
        }
        Commands::ExportSft {
            input_dir,
            out,
            only_passed,
            max_rounds,
        } => {
            let stats = export_sft_dataset(&input_dir, &out, only_passed, max_rounds)?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
    }

    Ok(())
}

/// Client side of Bash REPL's ephemeral authenticated HostBridge (`seffle _bridge-call`).
async fn run_bridge_call(
    method: &str,
    payload: Option<&str>,
    patch_stdin: bool,
    args: &[String],
) -> Result<()> {
    let addr = std::env::var("SEFFLE_BRIDGE_ADDR")
        .context("SEFFLE_BRIDGE_ADDR not set (only valid inside a Seffle Bash REPL eval)")?;
    let token = std::env::var("SEFFLE_BRIDGE_TOKEN")
        .context("SEFFLE_BRIDGE_TOKEN not set")?;

    let mut params: Value = if let Some(raw) = payload {
        serde_json::from_str(raw).with_context(|| format!("invalid JSON payload: {raw}"))?
    } else {
        Value::Object(Map::new())
    };

    if patch_stdin {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        if let Some(obj) = params.as_object_mut() {
            obj.insert("patch".to_string(), Value::String(buf));
        }
    }

    if let Some(obj) = params.as_object_mut() {
        for kv in args {
            let Some((k, v)) = kv.split_once('=') else {
                continue;
            };
            if v.is_empty() {
                continue;
            }
            match k {
                "job_id" => {
                    obj.insert("job_ids".to_string(), json!([v]));
                }
                "agent_id" => {
                    obj.insert("agent_ids".to_string(), json!([v]));
                }
                "inherit_prefix" => {
                    obj.insert("inherit_prefix".to_string(), Value::Bool(v == "true" || v == "1"));
                }
                "arguments" => {
                    let parsed = serde_json::from_str::<Value>(v)
                        .unwrap_or_else(|_| Value::String(v.to_string()));
                    obj.insert("arguments".to_string(), parsed);
                }
                _ => {
                    obj.insert(k.to_string(), Value::String(v.to_string()));
                }
            }
        }
    }

    let mut stream = TcpStream::connect(&addr)
        .await
        .with_context(|| format!("failed connecting to Seffle bridge at {addr}"))?;
    let frame = json!({
        "token": token,
        "method": method,
        "params": params
    });
    let mut wire = serde_json::to_string(&frame)?;
    wire.push('\n');
    stream.write_all(wire.as_bytes()).await?;
    stream.flush().await?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let n = reader.read_line(&mut line).await?;
    if n == 0 {
        bail!("Seffle host bridge closed connection");
    }
    let resp: Value = serde_json::from_str(line.trim())?;
    if let Some(err) = resp.get("error").and_then(|v| v.as_str()) {
        eprintln!("{err}");
        std::process::exit(1);
    }
    let result = resp.get("result").cloned().unwrap_or(Value::Null);
    match result {
        Value::String(s) => println!("{s}"),
        other => println!("{}", serde_json::to_string_pretty(&other)?),
    }
    Ok(())
}

fn load_image_attachments(paths: &[PathBuf]) -> Result<Vec<ImageAttachment>> {
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let bytes = std::fs::read(p)
            .with_context(|| format!("failed reading image attachment {}", p.display()))?;
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mime_type = match ext.as_str() {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "webp" => "image/webp",
            "gif" => "image/gif",
            _ => "image/png",
        };
        let data_base64 = base64::engine::general_purpose::STANDARD.encode(bytes);
        out.push(ImageAttachment {
            mime_type: mime_type.to_string(),
            data_base64,
        });
    }
    Ok(out)
}

fn check_bin(cmd: &str, args: &[&str]) -> String {
    match std::process::Command::new(cmd).args(args).output() {
        Ok(o) if o.status.success() => {
            let line = String::from_utf8_lossy(&o.stdout);
            let first = line
                .lines()
                .next()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("ok");
            format!("ok ({})", first.trim())
        }
        Ok(_) => "found (non-zero version exit)".to_string(),
        Err(_) => "missing".to_string(),
    }
}

fn run_doctor(cfg: &SeffleConfig) {
    println!("Seffle v{} doctor", env!("CARGO_PKG_VERSION"));
    println!("  cwd         : {}", cfg.cwd.display());
    println!("  model       : {} (provider={:?}, tool_format={:?})", cfg.model, cfg.provider, cfg.tool_format);
    let env = seffle::workspace::DetectedEnv::detect(&cfg.cwd);
    println!("  project_env : {}", env.label.as_deref().unwrap_or("(none detected)"));
    match resolve_auth(cfg.auth, cfg.auth_file.as_deref(), cfg.base_url.as_deref()) {
        Ok(c) => println!("  openai_auth : {} ({})", c.mode_label(), c.endpoint()),
        Err(_) => println!("  openai_auth : not configured"),
    }
    let has_anthropic = std::env::var("ANTHROPIC_API_KEY")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);
    println!("  anthropic   : {}", if has_anthropic { "configured (ANTHROPIC_API_KEY)" } else { "not configured" });
    println!("  python3     : {}", check_bin("python3", &["--version"]));
    println!("  node        : {}", check_bin("node", &["--version"]));
    println!("  bash        : {}", check_bin("bash", &["--version"]));
    println!("  ripgrep(rg) : {}", check_bin("rg", &["--version"]));
    #[cfg(target_os = "linux")]
    println!("  pty(script) : {}", check_bin("script", &["--version"]));
    #[cfg(target_os = "macos")]
    println!(
        "  pty(script) : {}",
        if std::path::Path::new("/usr/bin/script").is_file() {
            "ok (/usr/bin/script)"
        } else {
            "missing"
        }
    );
    println!("  sandbox     : {}", seffle::sandbox::backend_status());
    if let Some(root) = &cfg.instruction_root {
        println!("  instr_root  : {}", root.display());
    }
    let instructions =
        seffle::prompt::discover_instruction_files_opts(&cfg.cwd, cfg.instruction_root.as_deref());
    println!(
        "  instructions: {}",
        if instructions.is_empty() {
            "(none discovered)".to_string()
        } else {
            instructions
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    let skills = seffle::prompt::discover_skills_opts(&cfg.cwd, cfg.instruction_root.as_deref());
    println!(
        "  skills      : {}",
        if skills.is_empty() {
            "(none discovered)".to_string()
        } else {
            skills
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    println!(
        "  mcp_servers : {}",
        if cfg.mcp_servers.is_empty() {
            "(none discovered)".to_string()
        } else {
            cfg.mcp_servers
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    println!(
        "  journal_dir : {}",
        cfg.journal_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(disabled)".to_string())
    );
}

async fn run_direct_repl(cfg: SeffleConfig) -> Result<()> {
    struct NoopModel;
    #[async_trait::async_trait]
    impl ModelClient for NoopModel {
        async fn complete(
            &self,
            _req: ModelRequest,
            _tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
        ) -> Result<ModelTurnOutput> {
            anyhow::bail!("direct REPL mode does not call an LLM")
        }
    }

    let mode = cfg.repl_mode;
    let mut session = AgentSession::create(cfg, Arc::new(NoopModel)).await?;
    eprintln!(
        "Seffle direct REPL (mode={}, cwd={}). Enter code lines; Ctrl-D to exit.",
        session.config.repl_mode.as_str(),
        session.config.cwd.display()
    );
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        eprint!("repl> ");
        let _ = io::stderr().flush();
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let code = line.trim();
        if code.is_empty() {
            continue;
        }
        let res = session.eval_direct(code, None).await?;
        println!("{}", res.format_for_model(mode, 12_000, None));
    }
    session.shutdown().await;
    Ok(())
}

async fn print_cli_events(mut rx: mpsc::UnboundedReceiver<AgentEvent>, mode: ReplMode) {
    let mut need_nl = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            AgentEvent::TextDelta { delta } => {
                print!("{delta}");
                let _ = io::stdout().flush();
                need_nl = !delta.ends_with('\n');
            }
            AgentEvent::StreamReset => {
                if need_nl {
                    println!();
                    need_nl = false;
                }
                eprintln!("[stream interrupted — retrying]");
            }
            AgentEvent::ReplStarted { step, code, .. } => {
                if need_nl {
                    println!();
                    need_nl = false;
                }
                let first = code.lines().next().unwrap_or("");
                let extra = code.lines().count().saturating_sub(1);
                eprintln!(
                    "\n[repl step {step}] {first}{}",
                    if extra > 0 {
                        format!("  (+{extra} lines)")
                    } else {
                        String::new()
                    }
                );
            }
            AgentEvent::ReplOpObserved { .. } => {}
            AgentEvent::ReplFinished { output, .. } => {
                let preview = output.format_for_model(mode, 600, None);
                eprintln!(
                    "[repl out cell={} {}ms]\n{preview}",
                    output.cell_index, output.duration_ms
                );
            }
            AgentEvent::JobEvent { kind, snapshot, .. } => {
                eprintln!("[job {} {:?}: {}]", snapshot.id, kind, snapshot.command);
            }
            AgentEvent::JobOutputChunk { .. } => {}
            AgentEvent::SubagentEvent { kind, snapshot, .. } => {
                eprintln!("[subagent {} {:?}]", snapshot.id, kind);
            }
            AgentEvent::ContextRewound { report } => {
                eprintln!(
                    "[ctx rewind -> {}: kept {} prefix blocks, collapsed {}, net freed ~{} tok]",
                    report.target_label,
                    report.preserved_prefix_blocks,
                    report.collapsed_blocks,
                    report.net_tokens_freed
                );
            }
            AgentEvent::YieldWaiting { spec } => {
                eprintln!(
                    "[yielding on jobs={:?} agents={:?} mcp={:?} (regex={:?})]",
                    spec.job_ids, spec.agent_ids, spec.mcp_ids, spec.until_regex
                );
            }
            AgentEvent::YieldWoke { result } => {
                eprintln!(
                    "[woke via {} in {}ms]",
                    result.triggered_by, result.elapsed_ms
                );
            }
            AgentEvent::SteeringInjected { text } => {
                eprintln!("[steering injected: {text}]");
            }
            AgentEvent::ReasoningDelta { .. } | AgentEvent::TurnCompleted { .. } => {}
        }
    }
    if need_nl {
        println!();
    }
}
