use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PromptProfile {
    #[default]
    Default,
    /// Opt-in advisory grouped-reads guidance for multi-file code review & inspection workloads
    /// (keeps raw source in REPL variables and targets ~5-7 inspection rounds).
    GroupedReads,
}

impl PromptProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            PromptProfile::Default => "default",
            PromptProfile::GroupedReads => "grouped-reads",
        }
    }
}

impl std::str::FromStr for PromptProfile {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "default" | "standard" => Ok(PromptProfile::Default),
            "grouped-reads" | "grouped" | "review" => Ok(PromptProfile::GroupedReads),
            other => Err(format!(
                "unknown prompt profile '{other}' (expected default, grouped-reads)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReplMode {
    Python,
    Bash,
    Js,
}

impl ReplMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            ReplMode::Python => "python",
            ReplMode::Bash => "bash",
            ReplMode::Js => "js",
        }
    }
}

impl std::str::FromStr for ReplMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "python" | "py" => Ok(ReplMode::Python),
            "bash" | "sh" | "shell" => Ok(ReplMode::Bash),
            "js" | "node" | "ts" | "javascript" => Ok(ReplMode::Js),
            other => Err(format!(
                "unknown repl mode '{other}' (expected python, bash, js)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolFormat {
    /// Automatically uses freeform `custom` on OpenAI GPT-5/GPT-6/Codex models and JSON `function` elsewhere.
    Auto,
    /// Standard JSON function tool (`{ "code": "..." }`).
    Function,
    /// OpenAI Responses API freeform custom tool (raw code without JSON escaping).
    Custom,
}

impl std::str::FromStr for ToolFormat {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(ToolFormat::Auto),
            "function" | "json" => Ok(ToolFormat::Function),
            "custom" | "freeform" => Ok(ToolFormat::Custom),
            other => Err(format!(
                "unknown tool format '{other}' (expected auto, function, custom)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderPreference {
    Auto,
    OpenAi,
    Anthropic,
}

impl std::str::FromStr for ProviderPreference {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(ProviderPreference::Auto),
            "openai" | "codex" => Ok(ProviderPreference::OpenAi),
            "anthropic" | "claude" => Ok(ProviderPreference::Anthropic),
            other => Err(format!(
                "unknown provider '{other}' (expected auto, openai, anthropic)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WireApi {
    /// Automatically uses `/responses` for OpenAI/Codex hosts and `/chat/completions` for local
    /// or custom OpenAI-compatible servers (vLLM, SGLang, Ollama, llama.cpp, mlx_lm).
    #[default]
    Auto,
    Responses,
    ChatCompletions,
}

impl std::str::FromStr for WireApi {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(WireApi::Auto),
            "responses" | "response" => Ok(WireApi::Responses),
            "chat-completions" | "chat" | "completions" => Ok(WireApi::ChatCompletions),
            other => Err(format!(
                "unknown wire api '{other}' (expected auto, responses, chat-completions)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AuthPreference {
    Auto,
    Codex,
    ApiKey,
}

impl std::str::FromStr for AuthPreference {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(AuthPreference::Auto),
            "codex" | "chatgpt" | "oauth" => Ok(AuthPreference::Codex),
            "api-key" | "apikey" | "api" => Ok(AuthPreference::ApiKey),
            other => Err(format!(
                "unknown auth mode '{other}' (expected auto, codex, api-key)"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "transport", rename_all = "lowercase")]
pub enum McpTransportConfig {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: HashMap<String, String>,
    },
    Http {
        url: String,
        #[serde(default)]
        headers: HashMap<String, String>,
    },
    Sse {
        url: String,
        #[serde(default)]
        headers: HashMap<String, String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct McpServerConfig {
    pub name: String,
    pub transport: McpTransportConfig,
}

impl McpServerConfig {
    /// Parse a single MCP server JSON entry from ACP, daemon JSON-RPC, or `.mcp.json` formats.
    /// Supports:
    /// - Stdio: `{ name?, command, args?, env? }` (where `env` may be object or `[{name, value}]`)
    /// - Streamable HTTP: `{ name?, type: "http"|"streamable-http", url, headers? }`
    /// - Legacy SSE: `{ name?, type: "sse", url, headers? }`
    pub fn from_json_value(fallback_name: Option<&str>, v: &Value) -> Option<Self> {
        let name = v
            .get("name")
            .and_then(|x| x.as_str())
            .or(fallback_name)
            .filter(|s| !s.is_empty())?
            .to_string();

        let explicit_type = v
            .get("type")
            .or_else(|| v.get("transport"))
            .and_then(|x| x.as_str())
            .map(|s| s.to_ascii_lowercase());

        if let Some(url) = v.get("url").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
            let headers = parse_kv_map(v.get("headers"));
            let transport = match explicit_type.as_deref() {
                Some("sse") => McpTransportConfig::Sse {
                    url: url.to_string(),
                    headers,
                },
                _ => McpTransportConfig::Http {
                    url: url.to_string(),
                    headers,
                },
            };
            return Some(Self { name, transport });
        }

        if let Some(command) = v
            .get("command")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
        {
            let args = v
                .get("args")
                .and_then(|x| x.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|item| item.as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let env = parse_kv_map(v.get("env"));
            return Some(Self {
                name,
                transport: McpTransportConfig::Stdio {
                    command: command.to_string(),
                    args,
                    env,
                },
            });
        }

        None
    }
}

fn parse_kv_map(v: Option<&Value>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(val) = v else {
        return map;
    };
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                map.insert(k.clone(), s.to_string());
            }
        }
    } else if let Some(arr) = val.as_array() {
        // ACP encodes env/headers as `[{"name": "...", "value": "..."}]`
        for item in arr {
            if let (Some(k), Some(v)) = (
                item.get("name").and_then(|x| x.as_str()),
                item.get("value").and_then(|x| x.as_str()),
            ) {
                map.insert(k.to_string(), v.to_string());
            }
        }
    }
    map
}

/// Load MCP servers from a JSON config file supporting both standard
/// `{ "mcpServers": { "<name>": { ... } } }` maps and arrays `[ { "name": "...", ... } ]`.
pub fn load_mcp_config_file(path: &Path) -> Vec<McpServerConfig> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    parse_mcp_servers_value(&val)
}

pub fn parse_mcp_servers_value(val: &Value) -> Vec<McpServerConfig> {
    let mut out = Vec::new();
    if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(cfg) = McpServerConfig::from_json_value(None, item) {
                out.push(cfg);
            }
        }
        return out;
    }
    let container = val
        .get("mcpServers")
        .or_else(|| val.get("mcp_servers"))
        .unwrap_or(val);
    if let Some(obj) = container.as_object() {
        for (name, entry) in obj {
            if let Some(cfg) = McpServerConfig::from_json_value(Some(name), entry) {
                out.push(cfg);
            }
        }
    } else if let Some(arr) = container.as_array() {
        for item in arr {
            if let Some(cfg) = McpServerConfig::from_json_value(None, item) {
                out.push(cfg);
            }
        }
    }
    out
}

/// Resolve the current user's home directory without external platform crates.
pub fn home_dir() -> Option<PathBuf> {
    if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(h));
    }
    #[cfg(windows)]
    {
        if let Some(h) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(h));
        }
        if let (Some(drive), Some(path)) = (std::env::var_os("HOMEDRIVE"), std::env::var_os("HOMEPATH")) {
            let mut full = PathBuf::from(drive);
            full.push(path);
            return Some(full);
        }
    }
    None
}

/// Sensitive harness environment variables scrubbed from child REPL, job, and MCP subprocesses.
pub const SCRUBBED_CHILD_ENV_KEYS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "CODEX_API_KEY",
    "SEFFLE_DAEMON_TOKEN",
];

/// Discover MCP servers with trust-first precedence:
/// 1. `<cwd>/.mcp.json` and `<cwd>/.seffle/mcp.json` — ONLY loaded when `trust_repo_mcp == true`
///    (prevents arbitrary command execution from untrusted cloned repos).
/// 2. `~/.seffle/mcp.json` — user config ALWAYS overrides repo entries of the same name.
/// 3. Explicit `--mcp-config` — highest precedence when supplied by the user.
pub fn discover_mcp_servers_opts(
    cwd: &Path,
    explicit_config: Option<&Path>,
    trust_repo_mcp: bool,
) -> Vec<McpServerConfig> {
    let mut paths = Vec::new();
    if trust_repo_mcp {
        paths.push(cwd.join(".mcp.json"));
        paths.push(cwd.join(".seffle").join("mcp.json"));
    }
    if let Some(home) = home_dir() {
        paths.push(home.join(".seffle").join("mcp.json"));
    }
    if let Some(p) = explicit_config {
        paths.push(p.to_path_buf());
    }

    let mut by_name: HashMap<String, McpServerConfig> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for p in paths {
        if !p.is_file() {
            continue;
        }
        for cfg in load_mcp_config_file(&p) {
            if !by_name.contains_key(&cfg.name) {
                order.push(cfg.name.clone());
            }
            by_name.insert(cfg.name.clone(), cfg);
        }
    }
    order
        .into_iter()
        .filter_map(|k| by_name.remove(&k))
        .collect()
}

/// Safe default MCP discovery: loads `~/.seffle/mcp.json` and explicit `--mcp-config`,
/// ignoring untrusted repo `.mcp.json` unless `discover_mcp_servers_opts(..., true)` is called.
pub fn discover_mcp_servers(cwd: &Path, explicit_config: Option<&Path>) -> Vec<McpServerConfig> {
    discover_mcp_servers_opts(cwd, explicit_config, false)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeffleConfig {
    pub provider: ProviderPreference,
    pub model: String,
    pub reasoning_effort: Option<String>,
    pub verbosity: Option<String>,
    pub repl_mode: ReplMode,
    pub prompt_profile: PromptProfile,
    pub tool_format: ToolFormat,
    pub wire_api: WireApi,
    pub auth: AuthPreference,
    pub auth_file: Option<PathBuf>,
    pub base_url: Option<String>,
    pub cwd: PathBuf,
    /// Optional explicit trusted ancestor root for hierarchical `AGENTS.md` / `SKILL.md` discovery
    /// across workspaces containing multiple Git repos or worktrees (Issue #2).
    pub instruction_root: Option<PathBuf>,
    pub context_limit_tokens: usize,
    pub soft_compact_ratio: f32,
    pub hard_compact_ratio: f32,
    pub max_output_chars: usize,
    pub default_eval_timeout_ms: u64,
    pub max_steps_per_turn: usize,
    pub max_subagent_depth: usize,
    pub sandbox_mode: crate::sandbox::SandboxMode,
    pub sandbox_writes_to_cwd: bool,
    pub trust_repo_mcp: bool,
    pub trust_repo_env: bool,
    pub journal_dir: Option<PathBuf>,
    pub trajectory_path: Option<PathBuf>,
    pub explicit_mcp_config: Option<PathBuf>,
    pub mcp_servers: Vec<McpServerConfig>,
}

/// Conservative context window limits per model family so soft/hard compaction triggers accurately.
pub fn model_context_limit(model: &str) -> usize {
    let m = model.to_ascii_lowercase();
    if m.starts_with("claude") {
        let legacy_200k = m.contains("claude-3")
            || m.contains("haiku-4-5")
            || m.contains("haiku-4.5")
            || m.contains("4-0")
            || m.contains("4-1")
            || m.contains("4.0")
            || m.contains("4.1");
        if legacy_200k { 200_000 } else { 1_000_000 }
    } else if m.starts_with("gpt-5") || m.starts_with("gpt-6") || m.contains("codex") {
        256_000
    } else {
        128_000
    }
}

impl Default for SeffleConfig {
    fn default() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let model = std::env::var("SEFFLE_MODEL").unwrap_or_else(|_| "gpt-6.2-sol".to_string());
        let context_limit_tokens = model_context_limit(&model);
        let journal_dir = home_dir().map(|h| h.join(".seffle").join("sessions"));
        let trust_repo = std::env::var("SEFFLE_TRUST_REPO")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let sandbox_mode = std::env::var("SEFFLE_SANDBOX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(crate::sandbox::SandboxMode::DangerFullAccess);
        let prompt_profile = std::env::var("SEFFLE_PROMPT_PROFILE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(PromptProfile::Default);
        let wire_api = std::env::var("SEFFLE_WIRE_API")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(WireApi::Auto);
        Self {
            provider: ProviderPreference::Auto,
            model,
            reasoning_effort: std::env::var("SEFFLE_REASONING_EFFORT").ok(),
            verbosity: std::env::var("SEFFLE_VERBOSITY").ok(),
            repl_mode: ReplMode::Python,
            prompt_profile,
            tool_format: ToolFormat::Auto,
            wire_api,
            auth: AuthPreference::Auto,
            auth_file: std::env::var("SEFFLE_AUTH_FILE").ok().map(PathBuf::from),
            base_url: std::env::var("SEFFLE_BASE_URL").ok(),
            cwd,
            instruction_root: std::env::var("SEFFLE_INSTRUCTION_ROOT")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from),
            context_limit_tokens,
            soft_compact_ratio: 0.78,
            hard_compact_ratio: 0.90,
            max_output_chars: 12_000,
            default_eval_timeout_ms: 45_000,
            max_steps_per_turn: 64,
            max_subagent_depth: 2,
            sandbox_mode,
            sandbox_writes_to_cwd: false,
            trust_repo_mcp: trust_repo
                || std::env::var("SEFFLE_TRUST_REPO_MCP")
                    .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                    .unwrap_or(false),
            trust_repo_env: trust_repo
                || std::env::var("SEFFLE_TRUST_REPO_ENV")
                    .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                    .unwrap_or(false),
            journal_dir,
            trajectory_path: std::env::var("SEFFLE_TRAJECTORY").ok().map(PathBuf::from),
            explicit_mcp_config: None,
            mcp_servers: Vec::new(),
        }
    }
}
