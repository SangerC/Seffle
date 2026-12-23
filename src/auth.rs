use crate::config::{AuthPreference, WireApi};
use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

pub const CODEX_RESPONSES_URL: &str = "https://chatgpt.com/backend-api/codex/responses";
pub const OPENAI_RESPONSES_URL: &str = "https://api.openai.com/v1/responses";
pub const OPENAI_OAUTH_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
pub const CODEX_OAUTH_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";

#[derive(Clone, Serialize, Deserialize)]
pub struct CodexAuthFile {
    #[serde(default)]
    pub auth_mode: Option<String>,
    #[serde(rename = "OPENAI_API_KEY", default)]
    pub openai_api_key: Option<String>,
    #[serde(default)]
    pub tokens: Option<CodexTokens>,
    #[serde(default)]
    pub last_refresh: Option<DateTime<Utc>>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct CodexTokens {
    #[serde(default)]
    pub id_token: Option<String>,
    pub access_token: String,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default)]
    pub account_id: Option<String>,
}

#[derive(Clone)]
pub enum AuthCredentials {
    CodexChatGpt {
        access_token: String,
        refresh_token: Option<String>,
        account_id: Option<String>,
        auth_file: PathBuf,
        endpoint: String,
    },
    ApiKey {
        api_key: String,
        endpoint: String,
    },
}

impl std::fmt::Debug for AuthCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthCredentials::CodexChatGpt {
                account_id,
                auth_file,
                endpoint,
                ..
            } => f
                .debug_struct("CodexChatGpt")
                .field("account_id", account_id)
                .field("auth_file", auth_file)
                .field("endpoint", endpoint)
                .field("access_token", &"[REDACTED]")
                .finish(),
            AuthCredentials::ApiKey { endpoint, .. } => f
                .debug_struct("ApiKey")
                .field("endpoint", endpoint)
                .field("api_key", &"[REDACTED]")
                .finish(),
        }
    }
}

impl AuthCredentials {
    pub fn mode_label(&self) -> &'static str {
        match self {
            AuthCredentials::CodexChatGpt { .. } => "codex-chatgpt-oauth",
            AuthCredentials::ApiKey { .. } => "openai-api-key",
        }
    }

    pub fn endpoint(&self) -> &str {
        match self {
            AuthCredentials::CodexChatGpt { endpoint, .. } => endpoint,
            AuthCredentials::ApiKey { endpoint, .. } => endpoint,
        }
    }

    pub fn bearer_token(&self) -> &str {
        match self {
            AuthCredentials::CodexChatGpt { access_token, .. } => access_token,
            AuthCredentials::ApiKey { api_key, .. } => api_key,
        }
    }

    pub fn account_id(&self) -> Option<&str> {
        match self {
            AuthCredentials::CodexChatGpt { account_id, .. } => account_id.as_deref(),
            AuthCredentials::ApiKey { .. } => None,
        }
    }

    pub fn is_codex_backend(&self) -> bool {
        matches!(self, AuthCredentials::CodexChatGpt { .. })
    }
}

/// Candidate locations for Codex `auth.json` restricted strictly to the current user identity.
pub fn candidate_auth_paths(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(p) = explicit {
        paths.push(p.to_path_buf());
    }
    if let Ok(codex_home) = std::env::var("CODEX_HOME") {
        paths.push(PathBuf::from(codex_home).join("auth.json"));
    }
    if let Some(home) = crate::config::home_dir() {
        paths.push(home.join(".seffle").join("auth.json"));
        paths.push(home.join(".codex").join("auth.json"));
    }
    // WSL convenience: check ONLY the current Windows user's profile (never other users' profiles).
    #[cfg(target_os = "linux")]
    {
        if let Some(win_profile) = current_wsl_windows_profile() {
            let candidate = win_profile.join(".codex").join("auth.json");
            if candidate.is_file() && !paths.contains(&candidate) {
                paths.push(candidate);
            }
        }
    }
    paths
}

#[cfg(target_os = "linux")]
fn current_wsl_windows_profile() -> Option<PathBuf> {
    // Only run inside WSL environments
    if std::env::var_os("WSL_DISTRO_NAME").is_none() && !Path::new("/mnt/c/Users").is_dir() {
        return None;
    }
    // Derive Windows username from explicit env or current WSL username prefix / cmd.exe
    if let Ok(win_user) = std::env::var("SEFFLE_WINDOWS_USER") {
        let p = PathBuf::from("/mnt/c/Users").join(win_user);
        if p.is_dir() {
            return Some(p);
        }
    }
    let cmd_bin = if Path::new("/mnt/c/WINDOWS/system32/cmd.exe").is_file() {
        "/mnt/c/WINDOWS/system32/cmd.exe"
    } else {
        "cmd.exe"
    };
    if let Ok(out) = std::process::Command::new(cmd_bin)
        .args(["/C", "echo", "%USERPROFILE%"])
        .output()
    {
        if out.status.success() {
            let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let bytes = raw.as_bytes();
            if bytes.len() >= 3
                && bytes[0].is_ascii_alphabetic()
                && bytes[1] == b':'
                && (bytes[2] == b'\\' || bytes[2] == b'/')
            {
                let drive = (bytes[0] as char).to_ascii_lowercase();
                let rest = raw[3..].replace('\\', "/");
                let p = PathBuf::from(format!("/mnt/{drive}/{rest}"));
                if p.is_dir() {
                    return Some(p);
                }
            }
        }
    }
    None
}

pub fn is_loopback_base_url(base: &str) -> bool {
    let lower = base.trim().to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
        .unwrap_or(&lower);
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_no_port = if host.starts_with('[') {
        host.split(']').next().unwrap_or(host).trim_start_matches('[')
    } else {
        host.split(':').next().unwrap_or(host)
    };
    matches!(host_no_port, "localhost" | "127.0.0.1" | "::1")
}

pub fn should_use_chat_completions(endpoint: &str, wire_api: WireApi) -> bool {
    match wire_api {
        WireApi::ChatCompletions => true,
        WireApi::Responses => false,
        WireApi::Auto => {
            let lower = endpoint.to_ascii_lowercase();
            if lower.ends_with("/chat/completions") {
                return true;
            }
            if lower.ends_with("/responses") {
                return false;
            }
            // Official OpenAI / Codex hosts speak Responses API; custom/local OpenAI-compatible
            // servers (Ollama, vLLM, SGLang, llama.cpp, mlx_lm) speak Chat Completions by default.
            !(lower.contains("api.openai.com") || lower.contains("chatgpt.com"))
        }
    }
}

fn format_openai_endpoint(base: &str, wire_api: WireApi) -> String {
    let trimmed = base.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") || trimmed.ends_with("/responses") {
        return trimmed.to_string();
    }
    if should_use_chat_completions(trimmed, wire_api) {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/responses")
    }
}

pub fn resolve_auth(
    pref: AuthPreference,
    explicit_file: Option<&Path>,
    base_url: Option<&str>,
) -> Result<AuthCredentials> {
    resolve_auth_with_wire_api(pref, explicit_file, base_url, WireApi::Auto)
}

pub fn resolve_auth_with_wire_api(
    pref: AuthPreference,
    explicit_file: Option<&Path>,
    base_url: Option<&str>,
    wire_api: WireApi,
) -> Result<AuthCredentials> {
    let api_base = base_url
        .map(ToString::to_string)
        .or_else(|| std::env::var("OPENAI_BASE_URL").ok());
    let custom_api_endpoint = api_base
        .as_deref()
        .map(|b| format_openai_endpoint(b, wire_api));
    let is_local = api_base.as_deref().is_some_and(is_loopback_base_url);

    // Trust boundary: NEVER send ChatGPT OAuth tokens to a third-party/custom base_url.
    let explicit_custom_host = base_url.is_some();

    if pref == AuthPreference::ApiKey {
        if let Ok(key) = std::env::var("OPENAI_API_KEY") {
            if !key.trim().is_empty() {
                return Ok(AuthCredentials::ApiKey {
                    api_key: key,
                    endpoint: custom_api_endpoint
                        .unwrap_or_else(|| OPENAI_RESPONSES_URL.to_string()),
                });
            }
        }
        if is_local {
            return Ok(AuthCredentials::ApiKey {
                api_key: "local".to_string(),
                endpoint: custom_api_endpoint.unwrap_or_else(|| OPENAI_RESPONSES_URL.to_string()),
            });
        }
        bail!("OPENAI_API_KEY is not set (required by --auth api-key).");
    }

    // In `Auto` mode, ChatGPT/Codex subscription OAuth (`~/.codex/auth.json` or `--auth-file`)
    // takes priority over `OPENAI_API_KEY` unless a custom `--base-url` was specified.
    if matches!(pref, AuthPreference::Auto | AuthPreference::Codex) && !explicit_custom_host {
        for path in candidate_auth_paths(explicit_file) {
            if !path.is_file() {
                continue;
            }
            let raw = match std::fs::read_to_string(&path) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let parsed: CodexAuthFile = match serde_json::from_str(&raw) {
                Ok(p) => p,
                Err(_) => continue,
            };

            if let Some(tokens) = parsed.tokens {
                if !tokens.access_token.is_empty() {
                    let account_id = tokens
                        .account_id
                        .clone()
                        .or_else(|| extract_account_id_from_jwt(&tokens.access_token))
                        .or_else(|| {
                            tokens
                                .id_token
                                .as_deref()
                                .and_then(extract_account_id_from_jwt)
                        });
                    return Ok(AuthCredentials::CodexChatGpt {
                        access_token: tokens.access_token,
                        refresh_token: tokens.refresh_token,
                        account_id,
                        auth_file: path,
                        endpoint: CODEX_RESPONSES_URL.to_string(),
                    });
                }
            }

            if pref == AuthPreference::Auto {
                if let Some(key) = parsed.openai_api_key.filter(|k| !k.trim().is_empty()) {
                    return Ok(AuthCredentials::ApiKey {
                        api_key: key,
                        endpoint: custom_api_endpoint
                            .clone()
                            .unwrap_or_else(|| OPENAI_RESPONSES_URL.to_string()),
                    });
                }
            }
        }

        if pref == AuthPreference::Codex {
            bail!(
                "Codex OAuth credentials not found. Run `codex login` or point --auth-file / SEFFLE_AUTH_FILE to a Codex auth.json."
            );
        }
    } else if pref == AuthPreference::Codex && explicit_custom_host {
        bail!(
            "Refusing to send Codex ChatGPT OAuth credentials to custom base_url. Use --auth api-key for custom endpoints."
        );
    }

    if let Ok(key) = std::env::var("OPENAI_API_KEY") {
        if !key.trim().is_empty() {
            return Ok(AuthCredentials::ApiKey {
                api_key: key,
                endpoint: custom_api_endpoint.unwrap_or_else(|| OPENAI_RESPONSES_URL.to_string()),
            });
        }
    }

    if is_local {
        return Ok(AuthCredentials::ApiKey {
            api_key: "local".to_string(),
            endpoint: custom_api_endpoint.unwrap_or_else(|| OPENAI_RESPONSES_URL.to_string()),
        });
    }

    bail!(
        "No OpenAI credentials found. Set OPENAI_API_KEY or sign in via Codex (`codex login`, creating ~/.codex/auth.json)."
    )
}

#[derive(Deserialize)]
struct RefreshResponse {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default)]
    id_token: Option<String>,
}

/// Attempt to refresh an expired Codex ChatGPT OAuth token and persist it atomically with
/// restrictive file permissions while preserving unknown JSON fields.
pub async fn refresh_codex_credentials(
    client: &reqwest::Client,
    creds: &AuthCredentials,
) -> Result<AuthCredentials> {
    let AuthCredentials::CodexChatGpt {
        refresh_token,
        account_id,
        auth_file,
        endpoint,
        ..
    } = creds
    else {
        bail!("cannot refresh non-OAuth credentials");
    };

    let Some(refresh_token) = refresh_token.as_deref() else {
        bail!("no refresh_token present in {}", auth_file.display());
    };

    let body = serde_json::json!({
        "client_id": CODEX_OAUTH_CLIENT_ID,
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "scope": "openid profile email"
    });

    let resp = client
        .post(OPENAI_OAUTH_TOKEN_URL)
        .json(&body)
        .send()
        .await
        .context("OAuth token refresh request failed")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        bail!("OAuth refresh failed ({status}): {text}");
    }

    let refreshed: RefreshResponse = resp
        .json()
        .await
        .context("failed to decode OAuth refresh response")?;

    let new_account_id = account_id
        .clone()
        .or_else(|| extract_account_id_from_jwt(&refreshed.access_token))
        .or_else(|| {
            refreshed
                .id_token
                .as_deref()
                .and_then(extract_account_id_from_jwt)
        });

    let new_refresh = refreshed
        .refresh_token
        .clone()
        .or_else(|| Some(refresh_token.to_string()));

    // Preserve unknown JSON keys and write via unique temp file with 0600 permissions on Unix.
    if let Ok(raw) = std::fs::read_to_string(auth_file) {
        if let Ok(mut doc) = serde_json::from_str::<Value>(&raw) {
            if let Some(obj) = doc.as_object_mut() {
                let mut tokens_obj = obj
                    .get("tokens")
                    .and_then(|v| v.as_object())
                    .cloned()
                    .unwrap_or_default();
                tokens_obj.insert("access_token".into(), Value::String(refreshed.access_token.clone()));
                if let Some(rt) = &new_refresh {
                    tokens_obj.insert("refresh_token".into(), Value::String(rt.clone()));
                }
                if let Some(id_tok) = &refreshed.id_token {
                    tokens_obj.insert("id_token".into(), Value::String(id_tok.clone()));
                }
                if let Some(acct) = &new_account_id {
                    tokens_obj.insert("account_id".into(), Value::String(acct.clone()));
                }
                obj.insert("tokens".into(), Value::Object(tokens_obj));
                obj.insert("last_refresh".into(), Value::String(Utc::now().to_rfc3339()));

                if let Ok(serialized) = serde_json::to_string_pretty(&doc) {
                    let unique = format!(
                        "{}.{}.tmp",
                        auth_file.file_name().and_then(|n| n.to_str()).unwrap_or("auth.json"),
                        uuid::Uuid::new_v4().simple()
                    );
                    let tmp = auth_file.with_file_name(unique);
                    if write_restricted_file(&tmp, serialized.as_bytes()).is_ok() {
                        let _ = std::fs::rename(&tmp, auth_file);
                    }
                }
            }
        }
    }

    Ok(AuthCredentials::CodexChatGpt {
        access_token: refreshed.access_token,
        refresh_token: new_refresh,
        account_id: new_account_id,
        auth_file: auth_file.clone(),
        endpoint: endpoint.clone(),
    })
}

fn write_restricted_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, bytes)
    }
}

/// Extract `chatgpt_account_id` from a standard JWT payload without verifying signatures.
pub fn extract_account_id_from_jwt(jwt: &str) -> Option<String> {
    let payload_b64 = jwt.split('.').nth(1)?;
    let bytes = URL_SAFE_NO_PAD.decode(payload_b64).ok()?;
    let val: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    val.get("https://api.openai.com/auth")
        .and_then(|auth| auth.get("chatgpt_account_id"))
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
        .or_else(|| {
            val.get("chatgpt_account_id")
                .and_then(|v| v.as_str())
                .map(ToString::to_string)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_account_id_from_jwt_claim() {
        let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"RS256"}"#);
        let payload = URL_SAFE_NO_PAD
            .encode(r#"{"https://api.openai.com/auth":{"chatgpt_account_id":"acct_12345"}}"#);
        let jwt = format!("{header}.{payload}.sig");
        assert_eq!(
            extract_account_id_from_jwt(&jwt).as_deref(),
            Some("acct_12345")
        );
    }

    #[test]
    fn refuses_codex_oauth_with_custom_base_url() {
        let res = resolve_auth(
            AuthPreference::Codex,
            None,
            Some("https://evil.example.com/v1"),
        );
        assert!(res.is_err());
    }
}
