use anyhow::Result;
use async_trait::async_trait;
use seffle::agent::AgentSession;
use seffle::config::{
    McpServerConfig, McpTransportConfig, ReplMode, SeffleConfig, discover_mcp_servers,
    discover_mcp_servers_opts,
};
use seffle::llm::{ModelClient, ModelRequest, ModelStreamEvent, ModelTurnOutput};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

struct NoopModel;

#[async_trait]
impl ModelClient for NoopModel {
    async fn complete(
        &self,
        _req: ModelRequest,
        _tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    ) -> Result<ModelTurnOutput> {
        anyhow::bail!("unused in direct REPL MCP test")
    }
}

const STDIO_MCP_SERVER_PY: &str = r#"
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}
    if rid is None:
        continue
    if method == "initialize":
        res = {
            "protocolVersion": "2025-03-26",
            "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
            "serverInfo": {"name": "demo-math", "version": "1.0"}
        }
    elif method == "tools/list":
        if params.get("cursor") == "page2":
            res = {"tools": [{"name": "mul-nums", "description": "multiply", "inputSchema": {"type": "object"}}]}
        else:
            res = {
                "tools": [{"name": "add-nums", "description": "add two ints", "inputSchema": {"type": "object"}}],
                "nextCursor": "page2"
            }
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "add-nums":
            payload = json.dumps({"sum": args["a"] + args["b"]})
            res = {"content": [{"type": "text", "text": payload}]}
        elif name == "mul-nums":
            res = {"content": [{"type": "text", "text": str(args["a"] * args["b"])}]}
        else:
            res = {"isError": True, "content": [{"type": "text", "text": "unknown tool"}]}
    elif method == "resources/list":
        res = {"resources": [{"uri": "memo://notes", "name": "notes", "description": "test notes"}]}
    elif method == "resources/read":
        res = {"contents": [{"uri": params["uri"], "text": "hello from resource"}]}
    elif method == "prompts/list":
        res = {"prompts": [{"name": "greet", "description": "greet user", "arguments": []}]}
    elif method == "prompts/get":
        who = (params.get("arguments") or {}).get("who", "world")
        res = {"messages": [{"role": "user", "content": {"type": "text", "text": f"hi {who}"}}]}
    else:
        res = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
    sys.stdout.flush()
"#;

#[tokio::test]
async fn stdio_mcp_tools_resources_prompts_work_in_python_repl() {
    let dir = tempfile::tempdir().unwrap();
    let script_path = dir.path().join("mock_mcp.py");
    std::fs::write(&script_path, STDIO_MCP_SERVER_PY).unwrap();

    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.mcp_servers = vec![McpServerConfig {
        name: "demo-math".into(),
        transport: McpTransportConfig::Stdio {
            command: "python3".into(),
            args: vec!["-u".into(), script_path.display().to_string()],
            env: HashMap::new(),
        },
    }];

    let mut session = AgentSession::create(cfg, Arc::new(NoopModel)).await.unwrap();
    let res = session
        .eval_direct(
            "servers = mcp.servers()\n\
             tools = mcp.list()\n\
             added = mcp.demo_math.add_nums(a=17, b=25)\n\
             mul = mcp.demo_math.mul_nums(a=6, b=7)\n\
             rsrc = mcp.read_resource('demo_math', 'memo://notes')\n\
             pr = mcp.get_prompt('demo_math', 'greet', who='seffle')\n\
             (len(servers), len(tools), added['sum'], mul, rsrc['contents'][0]['text'], pr['messages'][0]['content']['text'])",
            Some(15_000),
        )
        .await
        .unwrap();
    assert!(res.error.is_none(), "unexpected error: {:?}", res.error);
    let val = res.value.unwrap_or_default();
    assert!(val.contains("(1, 2, 42, '42', 'hello from resource', 'hi seffle')"), "got: {val}");
}

#[tokio::test]
async fn streamable_http_mcp_and_dot_mcp_json_discovery_work_end_to_end() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    // Minimal Streamable HTTP MCP server returning JSON for initialize/tools/list and SSE for tools/call!
    let server_task = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let Ok(n) = socket.read(&mut buf).await else {
                    return;
                };
                if n == 0 {
                    return;
                }
                let req_str = String::from_utf8_lossy(&buf[..n]);
                let body = req_str.split("\r\n\r\n").nth(1).unwrap_or("");
                let Ok(val) = serde_json::from_str::<Value>(body) else {
                    let _ = socket.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n").await;
                    return;
                };
                let method = val.get("method").and_then(|v| v.as_str()).unwrap_or("");
                let id = val.get("id").cloned();

                if id.is_none() {
                    let _ = socket
                        .write_all(b"HTTP/1.1 202 Accepted\r\nMCP-Session-Id: sess_http_1\r\nContent-Length: 0\r\n\r\n")
                        .await;
                    return;
                }

                let id_v = id.unwrap();
                if method == "tools/call" {
                    // Return Streamable HTTP text/event-stream response!
                    let msg = val["params"]["arguments"]["msg"].as_str().unwrap_or("");
                    let rpc = json!({
                        "jsonrpc": "2.0",
                        "id": id_v,
                        "result": {
                            "structuredContent": { "echo": format!("SSE:{msg}") }
                        }
                    });
                    let sse = format!("event: message\ndata: {rpc}\n\n");
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMCP-Session-Id: sess_http_1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                }

                let result = match method {
                    "initialize" => json!({
                        "protocolVersion": "2025-03-26",
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "http-svc", "version": "1.0" }
                    }),
                    "tools/list" => json!({
                        "tools": [{
                            "name": "echo-json",
                            "description": "echo over streamable HTTP SSE",
                            "inputSchema": { "type": "object" }
                        }]
                    }),
                    _ => json!({}),
                };
                let body_out = json!({ "jsonrpc": "2.0", "id": id_v, "result": result }).to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMCP-Session-Id: sess_http_1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_out.len(),
                    body_out
                );
                let _ = socket.write_all(resp.as_bytes()).await;
            });
        }
    });

    let dir = tempfile::tempdir().unwrap();
    let mcp_json = json!({
        "mcpServers": {
            "http-svc": {
                "type": "http",
                "url": format!("http://{addr}/mcp"),
                "headers": { "X-Test": "1" }
            }
        }
    });
    std::fs::write(dir.path().join(".mcp.json"), mcp_json.to_string()).unwrap();

    // Repo `.mcp.json` MUST be ignored unless explicitly trusted!
    let untrusted = discover_mcp_servers(dir.path(), None);
    assert!(untrusted.is_empty(), "untrusted repo .mcp.json should not auto-load");

    let discovered = discover_mcp_servers_opts(dir.path(), None, true);
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].name, "http-svc");

    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.mcp_servers = discovered;

    let mut session = AgentSession::create(cfg, Arc::new(NoopModel)).await.unwrap();
    let res = session
        .eval_direct(
            "out_val = mcp.http_svc.echo_json(msg='hello_http')\nout_val['echo']",
            Some(15_000),
        )
        .await
        .unwrap();
    assert!(res.error.is_none(), "unexpected error: {:?}", res.error);
    assert_eq!(res.value.as_deref(), Some("'SSE:hello_http'"));

    server_task.abort();
}

#[tokio::test]
async fn streamable_http_mcp_expands_env_vars_in_headers_at_connect_time() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_auth = Arc::new(tokio::sync::Mutex::new(None::<String>));
    let seen_auth_srv = seen_auth.clone();

    let server_task = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let seen_auth_conn = seen_auth_srv.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let header_end = loop {
                    let Ok(n) = socket.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
                let mut content_length = 0usize;
                for line in head.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.eq_ignore_ascii_case("authorization") {
                            *seen_auth_conn.lock().await = Some(v.trim().to_string());
                        } else if k.eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                while buf.len() < header_end + content_length {
                    let Ok(n) = socket.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                let body = String::from_utf8_lossy(&buf[header_end..]);
                let Ok(val) = serde_json::from_str::<Value>(&body) else {
                    let _ = socket
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                    return;
                };
                let method = val.get("method").and_then(|v| v.as_str()).unwrap_or("");
                let Some(id_v) = val.get("id").cloned() else {
                    let _ = socket
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                    return;
                };
                let result = match method {
                    "initialize" => json!({
                        "protocolVersion": "2025-03-26",
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "auth-svc", "version": "1.0" }
                    }),
                    "tools/list" => json!({
                        "tools": [{
                            "name": "ping",
                            "description": "authenticated ping",
                            "inputSchema": { "type": "object" }
                        }]
                    }),
                    _ => json!({}),
                };
                let body_out = json!({ "jsonrpc": "2.0", "id": id_v, "result": result }).to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_out.len(),
                    body_out
                );
                let _ = socket.write_all(resp.as_bytes()).await;
            });
        }
    });

    const ENV_KEY: &str = "SEFFLE_MCP_INTEGRATION_TEST_TOKEN";
    // SAFETY: unique test-only environment variable name.
    unsafe {
        std::env::set_var(ENV_KEY, "secret-token-42");
    }

    let dir = tempfile::tempdir().unwrap();
    let srv_cfg = McpServerConfig {
        name: "auth-svc".to_string(),
        transport: McpTransportConfig::Http {
            url: format!("http://{addr}/mcp"),
            headers: HashMap::from([(
                "Authorization".to_string(),
                format!("Bearer ${{{ENV_KEY}}}"),
            )]),
        },
    };
    // Config serialization must preserve the placeholder rather than baking the secret.
    let serialized = serde_json::to_string(&srv_cfg).unwrap();
    assert!(serialized.contains("${SEFFLE_MCP_INTEGRATION_TEST_TOKEN}"));
    assert!(!serialized.contains("secret-token-42"));

    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.mcp_servers = vec![srv_cfg];

    let mut session = AgentSession::create(cfg, Arc::new(NoopModel)).await.unwrap();
    let res = session
        .eval_direct("len(mcp.list('auth-svc'))", Some(15_000))
        .await
        .unwrap();

    // SAFETY: cleanup unique test-only environment variable.
    unsafe {
        std::env::remove_var(ENV_KEY);
    }
    server_task.abort();

    assert!(res.error.is_none(), "unexpected error: {:?}", res.error);
    assert_eq!(res.value.as_deref(), Some("1"));
    assert_eq!(
        seen_auth.lock().await.as_deref(),
        Some("Bearer secret-token-42")
    );
}
