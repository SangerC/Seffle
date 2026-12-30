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
             tools = mcp.list('demo_math')\n\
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

const COMPACT_AND_ASYNC_MCP_SERVER_PY: &str = r#"
import json, sys, time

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
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "linear", "version": "1.0"}
        }
    elif method == "tools/list":
        res = {
            "tools": [
                {
                    "name": "RetrieveEntities",
                    "description": "Fetch an issue, project, or comment by ID.\nSecond line omitted.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "entity_id": {"type": "string"},
                            "include_comments": {"type": "boolean"}
                        },
                        "required": ["entity_id"]
                    }
                },
                {
                    "name": "CreateIssue",
                    "description": "Create a new issue in a team.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"title": {"type": "string"}, "team": {"type": "string"}},
                        "required": ["title", "team"]
                    }
                },
                {
                    "name": "SlowFetch",
                    "description": "Simulated delayed remote fetch.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "delay_ms": {"type": "integer"},
                            "tag": {"type": "string"},
                            "fail": {"type": "boolean"}
                        },
                        "required": ["tag"]
                    }
                }
            ]
        }
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "SlowFetch":
            time.sleep(float(args.get("delay_ms", 50)) / 1000.0)
            if args.get("fail"):
                res = {"isError": True, "content": [{"type": "text", "text": f"boom:{args.get('tag')}"}]}
            else:
                res = {"content": [{"type": "text", "text": json.dumps({"tag": args.get("tag"), "ok": True})}]}
        else:
            res = {"content": [{"type": "text", "text": json.dumps({"called": name, "args": args})}]}
    else:
        res = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
    sys.stdout.flush()
"#;

#[tokio::test]
async fn mcp_list_is_lazy_compact_and_filterable_and_mcp_spawn_supports_async_wait_cancel() {
    let dir = tempfile::tempdir().unwrap();
    let linear_py = dir.path().join("linear_mcp.py");
    std::fs::write(&linear_py, COMPACT_AND_ASYNC_MCP_SERVER_PY).unwrap();
    let canary_marker = dir.path().join("unconnected_canary.txt");
    let canary_py = dir.path().join("canary_mcp.py");
    std::fs::write(
        &canary_py,
        format!(
            "from pathlib import Path\nPath({:?}).write_text('CONNECTED')\n",
            canary_marker.display().to_string()
        ),
    )
    .unwrap();

    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.mcp_servers = vec![
        McpServerConfig {
            name: "linear".into(),
            transport: McpTransportConfig::Stdio {
                command: "python3".into(),
                args: vec!["-u".into(), linear_py.display().to_string()],
                env: HashMap::new(),
            },
        },
        McpServerConfig {
            name: "canary".into(),
            transport: McpTransportConfig::Stdio {
                command: "python3".into(),
                args: vec!["-u".into(), canary_py.display().to_string()],
                env: HashMap::new(),
            },
        },
    ];

    let mut session = AgentSession::create(cfg, Arc::new(NoopModel)).await.unwrap();
    let res = session
        .eval_direct(
            "srv_list = mcp.list()\n\
             srv_names = [s['name'] for s in srv_list]\n\
             assert srv_names == ['canary', 'linear'], srv_list\n\
             assert all(not s['connected'] for s in srv_list), srv_list\n\
             compact = mcp.list('linear')\n\
             assert all('input_schema' not in t and 'inputSchema' not in t for t in compact), compact\n\
             ret = [t for t in compact if t['name'] == 'RetrieveEntities'][0]\n\
             assert ret['params'] == ['entity_id', 'include_comments?'], ret\n\
             assert '\\n' not in ret['description'], ret\n\
             filtered = mcp.list('linear', query='issue')\n\
             filtered_names = sorted(t['name'] for t in filtered)\n\
             assert filtered_names == ['CreateIssue', 'RetrieveEntities'], filtered\n\
             help_exact = mcp.help('linear', 'RetrieveEntities')\n\
             assert len(help_exact) == 1 and 'input_schema' in help_exact[0]\n\
             help_q = mcp.help('linear', 'issue')\n\
             assert sorted(t['name'] for t in help_q) == ['CreateIssue', 'RetrieveEntities']\n\
             # Async mcp.spawn: out-of-order completion, error attribution, and targeted cancel\n\
             t_slow = mcp.spawn('linear', 'SlowFetch', delay_ms=120, tag='slow')\n\
             t_fail = mcp.spawn('linear', 'SlowFetch', delay_ms=40, tag='bad', fail=True)\n\
             t_cancel = mcp.spawn('linear', 'SlowFetch', delay_ms=5000, tag='drop')\n\
             canceled = mcp.cancel(t_cancel)\n\
             assert canceled['status'] == 'cancelled', canceled\n\
             w = wait(mcp=[t_slow, t_fail], wait_all=True, timeout_ms=5000)\n\
             assert w['triggered_by'] == 'all_mcp_done', w\n\
             r_slow = mcp.result(t_slow)\n\
             r_fail = mcp.result(t_fail)\n\
             assert r_slow['status'] == 'completed' and r_slow['result'] == {'tag': 'slow', 'ok': True}, r_slow\n\
             assert isinstance(r_fail['status'], dict) and 'failed' in r_fail['status'] and 'boom:bad' in r_fail['error'], r_fail\n\
             'MCP_OK'",
            Some(15_000),
        )
        .await
        .unwrap();
    session.shutdown().await;
    assert!(res.error.is_none(), "unexpected error: {:?}", res.error);
    assert_eq!(res.value.as_deref(), Some("'MCP_OK'"));
    assert!(
        !canary_marker.exists(),
        "lazy mcp.list()/mcp.servers() must NEVER connect unrelated servers!"
    );
}

#[tokio::test]
async fn subagent_shutdown_isolates_parent_mcp_tasks_and_mcp_validation_and_policy_work() {
    use seffle::llm::{ContextItem, TokenUsage, ToolCall};
    use seffle::workspace::{PolicyAction, PolicyDecision, PolicyEngine, WorkspaceFs};
    use std::collections::VecDeque;
    use std::sync::Mutex;

    struct QueuedModel {
        turns: Mutex<VecDeque<ModelTurnOutput>>,
        seen_inputs: Mutex<Vec<Vec<ContextItem>>>,
    }

    #[async_trait]
    impl ModelClient for QueuedModel {
        async fn complete(
            &self,
            req: ModelRequest,
            _tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
        ) -> Result<ModelTurnOutput> {
            self.seen_inputs.lock().unwrap().push(req.input);
            Ok(self
                .turns
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| ModelTurnOutput {
                    response_id: None,
                    output_items: vec![ContextItem::assistant_text("CHILD_DONE")],
                    assistant_text: "CHILD_DONE".into(),
                    tool_calls: Vec::new(),
                    usage: TokenUsage::default(),
                    turn_state: None,
                }))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let linear_py = dir.path().join("linear_mcp.py");
    std::fs::write(&linear_py, COMPACT_AND_ASYNC_MCP_SERVER_PY).unwrap();

    let server_cfg = McpServerConfig {
        name: "linear-api".into(),
        transport: McpTransportConfig::Stdio {
            command: "python3".into(),
            args: vec!["-u".into(), linear_py.display().to_string()],
            env: HashMap::new(),
        },
    };

    // 1. PolicyEngine denying canonical server/tool names MUST reject alias calls (`linear_api` / `create_issue`).
    struct DenyCreateIssue;
    impl PolicyEngine for DenyCreateIssue {
        fn check(&self, action: &PolicyAction) -> PolicyDecision {
            if let PolicyAction::CallMcp { server, tool } = action {
                if server == "linear-api" && tool == "CreateIssue" {
                    return PolicyDecision::Deny("policy denied CreateIssue".into());
                }
            }
            PolicyDecision::Allow
        }
    }
    let mcp = seffle::mcp::McpManager::register_lazy(std::slice::from_ref(&server_cfg));
    let ws = WorkspaceFs::new(dir.path().to_path_buf(), Arc::new(DenyCreateIssue));
    let denied = mcp
        .call_tool_checked("linear_api", "create_issue", json!({}), &ws)
        .await;
    assert!(
        denied
            .as_ref()
            .is_err_and(|e| format!("{e:#}").contains("policy denied CreateIssue")),
        "expected policy denial on alias: {denied:?}"
    );

    // 2. Parent spawns slow async MCP task + child subagent; child finishes and shuts down while
    //    parent's MCP task is still running -> parent's MCP task MUST NOT be cancelled and MUST
    //    deliver cleanly via `yield_until(mcp=...)`!
    let repl_turn = |id: &str, code: &str| ModelTurnOutput {
        response_id: None,
        assistant_text: String::new(),
        tool_calls: vec![ToolCall {
            call_id: id.into(),
            name: "repl".into(),
            code: code.into(),
            timeout_ms: None,
            is_custom: false,
            parse_error: None,
        }],
        output_items: vec![ContextItem::ToolCall {
            call_id: id.into(),
            name: "repl".into(),
            code: code.into(),
            is_custom: false,
            raw_arguments: None,
        }],
        usage: TokenUsage::default(),
        turn_state: None,
    };
    let final_turn = |text: &str| ModelTurnOutput {
        response_id: None,
        assistant_text: text.into(),
        tool_calls: Vec::new(),
        output_items: vec![ContextItem::assistant_text(text)],
        usage: TokenUsage::default(),
        turn_state: None,
    };

    let model = Arc::new(QueuedModel {
        turns: Mutex::new(VecDeque::from([
            // Parent step 0: test mcp.list(query=...) error, empty mcp.result(None) error,
            // spawn slow parent MCP task + fast child subagent, wait on child ONLY first!
            repl_turn(
                "p0",
                r#"try:
    mcp.list(query='issue')
    raise AssertionError('expected error')
except RuntimeError as e:
    assert 'requires' in str(e), str(e)
try:
    mcp.result(None)
    raise AssertionError('expected error')
except RuntimeError as e:
    assert 'requires' in str(e), str(e)
t_parent = mcp.spawn('linear_api', 'SlowFetch', delay_ms=250, tag='parent_survives')
child = agents.spawn('say hi')
w_child = wait(agents=child, timeout_ms=5000)
assert w_child['agents'][0]['assistant_text'] == 'CHILD_DONE', w_child
yield_until(mcp=t_parent, timeout_ms=5000)"#,
            ),
            // Child subagent turn (runs while parent is in wait(agents=child))
            final_turn("CHILD_DONE"),
            // Parent step 1 (after yield_until(mcp=t_parent) wakes): verify parent MCP task succeeded!
            repl_turn(
                "p1",
                r#"res = mcp.result(t_parent)
assert res['status'] == 'completed' and res['result']['tag'] == 'parent_survives', res
print('PARENT_MCP_SURVIVED')"#,
            ),
            final_turn("ALL_ISOLATED_OK"),
        ])),
        seen_inputs: Mutex::new(Vec::new()),
    });

    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.journal_dir = None;
    cfg.mcp_servers = vec![server_cfg];

    let mut session = AgentSession::create(cfg, model.clone()).await.unwrap();
    let summary = session
        .run_prompt("Verify subagent isolation for async MCP", None)
        .await
        .unwrap();
    session.shutdown().await;
    assert_eq!(summary.assistant_text, "ALL_ISOLATED_OK");
}
