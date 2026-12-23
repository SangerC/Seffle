use anyhow::Result;
use async_trait::async_trait;
use seffle::config::ReplMode;
use seffle::repl::{HostBridge, spawn_repl};
use seffle::workspace::{AllowAllPolicy, WorkspaceBoundaryPolicy, WorkspaceFs};
use serde_json::{Value, json};
use std::sync::Arc;

struct WorkspaceBridge {
    fs: WorkspaceFs,
}

#[async_trait]
impl HostBridge for WorkspaceBridge {
    async fn call(&self, method: &str, params: Value) -> Result<Value> {
        if method.starts_with("fs.") {
            return self.fs.dispatch_bridge(method, &params);
        }
        Ok(json!({ "method": method, "params": params }))
    }
}

#[tokio::test]
async fn bash_repl_persists_state_and_survives_cat_and_exit() {
    let dir = tempfile::tempdir().unwrap();
    let sub = dir.path().join("subdir");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(sub.join("hello.txt"), "world").unwrap();

    let mut repl = spawn_repl(ReplMode::Bash, dir.path(), false).await.unwrap();
    let bridge: Arc<dyn HostBridge> = Arc::new(WorkspaceBridge {
        fs: WorkspaceFs::new(dir.path().to_path_buf(), Arc::new(AllowAllPolicy)),
    });

    let r1 = repl
        .eval(
            "MY_VAR=seffle_rocks\ncd subdir\ncat hello.txt",
            5000,
            bridge.clone(),
        )
        .await
        .unwrap();
    assert!(r1.error.is_none());
    assert_eq!(r1.stdout.trim(), "world");

    // `cat` with no args reads /dev/null and does NOT hang or swallow sentinel!
    let r2 = repl
        .eval(
            "cat\necho \"$MY_VAR:$(basename $PWD):$(cat $SEFFLE_OUT/0.txt)\"",
            5000,
            bridge.clone(),
        )
        .await
        .unwrap();
    assert!(r2.error.is_none());
    assert_eq!(r2.stdout.trim(), "seffle_rocks:subdir:world");

    // `exit 3` recovers cleanly with state_lost=true instead of killing the session!
    let r3 = repl.eval("exit 3", 5000, bridge.clone()).await.unwrap();
    assert!(r3.state_lost);
    assert!(r3.error.is_some());

    // Subsequent cell still runs cleanly on respawned shell!
    let r4 = repl.eval("echo BACK_ALIVE", 5000, bridge).await.unwrap();
    assert!(r4.error.is_none());
    assert_eq!(r4.stdout.trim(), "BACK_ALIVE");
}

#[tokio::test]
async fn python_repl_uses_rust_workspace_fs_and_enforces_sandbox_policy() {
    let dir = tempfile::tempdir().unwrap();
    let mut repl = spawn_repl(ReplMode::Python, dir.path(), false).await.unwrap();
    let bridge: Arc<dyn HostBridge> = Arc::new(WorkspaceBridge {
        fs: WorkspaceFs::new(
            dir.path().to_path_buf(),
            Arc::new(WorkspaceBoundaryPolicy::new(dir.path().to_path_buf())),
        ),
    });

    let r1 = repl
        .eval(
            "import os, stat\n\
             write('root.py', 'ROOT_MARKER = 1\\n')\n\
             write('src/top.py', 'TOP_MARKER = 2\\n')\n\
             write('src/nested/deep.py', 'DEEP_MARKER = 3\\n')\n\
             write('run.sh', '#!/bin/sh\\necho v1\\n')\n\
             os.chmod('run.sh', 0o755)\n\
             edit('run.sh', 'v1', 'v2')\n\
             apply_patch('*** Begin Patch\\n*** Update File: root.py\\n@@\\n-ROOT_MARKER = 1\\n+ROOT_MARKER = 99\\n*** End Patch')\n\
             mode = stat.S_IMODE(os.stat('run.sh').st_mode)\n\
             g_all = glob('**/*.py')\n\
             g_src = glob('src/**/*.py')\n\
             hits = grep('MARKER')\n\
             (oct(mode), sorted(g_all), sorted(g_src), len(hits), read('root.py').strip())",
            5000,
            bridge.clone(),
        )
        .await
        .unwrap();
    assert!(r1.error.is_none(), "unexpected error: {:?}", r1.error);
    let val = r1.value.unwrap_or_default();
    assert!(val.contains("0o755"), "executable bit lost: {val}");
    assert!(val.contains("root.py"), "glob missed root.py: {val}");
    assert!(val.contains("src/top.py"), "src/**/*.py missed src/top.py: {val}");
    assert!(val.contains("src/nested/deep.py"), "missing nested file: {val}");
    assert!(val.contains(", 3,"), "grep hit count wrong: {val}");
    assert!(val.contains("ROOT_MARKER = 99"), "apply_patch failed: {val}");

    // WorkspaceBoundaryPolicy must block writes escaping workspace root!
    let r2 = repl
        .eval("write('../escape_test.txt', 'nope')", 5000, bridge)
        .await
        .unwrap();
    assert!(
        r2.error
            .as_deref()
            .unwrap_or("")
            .contains("policy denied"),
        "expected policy denial, got: {:?}",
        r2.error
    );
}

#[tokio::test]
async fn js_repl_uses_rust_workspace_fs_and_persists_var() {
    if std::process::Command::new("node").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut repl = spawn_repl(ReplMode::Js, dir.path(), false).await.unwrap();
    let bridge: Arc<dyn HostBridge> = Arc::new(WorkspaceBridge {
        fs: WorkspaceFs::new(dir.path().to_path_buf(), Arc::new(AllowAllPolicy)),
    });

    let r1 = repl
        .eval(
            "var count = 41;\nawait write('hello.txt', 'alpha\\nbeta\\n');\nawait edit('hello.txt', 'beta', 'gamma');",
            5000,
            bridge.clone(),
        )
        .await
        .unwrap();
    assert!(r1.error.is_none(), "js cell 1 error: {:?}", r1.error);

    let r2 = repl
        .eval(
            "count += 1;\nconst txt = await read('hello.txt');\n`${count}:${txt.trim().replace('\\n', ',')}`",
            5000,
            bridge,
        )
        .await
        .unwrap();
    assert!(r2.error.is_none(), "js cell 2 error: {:?}", r2.error);
    assert_eq!(r2.value.as_deref(), Some("42:alpha,gamma"));
}
