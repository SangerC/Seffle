use anyhow::Result;
use async_trait::async_trait;
use seffle::agent::{AgentEvent, AgentSession, StopReason};
use seffle::config::{ReplMode, SeffleConfig};
use seffle::daemon::SessionManager;
use seffle::llm::{
    ContextItem, ModelClient, ModelRequest, ModelStreamEvent, ModelTurnOutput, TokenUsage, ToolCall,
};
use serde_json::json;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

struct ScriptedModel {
    turns: Mutex<VecDeque<ModelTurnOutput>>,
    seen_inputs: Mutex<Vec<Vec<ContextItem>>>,
    seen_breakpoints: Mutex<Vec<Vec<usize>>>,
}

impl ScriptedModel {
    fn new(turns: Vec<ModelTurnOutput>) -> Self {
        Self {
            turns: Mutex::new(turns.into()),
            seen_inputs: Mutex::new(Vec::new()),
            seen_breakpoints: Mutex::new(Vec::new()),
        }
    }

    fn repl_turn(call_id: &str, code: &str) -> ModelTurnOutput {
        let raw_args = serde_json::to_string(&json!({ "code": code })).unwrap();
        let item = ContextItem::ToolCall {
            call_id: call_id.to_string(),
            name: "repl".to_string(),
            code: code.to_string(),
            is_custom: false,
            raw_arguments: Some(raw_args),
        };
        ModelTurnOutput {
            response_id: Some(format!("resp_{call_id}")),
            output_items: vec![item],
            assistant_text: String::new(),
            tool_calls: vec![ToolCall {
                call_id: call_id.to_string(),
                name: "repl".to_string(),
                code: code.to_string(),
                timeout_ms: Some(10_000),
                is_custom: false,
                parse_error: None,
            }],
            usage: TokenUsage {
                input_tokens: 500,
                cached_input_tokens: 400,
                output_tokens: 40,
                reasoning_tokens: 0,
                total_tokens: 540,
            },
            turn_state: Some("ts_1".into()),
        }
    }

    fn final_turn(text: &str) -> ModelTurnOutput {
        ModelTurnOutput {
            response_id: Some("resp_final".into()),
            output_items: vec![ContextItem::assistant_text(text)],
            assistant_text: text.to_string(),
            tool_calls: vec![],
            usage: TokenUsage {
                input_tokens: 300,
                cached_input_tokens: 250,
                output_tokens: 20,
                reasoning_tokens: 0,
                total_tokens: 320,
            },
            turn_state: None,
        }
    }
}

#[async_trait]
impl ModelClient for ScriptedModel {
    async fn complete(
        &self,
        req: ModelRequest,
        _stream_tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    ) -> Result<ModelTurnOutput> {
        self.seen_inputs.lock().unwrap().push(req.input);
        self.seen_breakpoints
            .lock()
            .unwrap()
            .push(req.cache_breakpoint_indices);
        let next = self
            .turns
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted model ran out of turns");
        Ok(next)
    }
}

#[tokio::test]
async fn suffix_rewind_preserves_kv_prefix_and_repl_memory_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let traj_path = dir.path().join("traj.jsonl");
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.max_output_chars = 500;
    cfg.journal_dir = None;
    cfg.trajectory_path = Some(traj_path.clone());

    let model = Arc::new(ScriptedModel::new(vec![
        ScriptedModel::repl_turn(
            "c1",
            "important = [10, 20, 30]\nctx.checkpoint('clean_start')\n'ckpt_set'",
        ),
        ScriptedModel::repl_turn("c2", "print('NOISE_' * 400)"),
        ScriptedModel::repl_turn(
            "c3",
            "ctx.rewind('clean_start', 'Collapsed noisy log scan; data kept in `important`.', keep_vars=['important'])",
        ),
        ScriptedModel::repl_turn(
            "c4",
            "assert important == [10, 20, 30]\nassert len(out[1]['stdout']) >= 2400\n'MEMORY_SURVIVED'",
        ),
        ScriptedModel::final_turn("All verified!"),
    ]));

    let mut session = AgentSession::create(cfg, model.clone()).await.unwrap();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let summary = session
        .run_prompt("Investigate and rewind cleanly", Some(tx))
        .await
        .unwrap();

    assert_eq!(summary.stop_reason, StopReason::EndTurn);
    assert_eq!(summary.assistant_text, "All verified!");
    assert_eq!(summary.repl_calls, 4);
    assert_eq!(summary.rewinds, 1);

    let mut saw_rewind = false;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, AgentEvent::ContextRewound { .. }) {
            saw_rewind = true;
        }
    }
    assert!(saw_rewind);

    // Trajectory file must contain 5 JSONL step records!
    let traj_lines: Vec<String> = std::fs::read_to_string(&traj_path)
        .unwrap()
        .lines()
        .map(ToString::to_string)
        .collect();
    assert_eq!(traj_lines.len(), 5);

    let inputs = model.seen_inputs.lock().unwrap();
    assert_eq!(inputs.len(), 5);
    assert_eq!(inputs[0][0], inputs[3][0]);
    let post_rewind_str = serde_json::to_string(&inputs[3]).unwrap();
    assert!(post_rewind_str.contains("Collapsed noisy log scan"));
    assert!(post_rewind_str.contains("important: list(len=3)"));
    assert!(!post_rewind_str.contains("NOISE_NOISE_"));

    // Verify checkpoint emitted an explicit cache breakpoint index for multi-provider caching!
    let bps = model.seen_breakpoints.lock().unwrap();
    assert!(
        !bps[1].is_empty(),
        "expected checkpoint cache breakpoint on step after ctx.checkpoint"
    );

    let final_input_str = serde_json::to_string(&inputs[4]).unwrap();
    assert!(final_input_str.contains("MEMORY_SURVIVED"));
}

#[tokio::test]
async fn reactive_job_yield_wakes_agent_without_polling() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.journal_dir = None;

    let model = Arc::new(ScriptedModel::new(vec![
        ScriptedModel::repl_turn(
            "j1",
            "j = jobs.spawn('echo BUILD_STARTED && echo BUILD_GREEN')\njobs.yield_until(j, until_regex='BUILD_GREEN', timeout_ms=5000)",
        ),
        ScriptedModel::final_turn("Build succeeded!"),
    ]));

    let mut session = AgentSession::create(cfg, model.clone()).await.unwrap();
    let summary = session.run_prompt("Run build and wait", None).await.unwrap();
    assert_eq!(summary.stop_reason, StopReason::EndTurn);
    assert_eq!(summary.assistant_text, "Build succeeded!");
    assert_eq!(summary.repl_calls, 1);

    let inputs = model.seen_inputs.lock().unwrap();
    assert_eq!(inputs.len(), 2);
    let wake_payload = serde_json::to_string(&inputs[1]).unwrap();
    assert!(wake_payload.contains("[seffle:wake_event"));
    assert!(wake_payload.contains("BUILD_GREEN"));
}

/// Prompt-aware fake model to test Sub-Agents-as-Code cleanly (routes parent vs child prompts).
struct SubagentRoutingModel;

#[async_trait]
impl ModelClient for SubagentRoutingModel {
    async fn complete(
        &self,
        req: ModelRequest,
        _stream_tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
    ) -> Result<ModelTurnOutput> {
        let first_prompt = match req.input.first() {
            Some(ContextItem::UserText { text }) => text.as_str(),
            _ => "",
        };
        if first_prompt == "CHILD_ALPHA" {
            return Ok(ScriptedModel::final_turn("ALPHA_RESULT_42"));
        }
        if first_prompt == "CHILD_BETA" {
            return Ok(ScriptedModel::final_turn("BETA_RESULT_99"));
        }
        let joined = serde_json::to_string(&req.input).unwrap();
        // Parent step 1: spawn 2 subagents in parallel and wait on both!
        if req.input.len() == 1 {
            return Ok(ScriptedModel::repl_turn(
                "p1",
                "a = agents.spawn('CHILD_ALPHA')\n\
                 b = agents.spawn('CHILD_BETA')\n\
                 res = agents.wait([a, b], wait_all=True, timeout_ms=10000)\n\
                 sorted([x['assistant_text'] for x in res['agents']])",
            ));
        }
        // Parent step 2: inspect result from REPL
        assert!(
            joined.contains("ALPHA_RESULT_42") && joined.contains("BETA_RESULT_99"),
            "parent did not receive child outputs: {joined}"
        );
        Ok(ScriptedModel::final_turn("Synthesized both subagents!"))
    }
}

#[tokio::test]
async fn subagents_as_code_spawn_and_wait_in_parallel() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.journal_dir = None;

    let mut session = AgentSession::create(cfg, Arc::new(SubagentRoutingModel))
        .await
        .unwrap();
    let summary = session
        .run_prompt("Run two child analyses in parallel", None)
        .await
        .unwrap();
    session.shutdown().await;

    assert_eq!(summary.stop_reason, StopReason::EndTurn);
    assert_eq!(summary.assistant_text, "Synthesized both subagents!");
    assert_eq!(summary.repl_calls, 1);
}

#[tokio::test]
async fn session_journal_persists_and_rehydrates_across_manager_restart() {
    let dir = tempfile::tempdir().unwrap();
    let journal_dir = dir.path().join("journals");
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.journal_dir = Some(journal_dir.clone());

    // Manager 1 creates session and runs turn 1
    let model1 = Arc::new(ScriptedModel::new(vec![ScriptedModel::final_turn(
        "Remembered token SECRET_77",
    )]));
    let mgr1 = SessionManager::new(cfg.clone(), model1);
    let info = mgr1.create_session(cfg.clone()).await.unwrap();
    let t1 = mgr1
        .prompt(&info.session_id, "Remember SECRET_77", None)
        .await
        .unwrap();
    assert_eq!(t1.assistant_text, "Remembered token SECRET_77");
    mgr1.close_session(&info.session_id).await;

    // Manager 2 (fresh daemon restart!) loads session from disk journal and runs turn 2
    let model2 = Arc::new(ScriptedModel::new(vec![ScriptedModel::final_turn(
        "Recalled SECRET_77!",
    )]));
    let mgr2 = SessionManager::new(cfg.clone(), model2.clone());
    let persisted = mgr2.list_persisted_sessions();
    assert_eq!(persisted.len(), 1);
    assert_eq!(persisted[0].session_id, info.session_id);

    let loaded = mgr2
        .load_session(&info.session_id, None, &[])
        .await
        .unwrap();
    assert_eq!(loaded.session_id, info.session_id);

    let t2 = mgr2
        .prompt(&info.session_id, "What was the secret?", None)
        .await
        .unwrap();
    assert_eq!(t2.assistant_text, "Recalled SECRET_77!");

    // Verify turn 2's model request received restored turn 1 history + session_restored REPL notice!
    let inputs = model2.seen_inputs.lock().unwrap();
    let serialized = serde_json::to_string(&inputs[0]).unwrap();
    assert!(serialized.contains("Remember SECRET_77"));
    assert!(serialized.contains("Remembered token SECRET_77"));
    assert!(serialized.contains("[seffle:session_restored]"));
    assert!(serialized.contains("What was the secret?"));
}

#[tokio::test]
async fn mid_turn_steering_injects_redirect_between_steps() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.journal_dir = None;

    let model = Arc::new(ScriptedModel::new(vec![
        ScriptedModel::repl_turn("s1", "import time; time.sleep(0.25); 'step1_done'"),
        ScriptedModel::final_turn("Steered successfully!"),
    ]));
    let mgr = Arc::new(SessionManager::new(cfg.clone(), model.clone()));
    let info = mgr.create_session(cfg).await.unwrap();

    let mgr_c = mgr.clone();
    let sid_c = info.session_id.clone();
    let steer_task = tokio::spawn(async move {
        tokio::time::sleep(tokio::time::Duration::from_millis(80)).await;
        mgr_c
            .steer(&sid_c, "REDIRECT: prioritize edge case X".to_string())
            .await
            .unwrap();
    });

    let (tx, mut rx) = mpsc::unbounded_channel();
    let summary = mgr
        .prompt(&info.session_id, "Start work", Some(tx))
        .await
        .unwrap();
    steer_task.await.unwrap();

    assert_eq!(summary.assistant_text, "Steered successfully!");
    let mut saw_steer = false;
    while let Ok(ev) = rx.try_recv() {
        if let AgentEvent::SteeringInjected { text } = ev {
            if text.contains("REDIRECT: prioritize edge case X") {
                saw_steer = true;
            }
        }
    }
    assert!(saw_steer, "expected SteeringInjected event");

    let inputs = model.seen_inputs.lock().unwrap();
    assert_eq!(inputs.len(), 2);
    let step2_str = serde_json::to_string(&inputs[1]).unwrap();
    assert!(
        step2_str.contains("REDIRECT: prioritize edge case X"),
        "steering message missing from step 2 input: {step2_str}"
    );
}

#[tokio::test]
async fn cancel_mid_eval_respawns_repl_cleanly_for_next_turn() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.journal_dir = None;

    let model = Arc::new(ScriptedModel::new(vec![
        ScriptedModel::repl_turn("slow1", "import time; time.sleep(5); 'never'"),
        ScriptedModel::repl_turn("fast2", "'RECOVERED_OK'"),
        ScriptedModel::final_turn("Clean recovery!"),
    ]));
    let mgr = Arc::new(SessionManager::new(cfg.clone(), model.clone()));
    let info = mgr.create_session(cfg).await.unwrap();

    let mgr_c = mgr.clone();
    let sid_c = info.session_id.clone();
    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(tokio::time::Duration::from_millis(120)).await;
        mgr_c.cancel(&sid_c).await;
    });

    let t1 = mgr
        .prompt(&info.session_id, "Run slow cell", None)
        .await
        .unwrap();
    cancel_task.await.unwrap();
    assert_eq!(t1.stop_reason, StopReason::Cancelled);

    // Next turn on the SAME session must NOT hit mismatched cell_index!
    let t2 = mgr
        .prompt(&info.session_id, "Run fast cell", None)
        .await
        .unwrap();
    assert_eq!(t2.stop_reason, StopReason::EndTurn);
    assert_eq!(t2.assistant_text, "Clean recovery!");
    let inputs = model.seen_inputs.lock().unwrap();
    let last_input = serde_json::to_string(inputs.last().unwrap()).unwrap();
    assert!(last_input.contains("RECOVERED_OK"));
}

#[tokio::test]
async fn concurrent_prompts_queue_without_cancelling_active_turn() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.journal_dir = None;

    let model = Arc::new(ScriptedModel::new(vec![
        ScriptedModel::repl_turn("q1", "import time; time.sleep(0.15); 'first_done'"),
        ScriptedModel::final_turn("Turn 1 complete"),
        ScriptedModel::final_turn("Turn 2 complete"),
    ]));
    let mgr = Arc::new(SessionManager::new(cfg.clone(), model));
    let info = mgr.create_session(cfg).await.unwrap();

    let m1 = mgr.clone();
    let s1 = info.session_id.clone();
    let p1 = tokio::spawn(async move { m1.prompt(&s1, "First", None).await.unwrap() });

    tokio::time::sleep(tokio::time::Duration::from_millis(40)).await;
    let m2 = mgr.clone();
    let s2 = info.session_id.clone();
    let p2 = tokio::spawn(async move { m2.prompt(&s2, "Second", None).await.unwrap() });

    let (r1, r2) = tokio::join!(p1, p2);
    let r1 = r1.unwrap();
    let r2 = r2.unwrap();
    assert_eq!(r1.stop_reason, StopReason::EndTurn);
    assert_eq!(r2.stop_reason, StopReason::EndTurn);
}

#[tokio::test]
async fn prefix_cached_subagent_fork_shares_cache_key_instructions_and_prefix() {
    struct ForkInspectModel {
        parent_req: Mutex<Option<ModelRequest>>,
        child_req: Mutex<Option<ModelRequest>>,
    }

    #[async_trait]
    impl ModelClient for ForkInspectModel {
        async fn complete(
            &self,
            req: ModelRequest,
            _tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
        ) -> Result<ModelTurnOutput> {
            let serialized = serde_json::to_string(&req.input).unwrap();
            if serialized.contains("[seffle:forked_subagent]") {
                *self.child_req.lock().unwrap() = Some(req);
                return Ok(ScriptedModel::final_turn("FORKED_CHILD_DONE"));
            }
            if req.input.len() == 1 {
                // Step 1: parent loads context
                return Ok(ScriptedModel::repl_turn("p1", "'REPO_ARCHITECTURE_LOADED'"));
            }
            if !serialized.contains("FORKED_CHILD_DONE") {
                // Step 2: parent forks a prefix-cached child
                *self.parent_req.lock().unwrap() = Some(req);
                return Ok(ScriptedModel::repl_turn(
                    "p2",
                    "c = agents.spawn('Audit module X', inherit_prefix=True)\n\
                     res = agents.wait(c, wait_all=True, timeout_ms=10000)\n\
                     res['agents'][0]['assistant_text']",
                ));
            }
            Ok(ScriptedModel::final_turn("Parent synthesized forked child!"))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.journal_dir = None;

    let model = Arc::new(ForkInspectModel {
        parent_req: Mutex::new(None),
        child_req: Mutex::new(None),
    });
    let mut session = AgentSession::create(cfg, model.clone()).await.unwrap();
    let summary = session
        .run_prompt("Load repo and fork worker", None)
        .await
        .unwrap();
    session.shutdown().await;

    assert_eq!(summary.assistant_text, "Parent synthesized forked child!");

    let parent_req = model.parent_req.lock().unwrap().clone().expect("parent step 2 req");
    let child_req = model.child_req.lock().unwrap().clone().expect("forked child req");

    // 1. OpenAI KV-cache replica routing: child inherits parent's exact `prompt_cache_key`!
    assert_eq!(child_req.prompt_cache_key, parent_req.prompt_cache_key);
    assert_ne!(child_req.session_id, parent_req.session_id);

    // 2. Byte-identical system prompt + byte-identical prefix items!
    assert_eq!(child_req.instructions, parent_req.instructions);
    let prefix_len = parent_req.input.len();
    assert!(child_req.input.len() > prefix_len);
    assert_eq!(&child_req.input[..prefix_len], &parent_req.input[..prefix_len]);

    // 3. Anthropic cache_control breakpoint pinned right at the fork boundary!
    assert!(
        child_req.cache_breakpoint_indices.contains(&(prefix_len - 1)),
        "expected fork cache breakpoint at {}, got {:?}",
        prefix_len - 1,
        child_req.cache_breakpoint_indices
    );
}

#[tokio::test]
async fn steer_wakes_parked_yield_immediately_instead_of_waiting_for_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.journal_dir = None;

    let model = Arc::new(ScriptedModel::new(vec![
        ScriptedModel::repl_turn(
            "w1",
            "j = jobs.spawn('sleep 30')\nyield_until(jobs=j, timeout_ms=30000)",
        ),
        ScriptedModel::final_turn("Woke up from user steer immediately!"),
    ]));
    let mgr = Arc::new(SessionManager::new(cfg.clone(), model.clone()));
    let info = mgr.create_session(cfg).await.unwrap();

    let mgr_c = mgr.clone();
    let sid_c = info.session_id.clone();
    let steer_task = tokio::spawn(async move {
        tokio::time::sleep(tokio::time::Duration::from_millis(120)).await;
        mgr_c
            .steer(&sid_c, "ABORT WAIT: switch to plan B".to_string())
            .await
            .unwrap();
    });

    let started = std::time::Instant::now();
    let summary = mgr
        .prompt(&info.session_id, "Start long job and yield", None)
        .await
        .unwrap();
    let elapsed_ms = started.elapsed().as_millis();
    steer_task.await.unwrap();
    mgr.close_session(&info.session_id).await;

    assert_eq!(summary.assistant_text, "Woke up from user steer immediately!");
    assert!(
        elapsed_ms < 5_000,
        "steer should wake parked yield in <1s, took {elapsed_ms}ms"
    );
    let inputs = model.seen_inputs.lock().unwrap();
    let step2 = serde_json::to_string(&inputs[1]).unwrap();
    assert!(step2.contains("triggered_by=user_steer"), "got: {step2}");
    assert!(step2.contains("ABORT WAIT: switch to plan B"), "got: {step2}");
}

#[tokio::test]
async fn unified_yield_muxes_slow_job_and_fast_subagent_and_run_returns_uniform_cmdresult() {
    struct MuxModel;
    #[async_trait]
    impl ModelClient for MuxModel {
        async fn complete(
            &self,
            req: ModelRequest,
            _tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
        ) -> Result<ModelTurnOutput> {
            let first = match req.input.first() {
                Some(ContextItem::UserText { text }) => text.as_str(),
                _ => "",
            };
            if first == "FAST_CHILD" {
                return Ok(ScriptedModel::final_turn("FAST_CHILD_RESULT"));
            }
            if req.input.len() == 1 {
                return Ok(ScriptedModel::repl_turn(
                    "m1",
                    "r_fast = run('echo FAST_OK', timeout=5)\n\
                     assert r_fast.completed and r_fast.ok\n\
                     r_slow = run('sleep 20', timeout=0.15)\n\
                     assert r_slow.running and not r_slow.ok and r_slow.job_id\n\
                     a = agents.spawn('FAST_CHILD')\n\
                     yield_until(jobs=r_slow, agents=a, wait_all=False, timeout_ms=20000)",
                ));
            }
            let joined = serde_json::to_string(&req.input).unwrap();
            assert!(
                joined.contains("triggered_by=agent_done") && joined.contains("FAST_CHILD_RESULT"),
                "expected agent_done wake while slow job still runs: {joined}"
            );
            Ok(ScriptedModel::final_turn("Mux woke on fast subagent!"))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.journal_dir = None;

    let started = std::time::Instant::now();
    let mut session = AgentSession::create(cfg, Arc::new(MuxModel)).await.unwrap();
    let summary = session.run_prompt("Test unified mux", None).await.unwrap();
    session.shutdown().await;

    assert_eq!(summary.assistant_text, "Mux woke on fast subagent!");
    assert!(
        started.elapsed().as_secs() < 5,
        "mux should wake on fast subagent immediately, not wait 20s for slow job"
    );
}

#[tokio::test]
async fn step_cap_produces_tool_free_summary_and_rolls_up_subagent_usage() {
    struct CapAndUsageModel;
    #[async_trait]
    impl ModelClient for CapAndUsageModel {
        async fn complete(
            &self,
            req: ModelRequest,
            _tx: Option<mpsc::UnboundedSender<ModelStreamEvent>>,
        ) -> Result<ModelTurnOutput> {
            let first = match req.input.first() {
                Some(ContextItem::UserText { text }) => text.as_str(),
                _ => "",
            };
            if first == "EXPENSIVE_CHILD" {
                let mut out = ScriptedModel::final_turn("CHILD_WORK_DONE");
                out.usage = TokenUsage {
                    input_tokens: 50_000,
                    cached_input_tokens: 40_000,
                    output_tokens: 1_000,
                    reasoning_tokens: 0,
                    total_tokens: 51_000,
                };
                return Ok(out);
            }
            if !req.allow_tools {
                return Ok(ScriptedModel::final_turn("STEP_CAP_SUMMARY_OK"));
            }
            Ok(ScriptedModel::repl_turn(
                "cap_1",
                "a = agents.spawn('EXPENSIVE_CHILD')\nwait(agents=a, wait_all=True, timeout_ms=5000)",
            ))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let mut cfg = SeffleConfig::default();
    cfg.cwd = dir.path().to_path_buf();
    cfg.repl_mode = ReplMode::Python;
    cfg.max_steps_per_turn = 1;
    cfg.journal_dir = None;

    let mut session = AgentSession::create(cfg, Arc::new(CapAndUsageModel))
        .await
        .unwrap();
    let summary = session.run_prompt("Run capped task", None).await.unwrap();
    session.shutdown().await;

    assert_eq!(summary.stop_reason, StopReason::MaxSteps);
    assert_eq!(summary.assistant_text, "STEP_CAP_SUMMARY_OK");
    assert!(
        summary.turn_usage.input_tokens >= 50_000,
        "parent turn_usage must include subagent's 50k input tokens, got: {:?}",
        summary.turn_usage
    );
    assert!(
        summary.cumulative_usage.input_tokens >= 50_000,
        "cumulative_usage must include subagent tokens, got: {:?}",
        summary.cumulative_usage
    );
}
