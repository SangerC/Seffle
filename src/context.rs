use crate::llm::{ContextItem, TokenUsage};
use anyhow::{Result, bail};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockKind {
    UserPrompt,
    Steering,
    AssistantTurn,
    ToolExchange,
    Handoff,
    JobEvent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextBlock {
    pub index: usize,
    pub kind: BlockKind,
    pub label: String,
    pub items: Vec<ContextItem>,
    /// Token count: initially estimated (`chars / 4`), then calibrated from real API `input_tokens` deltas!
    pub approx_tokens: usize,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint {
    pub name: String,
    /// Prefix boundary: rewinding to this checkpoint preserves `blocks[0..block_boundary]` verbatim.
    pub block_boundary: usize,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RewindTarget {
    Checkpoint(String),
    BlockIndex(usize),
    LastN(usize),
    CompactAll,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingContextOp {
    pub target: RewindTarget,
    pub summary: String,
    pub keep_vars: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewindReport {
    pub preserved_prefix_blocks: usize,
    pub collapsed_blocks: usize,
    pub gross_tokens_removed: usize,
    pub net_tokens_freed: isize,
    pub target_label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockStat {
    pub index: usize,
    pub kind: BlockKind,
    pub label: String,
    pub approx_tokens: usize,
    pub checkpoints_here: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextStats {
    pub block_count: usize,
    pub estimated_context_tokens: usize,
    pub context_limit_tokens: usize,
    pub utilization_ratio: f32,
    pub soft_compact_recommended: bool,
    pub hard_compact_required: bool,
    pub last_api_input_tokens: usize,
    pub last_api_cached_tokens: usize,
    pub last_cache_hit_ratio: f32,
    pub cumulative_usage: TokenUsage,
    pub checkpoints: Vec<Checkpoint>,
    pub blocks: Vec<BlockStat>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextSnapshot {
    pub blocks: Vec<ContextBlock>,
    pub checkpoints: BTreeMap<String, Checkpoint>,
    pub cumulative_usage: TokenUsage,
}

/// Provider-agnostic, KV-cache-aware conversation context manager.
///
/// Invariants:
/// 1. Mid-history edits are forbidden (they invalidate prefix KV caches).
/// 2. Every mutation is either an append or a **suffix collapse** (`blocks.truncate(boundary)` +
///    append compact handoff), leaving `blocks[0..boundary]` byte-identical.
/// 3. Active `UserPrompt` blocks are NEVER collapsed by rewinds or compactions.
/// 4. Per-block token weights are calibrated against actual API `input_tokens` deltas.
/// 5. A hard-budget safety valve prevents long sessions from hitting context-length HTTP 400s.
#[derive(Debug, Clone)]
pub struct ContextManager {
    blocks: Vec<ContextBlock>,
    checkpoints: BTreeMap<String, Checkpoint>,
    context_limit_tokens: usize,
    soft_compact_ratio: f32,
    hard_compact_ratio: f32,
    last_usage: TokenUsage,
    last_measured_block_count: usize,
    usage_valid_for_current_blocks: bool,
    cumulative_usage: TokenUsage,
    pending_op: Option<PendingContextOp>,
}

impl ContextManager {
    pub fn new(
        context_limit_tokens: usize,
        soft_compact_ratio: f32,
        hard_compact_ratio: f32,
    ) -> Self {
        Self {
            blocks: Vec::new(),
            checkpoints: BTreeMap::new(),
            context_limit_tokens,
            soft_compact_ratio,
            hard_compact_ratio,
            last_usage: TokenUsage::default(),
            last_measured_block_count: 0,
            usage_valid_for_current_blocks: false,
            cumulative_usage: TokenUsage::default(),
            pending_op: None,
        }
    }

    pub fn set_context_limit(&mut self, limit: usize) {
        self.context_limit_tokens = limit;
    }

    pub fn snapshot(&self) -> ContextSnapshot {
        ContextSnapshot {
            blocks: self.blocks.clone(),
            checkpoints: self.checkpoints.clone(),
            cumulative_usage: self.cumulative_usage.clone(),
        }
    }

    pub fn restore_snapshot(&mut self, snap: ContextSnapshot) {
        self.blocks = snap.blocks;
        self.checkpoints = snap.checkpoints;
        self.cumulative_usage = snap.cumulative_usage;
        self.usage_valid_for_current_blocks = false;
        self.last_measured_block_count = self.blocks.len();
        self.pending_op = None;
    }

    pub fn push_block(
        &mut self,
        kind: BlockKind,
        label: impl Into<String>,
        items: Vec<ContextItem>,
    ) -> usize {
        let index = self.blocks.len();
        let approx_tokens = estimate_items_tokens(&items);
        self.blocks.push(ContextBlock {
            index,
            kind,
            label: label.into(),
            items,
            approx_tokens,
            created_at: Utc::now(),
        });
        index
    }

    /// Record real API token usage and calibrate the most recent block's token weight from the
    /// observed `input_tokens` delta (much more accurate than static `chars / 4`).
    pub fn record_usage(&mut self, usage: &TokenUsage) {
        if self.usage_valid_for_current_blocks
            && usage.input_tokens > 0
            && usage.input_tokens > self.last_usage.input_tokens
            && self.blocks.len() > self.last_measured_block_count
        {
            let delta = usage.input_tokens - self.last_usage.input_tokens;
            let new_blocks = &mut self.blocks[self.last_measured_block_count..];
            if new_blocks.len() == 1 {
                new_blocks[0].approx_tokens = delta;
            } else if !new_blocks.is_empty() {
                let est_sum: usize = new_blocks.iter().map(|b| b.approx_tokens).sum::<usize>().max(1);
                for b in new_blocks.iter_mut() {
                    b.approx_tokens = ((b.approx_tokens as u128 * delta as u128) / est_sum as u128)
                        .max(1) as usize;
                }
            }
        }
        if usage.input_tokens > 0 {
            self.last_usage = usage.clone();
            self.last_measured_block_count = self.blocks.len();
            self.usage_valid_for_current_blocks = true;
        }
        self.cumulative_usage.add_assign(usage);
    }

    /// Fold subagent or auxiliary turn usage into cumulative session accounting without perturbing
    /// the parent's `last_usage` context-window calibration.
    pub fn record_extra_usage(&mut self, usage: &TokenUsage) {
        self.cumulative_usage.add_assign(usage);
    }

    pub fn cumulative_usage(&self) -> &TokenUsage {
        &self.cumulative_usage
    }

    pub fn last_usage(&self) -> &TokenUsage {
        &self.last_usage
    }

    /// Render the canonical `ContextItem` array AND the item indices that sit immediately before
    /// named `ctx.checkpoint` boundaries (used by Anthropic to place explicit cache breakpoints).
    pub fn to_items_with_breakpoints(&self) -> (Vec<ContextItem>, Vec<usize>) {
        let ckpt_boundaries: Vec<usize> = self
            .checkpoints
            .values()
            .map(|c| c.block_boundary)
            .collect();

        let mut out = Vec::new();
        let mut breakpoints = Vec::new();
        for b in &self.blocks {
            out.extend(b.items.iter().cloned());
            let next_boundary = b.index + 1;
            if ckpt_boundaries.contains(&next_boundary) && !out.is_empty() {
                let last_idx = out.len() - 1;
                if !breakpoints.contains(&last_idx) {
                    breakpoints.push(last_idx);
                }
            }
        }
        // Anthropic allows at most 4 cache_control blocks total (system + tools + final msg = 3),
        // so emit at most 1 checkpoint breakpoint to guarantee we never exceed 4!
        if breakpoints.len() > 1 {
            breakpoints = breakpoints.split_off(breakpoints.len() - 1);
        }
        (out, breakpoints)
    }

    pub fn to_items(&self) -> Vec<ContextItem> {
        self.to_items_with_breakpoints().0
    }

    pub fn checkpoint_with_offset(&mut self, name: impl Into<String>, offset: usize) -> Checkpoint {
        let name = name.into();
        let ckpt = Checkpoint {
            name: name.clone(),
            block_boundary: self.blocks.len() + offset,
            created_at: Utc::now(),
        };
        self.checkpoints.insert(name, ckpt.clone());
        ckpt
    }

    pub fn checkpoint(&mut self, name: impl Into<String>) -> Checkpoint {
        self.checkpoint_with_offset(name, 0)
    }

    pub fn stage_op(&mut self, op: PendingContextOp) -> Result<usize> {
        let (boundary, _) = self.resolve_boundary(&op.target)?;
        self.pending_op = Some(op);
        Ok(boundary)
    }

    pub fn take_pending_op(&mut self) -> Option<PendingContextOp> {
        self.pending_op.take()
    }

    pub fn clear_pending_op(&mut self) {
        self.pending_op = None;
    }

    fn root_prompt_boundary(&self) -> usize {
        if self
            .blocks
            .first()
            .is_some_and(|b| b.kind == BlockKind::UserPrompt)
        {
            1
        } else {
            0
        }
    }

    pub fn apply_rewind(
        &mut self,
        op: PendingContextOp,
        repl_memory_manifest: &str,
    ) -> Result<RewindReport> {
        let is_compact_all = matches!(op.target, RewindTarget::CompactAll);
        let ckpt_name_if_any = match &op.target {
            RewindTarget::Checkpoint(n) => Some(n.clone()),
            _ => None,
        };
        let (boundary, target_label) = self.resolve_boundary(&op.target)?;

        // Multi-turn safety: if `CompactAll` runs after Turn 2+ (or after mid-turn steering),
        // collapse ALL prior turns into `[Handoff, active_user_prompt]` so context actually shrinks
        // while never losing the current user request! On single-turn sessions (last UserPrompt is
        // block 0), keep block 0 verbatim as the cached prefix (`[blocks[0], Handoff]`).
        let last_user_idx = self
            .blocks
            .iter()
            .rposition(|b| b.kind == BlockKind::UserPrompt);

        let (effective_boundary, carried_user_prompt, carried_steering) = if is_compact_all {
            let min_active = last_user_idx.unwrap_or(0);
            // ALWAYS preserve active-turn `Steering` blocks verbatim across BOTH model-invoked
            // `ctx.compact(...)` AND automatic hard compaction!
            let active_steering: Vec<ContextBlock> = self
                .blocks
                .iter()
                .filter(|b| b.index > min_active && matches!(b.kind, BlockKind::Steering))
                .cloned()
                .collect();
            match last_user_idx {
                Some(idx) if idx > 0 => (0, Some(self.blocks[idx].clone()), active_steering),
                Some(0) => (1.min(self.blocks.len()), None, active_steering),
                _ => (0, None, active_steering),
            }
        } else {
            // For Checkpoint / BlockIndex / LastN, preserve blocks[0..boundary] verbatim, and if
            // a later UserPrompt sits in the collapsed suffix, carry it forward after Handoff.
            let carried = last_user_idx
                .filter(|&idx| idx >= boundary)
                .map(|idx| self.blocks[idx].clone());
            (boundary, carried, Vec::new())
        };

        let collapsed_blocks = self.blocks.len().saturating_sub(effective_boundary);
        let gross_tokens_removed: usize = self.blocks[effective_boundary..]
            .iter()
            .map(|b| b.approx_tokens)
            .sum();

        self.blocks.truncate(effective_boundary);
        self.checkpoints
            .retain(|_, ckpt| ckpt.block_boundary <= effective_boundary);

        let mut handoff = format!(
            "[seffle:context_rewind target=\"{target_label}\" preserved_prefix_blocks={effective_boundary} collapsed_blocks={collapsed_blocks}]\n\nSummary:\n{}",
            op.summary.trim()
        );

        if !repl_memory_manifest.trim().is_empty() {
            handoff.push_str("\n\nLive REPL Memory (persisted across rewind):\n");
            handoff.push_str(repl_memory_manifest.trim());
        }

        let handoff_items = vec![ContextItem::developer_text(handoff)];
        let mut added_tokens = estimate_items_tokens(&handoff_items);
        let handoff_idx = self.push_block(
            BlockKind::Handoff,
            format!("rewind({target_label})"),
            handoff_items,
        );

        if let Some(mut user_blk) = carried_user_prompt {
            added_tokens += user_blk.approx_tokens;
            user_blk.index = self.blocks.len();
            self.blocks.push(user_blk);
        }
        for mut steer_blk in carried_steering {
            added_tokens += steer_blk.approx_tokens;
            steer_blk.index = self.blocks.len();
            self.blocks.push(steer_blk);
        }

        if let Some(name) = ckpt_name_if_any {
            if let Some(ckpt) = self.checkpoints.get_mut(&name) {
                ckpt.block_boundary = handoff_idx + 1;
            }
        }

        self.usage_valid_for_current_blocks = false;
        self.last_measured_block_count = self.blocks.len();

        let net_tokens_freed = gross_tokens_removed as isize - added_tokens as isize;
        Ok(RewindReport {
            preserved_prefix_blocks: effective_boundary,
            collapsed_blocks,
            gross_tokens_removed,
            net_tokens_freed,
            target_label,
        })
    }

    /// True only when there is at least one collapsible history block (`ToolExchange`,
    /// `AssistantTurn`, or an older `UserPrompt`), preventing hard-compaction loops when
    /// preserved `[UserPrompt, Handoff, Steering...]` blocks still sit above `hard_compact_ratio`.
    pub fn has_collapsible_history(&self) -> bool {
        let last_user_idx = self
            .blocks
            .iter()
            .rposition(|b| matches!(b.kind, BlockKind::UserPrompt));
        self.blocks.iter().any(|b| {
            matches!(b.kind, BlockKind::ToolExchange | BlockKind::AssistantTurn)
                || (matches!(b.kind, BlockKind::UserPrompt) && Some(b.index) != last_user_idx)
        })
    }

    /// Graceful hard-budget recovery valve: collapses prior turns/steps using an explicit
    /// model-authored handoff summary (when available) while ALWAYS preserving:
    /// 1. The active turn's `UserPrompt` verbatim,
    /// 2. ALL `BlockKind::Steering` instructions from the active turn verbatim,
    /// 3. Any unseen trailing `BlockKind::JobEvent` blocks verbatim, and
    /// 4. All live REPL variables via `repl_memory_manifest`.
    pub fn apply_hard_compact_with_summary(
        &mut self,
        summary: String,
        repl_memory_manifest: &str,
    ) -> Option<RewindReport> {
        let s = self.stats();
        if !s.hard_compact_required || self.blocks.len() <= 2 || !self.has_collapsible_history() {
            return None;
        }
        // Preserve any unseen trailing `JobEvent` blocks (`apply_rewind(CompactAll)` already
        // preserves active `UserPrompt` + ALL active-turn `Steering` blocks verbatim!).
        let unseen_job_events: Vec<ContextBlock> = self
            .blocks
            .iter()
            .filter(|b| {
                b.index >= self.last_measured_block_count
                    && matches!(b.kind, BlockKind::JobEvent)
            })
            .cloned()
            .collect();

        let rep = self
            .apply_rewind(
                PendingContextOp {
                    target: RewindTarget::CompactAll,
                    summary,
                    keep_vars: vec![],
                },
                repl_memory_manifest,
            )
            .ok()?;

        for mut blk in unseen_job_events {
            blk.index = self.blocks.len();
            self.blocks.push(blk);
        }
        Some(rep)
    }

    /// Deterministic fallback hard-budget compaction (used when no model handoff turn is available).
    pub fn maybe_hard_compact(&mut self, repl_memory_manifest: &str) -> Option<RewindReport> {
        let s = self.stats();
        if !s.hard_compact_required || self.blocks.len() <= 2 {
            return None;
        }
        let collapsed_labels: Vec<String> = self
            .blocks
            .iter()
            .map(|b| format!("#{} {}", b.index, b.label))
            .collect();
        let summary = format!(
            "Automatic hard-budget compaction triggered at {:.0}% of {}k context limit. Collapsed blocks: {}. All REPL variables and `out[n]` remain alive below.",
            s.utilization_ratio * 100.0,
            s.context_limit_tokens / 1000,
            collapsed_labels.join(", ")
        );
        self.apply_hard_compact_with_summary(summary, repl_memory_manifest)
    }

    /// Emergency overflow recovery when the upstream API rejects a request with
    /// `context_length_exceeded` / `prompt is too long` even below our local ratio estimate.
    pub fn force_overflow_compact(&mut self, repl_memory_manifest: &str) -> Option<RewindReport> {
        if self.blocks.len() <= 2 || !self.has_collapsible_history() {
            return None;
        }
        let unseen_job_events: Vec<ContextBlock> = self
            .blocks
            .iter()
            .filter(|b| {
                b.index >= self.last_measured_block_count
                    && matches!(b.kind, BlockKind::JobEvent)
            })
            .cloned()
            .collect();
        let collapsed_labels: Vec<String> = self
            .blocks
            .iter()
            .map(|b| format!("#{} {}", b.index, b.label))
            .collect();
        let summary = format!(
            "Emergency context-overflow compaction triggered after API context limit error. Collapsed blocks: {}. All REPL variables and `out[n]` remain alive below.",
            collapsed_labels.join(", ")
        );
        let rep = self
            .apply_rewind(
                PendingContextOp {
                    target: RewindTarget::CompactAll,
                    summary,
                    keep_vars: vec![],
                },
                repl_memory_manifest,
            )
            .ok()?;
        for mut blk in unseen_job_events {
            blk.index = self.blocks.len();
            self.blocks.push(blk);
        }
        Some(rep)
    }

    fn resolve_boundary(&self, target: &RewindTarget) -> Result<(usize, String)> {
        let min_b = self.root_prompt_boundary();
        match target {
            RewindTarget::Checkpoint(name) => {
                let Some(ckpt) = self.checkpoints.get(name) else {
                    let known: Vec<&str> = self.checkpoints.keys().map(|s| s.as_str()).collect();
                    bail!("unknown checkpoint '{name}'. Known checkpoints: {known:?}");
                };
                let b = ckpt.block_boundary.min(self.blocks.len()).max(min_b);
                Ok((b, format!("checkpoint:{name}")))
            }
            RewindTarget::BlockIndex(idx) => {
                if *idx > self.blocks.len() {
                    bail!(
                        "block index {idx} out of range (current block count is {})",
                        self.blocks.len()
                    );
                }
                Ok(((*idx).max(min_b), format!("block:{idx}")))
            }
            RewindTarget::LastN(n) => {
                let boundary = self.blocks.len().saturating_sub(*n).max(min_b);
                Ok((boundary, format!("last:{n}")))
            }
            RewindTarget::CompactAll => Ok((min_b, "compact".to_string())),
        }
    }

    pub fn estimated_tokens(&self) -> usize {
        self.blocks.iter().map(|b| b.approx_tokens).sum()
    }

    pub fn stats(&self) -> ContextStats {
        let est = self.estimated_tokens();
        let unmeasured_tail_est: usize = self
            .blocks
            .get(self.last_measured_block_count..)
            .unwrap_or(&[])
            .iter()
            .map(|b| b.approx_tokens)
            .sum();
        let effective_tokens = if self.usage_valid_for_current_blocks {
            (self.last_usage.input_tokens + unmeasured_tail_est).max(est)
        } else {
            est
        };
        let utilization = if self.context_limit_tokens == 0 {
            0.0
        } else {
            effective_tokens as f32 / self.context_limit_tokens as f32
        };

        let mut ckpts_by_idx: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for ckpt in self.checkpoints.values() {
            ckpts_by_idx
                .entry(ckpt.block_boundary)
                .or_default()
                .push(ckpt.name.clone());
        }

        let blocks = self
            .blocks
            .iter()
            .map(|b| BlockStat {
                index: b.index,
                kind: b.kind,
                label: b.label.clone(),
                approx_tokens: b.approx_tokens,
                checkpoints_here: ckpts_by_idx.remove(&b.index).unwrap_or_default(),
            })
            .collect();

        ContextStats {
            block_count: self.blocks.len(),
            estimated_context_tokens: est,
            context_limit_tokens: self.context_limit_tokens,
            utilization_ratio: utilization,
            soft_compact_recommended: utilization >= self.soft_compact_ratio,
            hard_compact_required: utilization >= self.hard_compact_ratio,
            last_api_input_tokens: if self.usage_valid_for_current_blocks {
                self.last_usage.input_tokens
            } else {
                0
            },
            last_api_cached_tokens: if self.usage_valid_for_current_blocks {
                self.last_usage.cached_input_tokens
            } else {
                0
            },
            last_cache_hit_ratio: if self.usage_valid_for_current_blocks {
                self.last_usage.cache_hit_ratio()
            } else {
                0.0
            },
            cumulative_usage: self.cumulative_usage.clone(),
            checkpoints: self.checkpoints.values().cloned().collect(),
            blocks,
        }
    }

    pub fn budget_warning(&self) -> Option<String> {
        let s = self.stats();
        if s.soft_compact_recommended {
            Some(format!(
                "[ctx: {:.0}% of {}k context used (~{}k est). Keep needed values in REPL variables and call `ctx.rewind(...)` or `ctx.compact(...)` to free suffix context.]",
                s.utilization_ratio * 100.0,
                s.context_limit_tokens / 1000,
                s.estimated_context_tokens / 1000,
            ))
        } else {
            None
        }
    }

    /// Canonical `ctx.*` HostBridge dispatcher.
    pub fn dispatch_bridge(&mut self, method: &str, params: &Value) -> Result<Value> {
        match method {
            "ctx.stats" => Ok(serde_json::to_value(self.stats())?),
            "ctx.checkpoint" => {
                let name = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("ckpt_{}", uuid::Uuid::new_v4().simple()));
                let include_current = params
                    .get("include_current")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                Ok(serde_json::to_value(
                    self.checkpoint_with_offset(name, usize::from(include_current)),
                )?)
            }
            "ctx.rewind" => {
                let target = parse_rewind_target(params.get("target").unwrap_or(&Value::Null))?;
                let summary = params
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let keep_vars = parse_str_list(params.get("keep_vars"));
                let boundary = self.stage_op(PendingContextOp {
                    target,
                    summary,
                    keep_vars,
                })?;
                Ok(json!({
                    "staged": true,
                    "preserved_prefix_blocks": boundary,
                    "note": "Suffix rewind will commit cleanly at the end of this REPL cell while keeping all REPL variables and out[n] alive."
                }))
            }
            "ctx.compact" => {
                let summary = params
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let keep_vars = parse_str_list(params.get("keep_vars"));
                let boundary = self.stage_op(PendingContextOp {
                    target: RewindTarget::CompactAll,
                    summary,
                    keep_vars,
                })?;
                Ok(json!({
                    "staged": true,
                    "preserved_prefix_blocks": boundary,
                    "note": "Compaction will commit at the end of this REPL cell while keeping REPL state alive."
                }))
            }
            other => bail!("unknown context bridge method '{other}'"),
        }
    }
}

fn parse_rewind_target(v: &Value) -> Result<RewindTarget> {
    if let Some(s) = v.as_str() {
        if s == "compact" {
            Ok(RewindTarget::CompactAll)
        } else if let Ok(i) = s.parse::<i64>() {
            if i < 0 {
                Ok(RewindTarget::LastN(i.unsigned_abs() as usize))
            } else {
                Ok(RewindTarget::BlockIndex(i as usize))
            }
        } else {
            Ok(RewindTarget::Checkpoint(s.to_string()))
        }
    } else if let Some(i) = v.as_i64() {
        if i < 0 {
            Ok(RewindTarget::LastN(i.unsigned_abs() as usize))
        } else {
            Ok(RewindTarget::BlockIndex(i as usize))
        }
    } else {
        bail!("ctx.rewind target must be a checkpoint name (str) or block index / negative offset (int)")
    }
}

fn parse_str_list(v: Option<&Value>) -> Vec<String> {
    if let Some(arr) = v.and_then(|x| x.as_array()) {
        return arr
            .iter()
            .filter_map(|item| item.as_str().map(ToString::to_string))
            .collect();
    }
    if let Some(s) = v.and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
        return vec![s.to_string()];
    }
    Vec::new()
}

fn estimate_items_tokens(items: &[ContextItem]) -> usize {
    let chars: usize = items.iter().map(ContextItem::approx_chars).sum();
    (chars / 4).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_rewind_preserves_exact_prefix_and_advances_checkpoint() {
        let mut ctx = ContextManager::new(100_000, 0.8, 0.9);
        ctx.push_block(
            BlockKind::UserPrompt,
            "task",
            vec![ContextItem::user_text("Fix the bug")],
        );
        ctx.push_block(
            BlockKind::ToolExchange,
            "turn_1",
            vec![
                ContextItem::assistant_text("inspecting repo"),
                ContextItem::tool_result("c1", "clean repo summary", false),
            ],
        );
        let before_prefix = ctx.to_items();
        ctx.checkpoint("before_noisy_debug");

        ctx.push_block(
            BlockKind::ToolExchange,
            "turn_2",
            vec![ContextItem::tool_result("c2", "x".repeat(4000), false)],
        );
        ctx.push_block(
            BlockKind::ToolExchange,
            "turn_3",
            vec![ContextItem::tool_result("c3", "y".repeat(4000), false)],
        );

        let report = ctx
            .apply_rewind(
                PendingContextOp {
                    target: RewindTarget::Checkpoint("before_noisy_debug".into()),
                    summary: "Root cause is in auth.rs:42".into(),
                    keep_vars: vec!["parsed_logs".into()],
                },
                "vars: parsed_logs (list, len=3)\nout: [0..2]",
            )
            .unwrap();

        assert_eq!(report.preserved_prefix_blocks, 2);
        assert_eq!(report.collapsed_blocks, 2);
        assert!(report.net_tokens_freed > 1000);

        let after_items = ctx.to_items();
        assert_eq!(after_items.len(), before_prefix.len() + 1);
        assert_eq!(&after_items[..before_prefix.len()], &before_prefix[..]);

        // Checkpoint advances past handoff so second rewind preserves first summary
        ctx.push_block(
            BlockKind::ToolExchange,
            "turn_4",
            vec![ContextItem::tool_result("c4", "z".repeat(4000), false)],
        );
        let r2 = ctx
            .apply_rewind(
                PendingContextOp {
                    target: RewindTarget::Checkpoint("before_noisy_debug".into()),
                    summary: "Second phase done".into(),
                    keep_vars: vec![],
                },
                "",
            )
            .unwrap();
        assert_eq!(r2.preserved_prefix_blocks, 3);
    }

    #[test]
    fn hard_compact_triggers_at_threshold_and_preserves_user_prompt() {
        let mut ctx = ContextManager::new(1_000, 0.75, 0.90);
        ctx.push_block(
            BlockKind::UserPrompt,
            "p1",
            vec![ContextItem::user_text("Build feature X")],
        );
        ctx.push_block(
            BlockKind::ToolExchange,
            "t1",
            vec![ContextItem::tool_result("c1", "a".repeat(2400), false)],
        );
        ctx.push_block(
            BlockKind::ToolExchange,
            "t2",
            vec![ContextItem::tool_result("c2", "b".repeat(2400), false)],
        );
        let rep = ctx.maybe_hard_compact("vars: data").unwrap();
        assert_eq!(rep.preserved_prefix_blocks, 1);
        assert_eq!(rep.collapsed_blocks, 2);
        assert!(ctx.estimated_tokens() < 400);
    }

    #[test]
    fn multi_turn_compact_frees_earlier_turns_while_keeping_current_prompt() {
        let mut ctx = ContextManager::new(1_000, 0.75, 0.90);
        ctx.push_block(
            BlockKind::UserPrompt,
            "turn1",
            vec![ContextItem::user_text("Old Turn 1 request")],
        );
        ctx.push_block(
            BlockKind::ToolExchange,
            "t1_big",
            vec![ContextItem::tool_result("c1", "x".repeat(4800), false)],
        );
        ctx.push_block(
            BlockKind::UserPrompt,
            "turn2",
            vec![ContextItem::user_text("Current Turn 2 request")],
        );

        let rep = ctx.maybe_hard_compact("vars: kept").unwrap();
        assert_eq!(rep.preserved_prefix_blocks, 0);
        assert_eq!(rep.collapsed_blocks, 3);
        let items = serde_json::to_string(&ctx.to_items()).unwrap();
        assert!(items.contains("Current Turn 2 request"));
        assert!(!items.contains("xxxxx"));
        assert!(ctx.estimated_tokens() < 400);
    }

    #[test]
    fn steering_block_does_not_erase_root_task_prompt_on_hard_compact() {
        let mut ctx = ContextManager::new(1_000, 0.75, 0.90);
        ctx.push_block(
            BlockKind::UserPrompt,
            "root_task",
            vec![ContextItem::user_text("Implement full authentication flow")],
        );
        ctx.push_block(
            BlockKind::ToolExchange,
            "big_step",
            vec![ContextItem::tool_result("c1", "z".repeat(4800), false)],
        );
        ctx.push_block(
            BlockKind::Steering,
            "steer: also run clippy",
            vec![ContextItem::user_text("also run clippy")],
        );

        let rep = ctx.maybe_hard_compact("vars: x").unwrap();
        assert_eq!(rep.preserved_prefix_blocks, 1);
        let items = serde_json::to_string(&ctx.to_items()).unwrap();
        assert!(items.contains("Implement full authentication flow"));
        // Unseen steering block must survive hard compaction intact!
        assert!(items.contains("also run clippy"));
    }

    #[test]
    fn hard_compact_preserves_unseen_job_event_and_zero_usage_never_poisons_budget() {
        let mut ctx = ContextManager::new(1_000, 0.75, 0.90);
        ctx.push_block(
            BlockKind::UserPrompt,
            "root",
            vec![ContextItem::user_text("Deploy service")],
        );
        ctx.push_block(
            BlockKind::ToolExchange,
            "big",
            vec![ContextItem::tool_result("c1", "q".repeat(4800), false)],
        );
        // Simulate a model call that measured blocks 0..2, plus a zero-usage edge response.
        ctx.record_usage(&crate::llm::TokenUsage {
            input_tokens: 920,
            ..Default::default()
        });
        ctx.record_usage(&crate::llm::TokenUsage::default());
        assert_eq!(ctx.stats().last_api_input_tokens, 920);

        // Now push a fresh unseen JobEvent after the last model call.
        ctx.push_block(
            BlockKind::JobEvent,
            "wake: exited",
            vec![ContextItem::user_text("[wake: job_1 exited with status 0]")],
        );
        let rep = ctx.maybe_hard_compact("vars: srv").unwrap();
        assert!(rep.collapsed_blocks >= 1);
        let items = serde_json::to_string(&ctx.to_items()).unwrap();
        assert!(items.contains("Deploy service"));
        assert!(items.contains("[wake: job_1 exited with status 0]"));
        // After compaction, no collapsible history remains, so hard compact must NOT loop!
        assert!(!ctx.has_collapsible_history());
    }

    #[test]
    fn model_invoked_compact_preserves_active_turn_steering_verbatim() {
        let mut ctx = ContextManager::new(100_000, 0.75, 0.90);
        ctx.push_block(
            BlockKind::UserPrompt,
            "task",
            vec![ContextItem::user_text("Refactor auth")],
        );
        ctx.push_block(
            BlockKind::Steering,
            "steer",
            vec![ContextItem::user_text("Never touch foo.py")],
        );
        ctx.push_block(
            BlockKind::ToolExchange,
            "step1",
            vec![ContextItem::tool_result("c1", "ok", false)],
        );
        ctx.apply_rewind(
            PendingContextOp {
                target: RewindTarget::CompactAll,
                summary: "Inspected auth".into(),
                keep_vars: vec![],
            },
            "",
        )
        .unwrap();
        let items = serde_json::to_string(&ctx.to_items()).unwrap();
        assert!(items.contains("Refactor auth"));
        assert!(items.contains("Never touch foo.py"));
    }
}
