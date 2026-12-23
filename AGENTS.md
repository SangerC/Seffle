# Seffle — Constitution

Seffle is a minimal, high-leverage LLM harness written in Rust.

## Core Thesis

**Stay out of the model's way and give it the power to be efficient.**

Modern frontier models do not need dozens of narrow, hand-holding JSON tools. Much of today's harness complexity is scar tissue designed for weaker models—forcing one-action-per-turn roundtrips, bloating context with raw tool schemas and unfiltered outputs, and fighting the model instead of amplifying it.

Seffle starts from a cleaner primitive:
- **One tool: a stateful REPL.** Pluggable across language modes (Python, Bash, JS/TS, etc.) so we can experiment empirically with what gives models the highest leverage.
- **Capabilities as code, not tool-call schemas.** Repo utilities, environment primitives, and MCP servers are exposed as native functions inside the REPL. The model can batch operations, run loops and conditionals, pipe outputs through logic, and return only the distilled signal—fast, composable, and token-efficient.
- **Model-controlled, cache-aware context.** Never destroy KV-cache prefixes with naive mid-history edits. Give the model visibility into its own context budget and suffix-based rewind/compaction primitives (`checkpoint`, `rewind`, `compact`) while keeping REPL memory and saved tool outputs alive across compactions.
- **Daemon-first architecture.** Designed as a Rust server daemon (inspired by, not constrained by, Codex) exposing clean JSON-RPC / ACP interfaces so TUIs, editors, and benchmark runners are thin clients.

## First Principles

1. **Question every step of the loop.** Scrutinize every link in the chain—model I/O, prompt/cache layout, REPL execution, stateful persistence, output shaping, async waiting/polling vs. event-driven wakeups, error recovery, compaction, auth, and protocol transport. Identify where current harnesses go wrong and which conventions are outdated assumptions from weaker models.
2. **Never adopt something just because it is standard.** Existing libraries, protocols, tool shapes, and patterns are inputs to evaluate, not defaults to accept. If we can design something materially cleaner, faster, or better suited to frontier models, build it.
3. **Use prior art as inspiration, never dogma.** Study open-source harnesses (like Codex) to understand real-world edge cases, auth flows, and tradeoffs—then decide from first principles what to keep, replace, or delete.
4. **Simplicity over scaffolding.** Every abstraction, instruction, or wrapper must earn its token cost, latency cost, and code complexity. When in doubt, remove friction rather than adding guardrails.
5. **Nothing is too great a challenge.** Do not settle for mediocre workarounds because the right solution requires hard systems engineering (custom runtimes, process/PTY supervision, reactive event loops, protocol design, zero-overhead bridges). Build the right thing cleanly.
6. **Prove it with benchmarks.** Treat harness design as an empirical discipline. Measure solve rate, wall-clock time, turn count, and token usage head-to-head against strong baselines (e.g., Codex on the same model). Keep what wins; cut what doesn't.
