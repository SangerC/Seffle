# Local Post-Training on Seffle (12 GB VRAM QLoRA SFT)

End-to-end empirical pipeline to measure whether post-training an open-weight model (`Qwen3-8B` / `Qwen3-4B`) specifically on Seffle's stateful Python REPL improves solve rate, inspection rounds, and token efficiency.

## 1. PRE-Training Baseline (Held-Out `tasks_eval.json`)

Serve the base model locally (e.g. Ollama on `http://127.0.0.1:11434/v1` or vLLM on `http://127.0.0.1:8000/v1`). Seffle auto-selects `/v1/chat/completions` and dummy local auth for loopback URLs:

```bash
ollama pull qwen3:8b
seffle --base-url http://127.0.0.1:11434/v1 --model qwen3:8b bench \
  --suite training/tasks_eval.json \
  --runners seffle:python \
  --out training/runs/pre_eval.json
```

## 2. Generate Training Tasks & Harvest Verified Rollouts

Generate a separate training suite (zero overlap with `tasks_eval.json`) and harvest passing trajectories from a frontier teacher (e.g. `gpt-6.2-sol` with `--prompt-profile grouped-reads`):

```bash
python3 training/generate_synth_tasks.py --out training/runs/tasks_train.json --count 40

seffle --model gpt-6.2-sol --reasoning-effort low bench \
  --suite training/runs/tasks_train.json \
  --runners seffle:python+grouped \
  --save-rollouts training/runs/rollouts \
  --out training/runs/teacher_train.json

seffle export-sft \
  --in training/runs/rollouts \
  --out training/runs/sft.jsonl \
  --only-passed \
  --max-rounds 7
```

## 3. Run 12 GB QLoRA SFT (WSL2 / NVIDIA GPU)

Stop Ollama first so the GPU has full 12 GB VRAM free:

```bash
python3 training/train_qlora_sft.py \
  --data training/runs/sft.jsonl \
  --model Qwen/Qwen3-8B \
  --out training/checkpoints/seffle-qwen3-8b-lora \
  --merge-out training/checkpoints/seffle-qwen3-8b-merged
```

## 4. POST-Training Eval & Side-by-Side Comparison

Serve the fine-tuned model (vLLM / llama.cpp / Ollama) and evaluate on the exact same held-out `training/tasks_eval.json`:

```bash
seffle --base-url http://127.0.0.1:8000/v1 --model seffle-qwen3-8b bench \
  --suite training/tasks_eval.json \
  --runners seffle:python \
  --out training/runs/post_eval.json

python3 training/compare_pre_post.py training/runs/pre_eval.json training/runs/post_eval.json
```
