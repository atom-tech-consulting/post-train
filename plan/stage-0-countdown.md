# Stage 0 — Countdown SFT + GRPO pipeline validation

## Objective

Validate the SFT → GRPO pipeline end-to-end on a small, known-convergent task with a fully programmatic verifier, on the local Mac Studio Ultra alone. Goal is **pipeline correctness and operator fluency**, not a benchmark-leading model. Stage 1 reuses this same loop on a credibility-bearing coding task.

**Wall-clock budget:** 1–2 days. **Compute budget:** $0 (Mac Studio Ultra only).

## Task: Countdown number puzzle

Given 3–4 source numbers and a target integer, produce an arithmetic expression using each source number exactly once with `+`, `-`, `*`, `/` that evaluates to the target.

**Example.** numbers = `[3, 5, 7, 2]`, target = `24` → `(7 - 3) * (5 + 2)` evaluates to `28` ✗ → `(5 + 2) * 3 + (something)` etc. A correct response: `(7 - 3) * 5 + 2 + 2` is invalid (uses 2 twice). One correct: `7 * 5 - 3 - 2 - 6` would be invalid. A real solution: `(7 - 5) * 3 * 2 + ... ` — generated programmatically.

The exact puzzles are synthesized; what matters is the verifier is programmatic and the reward distribution is well-studied (TinyZero and similar small-scale-RL writeups document expected emergence on Qwen-class 1.5–3B models).

### Verifier

```python
def verify(expression: str, numbers: list[int], target: int) -> float:
    # 1. Parse expression as a Python AST, allow only Num, BinOp(+,-,*,/), UnaryOp(-)
    # 2. Collect literal numbers used; require multiset equals `numbers`
    # 3. Evaluate; reward 1.0 if abs(value - target) < 1e-6 else 0.0
```

Reward is binary 0/1. Optionally a small format-shaping bonus (e.g. +0.1 for emitting a parseable expression) to bootstrap learning, removed once the model emits valid expressions reliably.

## Model

**Qwen2.5-1.5B-Instruct** as the primary candidate. If memory is tight or training stalls, drop to 0.5B; if convergence is too slow, step up to 3B (Mac Studio Ultra unified memory should accommodate even fp32 + optimizer states for 3B with LoRA).

## Stack

| Component | Choice | Notes |
|---|---|---|
| Training | `trl.GRPOTrainer` (HuggingFace TRL) | First-party GRPO; works on MPS with fallbacks |
| SFT | `trl.SFTTrainer` | Same library, single-shot cold start |
| LoRA | `peft` | Default to LoRA on Mac Studio to keep memory headroom; full FT only if it cleanly fits |
| Inference (rollouts) | `transformers.generate` on MPS, OR `mlx-lm` if HF is too slow | vLLM is unavailable on Apple Silicon — accept slower rollouts |
| Data | Synthesize ~5,000 puzzles + canonical solutions | Pure Python; deterministic seed |

## Plan

### Day 1 — dataset, verifier, SFT cold start

- Generate `countdown.jsonl`: 5,000 train + 500 eval puzzles. Each row has `numbers`, `target`, and at least one canonical solution.
- Write `verifier.py` with the AST-based check described above. Unit-test against ~50 hand-picked positive and negative cases.
- Build the prompt template (system msg + user msg with the numbers/target, expecting an expression in a fenced block or after a delimiter).
- SFT run: 500–1,000 examples, 1–2 epochs, LoRA rank 16, learning rate ~2e-4. Target SFT-only pass rate ≥ 30% on the eval set.
- Smoke-test rollouts: generate from the SFT model and verify the verifier accepts well-formed outputs and rejects malformed ones.

### Day 2 — GRPO run + writeup

- Configure GRPO: group size 8, micro-batch 2 prompts, KL coef ~0.04, learning rate 5e-6, advantage normalization on. Reward = `verify(...)`.
- 100-step smoke test. Confirm reward trends up, KL stays bounded, no NaNs.
- Full GRPO run: target 1,000–2,000 steps. Should fit in a few hours wall-clock on M2 Ultra with a 1.5B model + LoRA + group size 8.
- Eval: SFT-only baseline vs. SFT+GRPO. Report pass rate, average steps to first-correct, sample wins/losses.
- `stage-0-report.md` — short writeup of metrics, training curves, what surprised us, and explicit handoffs to Stage 1 (loop config, gotchas).

## Deliverables

Place under `internal/rl/stage-0/` (sibling to this doc):

- `data/countdown.jsonl` — synthetic dataset
- `verifier.py` — AST-based reward function with unit tests
- `train_sft.py`, `train_grpo.py` — entrypoints (TRL config in YAML)
- `eval.py` — pass-rate harness on held-out set
- `stage-0-report.md` — internal writeup with metrics, curves, handoff notes

## Success criteria

1. Full pipeline runs end-to-end on the Mac without crashes.
2. SFT-only pass rate ≥ 30% on held-out eval.
3. SFT + GRPO pass rate ≥ 60%, **or** delta over SFT ≥ 20pp.
4. Stage-0 report identifies the bottleneck (rollout speed, memory, data) and gives a concrete configuration to carry into Stage 1.

## Risks and fallbacks

- **TRL on MPS has rough edges.** If `GRPOTrainer` doesn't run cleanly on Apple Silicon, fall back to a hand-rolled GRPO loop (~150 LoC over `transformers`) or move Stage 0 to a cheap cloud A10 for the day. Either is recoverable inside the 1–2 day window.
- **Slow rollouts.** No vLLM means group rollouts are sequential on MPS. Mitigations: smaller group size (4 instead of 8), shorter max-new-tokens (128 instead of 512), batch-of-prompts inference.
- **GRPO doesn't move the needle.** First check the SFT cold start — if the SFT model never emits well-formed expressions, GRPO has no signal to amplify. Add the format-shaping bonus and re-run.
- **Slip past 2 days.** Cap Day 2 at end-of-day, ship whatever has converged, document the gap. The Stage-0 goal is the pipeline, not the score.

## Why this task and not perfbench

- Perfbench rewards are valid but noisy and come from real benchmarking — mixing reward noise with pipeline bugs makes Stage 0 un-debuggable.
- No human-expert seed data is needed for Countdown; we synthesize the entire dataset.
- Reference baselines exist (TinyZero, similar). If our run diverges hard from those, we know it's our loop, not the task.
