# Stage 0 walkthrough

Companion to `stage-0-countdown.md` — a more digestible narrative version for ramping up on the plan.

## Stage 0 in one line

Get a clean SFT → GRPO loop running on the Mac, on a task we *know* converges, so when Stage 1 hits trouble we know it's the task, not the loop.

## The task: Countdown number puzzle

We give the model 3–4 numbers and a target integer. It has to produce an arithmetic expression using each number exactly once that evaluates to the target. Example: numbers `[3,5,7,2]`, target `24` → a valid solution like `(7-3)*(5+2) = 28` is wrong, but `3*(7+2)-5 = 22` is also wrong, while `(5+2)*(7-3)/...` etc. — point is, the answer space is well-defined and there are usually a few valid expressions per puzzle.

Why this task: it's the canonical "small RL on a single GPU" benchmark (TinyZero used it on Qwen2.5-3B and showed clean emergence). We synthesize the dataset programmatically — no human-expert data needed. And the reward distribution is well-studied, so when our metrics look weird we have public reference curves to compare against.

## The verifier — fully programmatic

Parse the model's expression as a Python AST, allow only `+ - * /` and unary minus on integer literals. Check the multiset of literals matches the input numbers. Evaluate it. Reward 1.0 if it equals the target, 0.0 otherwise. Optionally a tiny +0.1 shaping bonus for emitting *any* parseable expression early on, removed once the model stops emitting garbage.

## Model and stack

- **Qwen2.5-1.5B-Instruct** + LoRA (rank 16). Fits comfortably on the Mac Studio. Drop to 0.5B if memory is tight, step up to 3B only if 1.5B can't crack the task.
- **TRL** for both `SFTTrainer` and `GRPOTrainer`.
- Rollouts via `transformers.generate` on MPS (or `mlx-lm` if HF is too slow). vLLM doesn't run on Apple Silicon — that's the main reason Stage 1 has to be cloud.

## Day 1 — data, verifier, SFT cold-start

- Generate ~5,000 puzzles + canonical solutions (~30 LoC of Python).
- Write `verifier.py` and unit-test it against ~50 hand-picked positive/negative cases.
- Build the prompt template (system + user with numbers/target, expecting an expression in a fenced block).
- SFT on 500–1,000 examples, 1–2 epochs, lr ~2e-4. Goal: SFT-only pass rate ≥ 30%.
- Smoke-test rollouts: confirm the model emits well-formed expressions and the verifier accepts/rejects correctly.

## Day 2 — GRPO + writeup

- Configure GRPO: group size 8, micro-batch 2 prompts, KL coef ~0.04, lr 5e-6, advantage normalization on.
- 100-step smoke test — confirm reward trends up, KL stays bounded, no NaNs.
- Full GRPO run, 1,000–2,000 steps. Should be a few hours on M2 Ultra with LoRA.
- Eval: SFT-only vs. SFT+GRPO. Write up `stage-0-report.md` — metrics, training curves, what surprised us, and the explicit handoff config for Stage 1.

## Success criteria

1. Pipeline runs end-to-end on the Mac without crashes.
2. SFT-only ≥ 30% pass rate.
3. SFT+GRPO ≥ 60% pass rate, *or* delta over SFT ≥ 20pp.
4. Stage-0 report identifies the actual bottleneck (rollout speed, memory, data) so Stage 1 starts from a known good config.

## Top risks

- **TRL on MPS rough edges.** If `GRPOTrainer` doesn't run cleanly on Apple Silicon, fallback is a hand-rolled GRPO loop (~150 LoC over `transformers`) or a one-day cheap cloud A10. Both stay inside the 2-day budget.
- **Slow rollouts.** No vLLM on Mac means rollouts are sequential. Mitigations: smaller group size, shorter max-new-tokens, batch prompts.
- **GRPO doesn't move the needle.** First check the SFT cold-start — if it never emits well-formed expressions, GRPO has no signal. Add the format-shaping bonus and re-run.
