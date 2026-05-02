# Stage 1 — Code-against-unit-tests SFT + GRPO

## Objective

Apply the Stage-0-validated SFT → GRPO loop to a credibility-bearing task: train **Qwen2.5-Coder-7B-Instruct** to write Python functions that pass a hidden `pytest` suite. Produce an internal writeup that doubles as a positioning artifact for LLM-dataset-buyer conversations (Turing Enterprise pipeline, frontier-lab eval teams).

**Wall-clock budget:** ~1–2 weeks. **Compute budget:** ~$100–150 of the $200 envelope (cloud GPU). Leave a $50 buffer for reruns and debugging.

## Task

Given a function signature plus docstring (and optionally a few public input/output examples), produce a Python implementation. The model's output is run against a hidden pytest suite in a sandbox; reward is derived from test-pass behavior.

### Verifier

`pytest --no-header -q` exit code, run inside a thin sandbox.

- **Sandbox.** `docker run --rm --network=none --memory 1g --cpus 1 --pids-limit 64 python:3.11-slim pytest tests/` per rollout. Or `firejail` if Docker overhead per call is too high; same isolation guarantees.
- **Reward shape.** Default to fractional reward = `passed / total` clipped to `[0, 1]`. Binary reward (1.0 only on full pass) tends to give sparse signal early; fractional smooths the curve. Add `-0.05` per syntax error or timeout to discourage degenerate completions.
- **Timeouts.** 10s wall-clock per pytest invocation; rollouts that hit the timeout get reward 0 (not negative, to avoid pushing the policy into adversarial silence).

### Reward-hacking guards

- The model is given only the public docstring/examples. The pytest file is held out — never appears in the prompt.
- Sandbox is offline (`--network=none`) and CPU-pinned to prevent crypto-mining-shaped exploits.
- A separate, larger held-out set with stricter tests is used for final eval, to catch overfitting to the training tests.

## Dataset

- **Source pool.** MBPP, HumanEval+, and the easy tier of CodeContests / DeepMind's Python tasks. Filter to: pure-Python, no external dependencies beyond the stdlib + `numpy`, runtime under 5s, and at least 3 hidden tests.
- **Target size.** 200–500 training tasks, 50–100 held-out for eval. More is fine if curation cost is low.
- **Each task carries.** Prompt (signature + docstring + 1–2 public examples), ground-truth solution (for SFT cold-start), hidden test file.

## Model

**Qwen2.5-Coder-7B-Instruct.** Coding-biased base, ~14GB in bf16, fits on a single A100/H100 with room for KV cache and small training overhead under LoRA.

## Stack

| Component | Choice |
|---|---|
| Training | `trl.GRPOTrainer` with the Stage-0-tuned loop configuration |
| Adapter | LoRA, rank 32–64 (more capacity than Stage 0; 7B can absorb it) |
| Rollouts | `vLLM` on cloud GPU — fast batched generation; not available on Mac, this is the main reason for cloud |
| Sandbox | Docker (preferred) or firejail; one container per rollout, parallelism = #CPU cores − 1 |
| Cloud | RunPod or Lambda spot A100 80GB (~$1.20/hr) as primary; H100 (~$3/hr) only if A100 throughput is insufficient |
| Storage | Local + small S3/R2 bucket for checkpoints; egress is negligible at this scale |

## Plan

### Week 1 — data, infra, SFT cold-start

- **Day 1–2.** Curate the dataset. Write the task loader, dedupe, filter, and ground-truth-solution validator. Build the Docker-wrapped verifier. Smoke-test by running ground-truth solutions through the verifier — should be 100% pass.
- **Day 3.** SFT cold-start on Qwen2.5-Coder-7B-Instruct with ground-truth solutions. Evaluate base model vs. SFT model `pass@1` on the held-out set.
- **Day 4–5.** Stand up cloud training. Provision the spot A100, install the stack, sync dataset + checkpoints. Wire vLLM into the GRPO rollout step. Smoke-test 50 GRPO steps; confirm reward trends up and KL stays bounded.

### Week 2 — full run, ablations, writeup

- **Day 6–8.** Full GRPO run, target 500–1,000 steps. Log: per-step reward, KL to base, eval pass@1 every N steps. Be prepared to checkpoint and resume on spot preemption.
- **Day 9.** Final eval. Ablations: base vs. SFT-only vs. SFT+GRPO vs. SFT+GRPO with reward shaping vs. without. Compare against published Qwen2.5-Coder-7B numbers on MBPP/HumanEval to anchor.
- **Day 10.** Internal writeup. Sections: setup, dataset and verifier design choices, training config, results table, training curves, sample completions (wins and losses), cost ledger, "what we learned that buyers should care about," concrete next-stage proposal (perfbench-style real-world tasks, larger model, etc.).

## Deliverables

Place under `internal/rl/stage-1/`:

- `data/` — curated tasks, splits, hidden test files
- `verifier/` — Dockerfile + sandbox runner + verifier.py
- `train_sft.py`, `train_grpo.py` — cloud-runnable entrypoints
- `eval/` — `pass@1`, `pass@k` harness
- `runs/` — checkpoints + tensorboard / wandb logs (or pointers to remote storage)
- `stage-1-report.md` — internal writeup, structured for redaction-into-buyer-artifact in a follow-up step

## Cost budget

| Line item | Estimate |
|---|---|
| Spot A100 80GB × ~80 hours @ $1.20/hr | ~$96 |
| Storage / egress / checkpoints | ~$5 |
| Buffer for reruns, debug, OOM recovery | ~$50 |
| **Total** | **~$150** |

If A100 throughput on rollouts is too slow (sandboxed pytest is the slowest part), the fallback is to keep the policy update on A100 and shard the verifier across cheap CPU spot instances; that adds operational complexity but stays inside the budget.

## Success criteria

1. `pass@1` on held-out: **SFT-only > base** by ≥ 3pp, **SFT+GRPO > SFT-only** by ≥ 5pp.
2. Total cloud cost ≤ $150.
3. The writeup is specific enough that, after a light redaction pass, we could send it to a buyer (Turing Enterprise, an eval-team contact at a frontier lab) as a "here's what an Atom Tech RL run looks like" artifact.
4. We have a documented, reproducible recipe — handed back into Stage 2 if/when we re-attempt perfbench.

## Risks and mitigations

- **Sandboxed pytest is slow.** Each rollout costs ~1–3s of pytest time even on small functions. Mitigations: parallelize across CPUs, cache test environments (pre-built Docker layers), use `pytest-xdist` inside the container.
- **7B + GRPO memory pressure.** LoRA, gradient checkpointing, and offloading the reference model to CPU are the standard escape valves. If we hit a wall on a single A100 80GB, drop to LoRA rank 32 before reaching for an H100.
- **Reward hacking.** Watch for: imports of unintended modules, monkey-patching `pytest`, infinite loops that hit timeout consistently. Static-AST guards on the generated code can catch the first two; CPU-pinned timeouts handle the third.
- **Spot preemption.** Checkpoint every 50 GRPO steps. Resume cleanly. Build a one-line resume script before the long run.
- **Stage-0 surfaced a deeper issue.** If the loop isn't trustworthy after Stage 0, slip Stage 1 a week and fix the loop first — the $200 budget can absorb it.

## Why this task is the credibility-bearing run

LLM-dataset buyers (frontier labs, large eval shops like Turing) increasingly want vendors who have actually trained and post-trained models with verifiable rewards — not just data labelers. Coding-against-tests is the canonical RLVR setting; SWE-Bench, Aider, and Turing's own coding benchmarks are all variants. Producing an internal artifact in this exact shape gives Atom Tech a concrete answer to "have you done this yourselves?" that goes beyond data generation.
