# GRPO primer

Background reference for the Stage 0 / Stage 1 plans. Covers what GRPO is and the pseudocode for SFT + GRPO on the Countdown task. See `trl-primer.md` for the library we drive it through.

## What is GRPO

**GRPO = Group Relative Policy Optimization.** Introduced in the DeepSeekMath paper (Feb 2024), then made famous by DeepSeek-R1 (Jan 2025) — the algorithm behind their reasoning-from-scratch RL run. It's now the dominant choice for verifier-based RL on LLMs.

### The core trick: replace the value model with a group baseline

Classical PPO trains an LLM via:

1. Sample one completion per prompt.
2. Use a *separate, learned value/critic model* to estimate the expected reward (the "baseline"), so you can compute advantage = `reward − baseline`.
3. PPO update with that advantage.

The critic doubles memory and is itself fragile. GRPO drops it:

1. For each prompt, sample **G completions** (e.g. G=8) from the current policy.
2. Score each one with the verifier → rewards `r_1..r_G`.
3. Use the *group statistics themselves* as the baseline:
   - `advantage_i = (r_i − mean(r_1..r_G)) / std(r_1..r_G)`
4. Standard PPO-clipped surrogate update + KL penalty against a frozen reference (usually the SFT model).

That's it. The G=8 group sampling is doing the work the critic used to do — it gives you an unbiased, low-variance baseline for free, at the cost of having to roll out G completions per prompt instead of 1.

**Why it fits our setting:** verifier is cheap and binary, rewards are sparse, and dropping the critic is a real memory win on small machines. It's the right tool for Countdown.

## Pseudocode

### SFT

Standard supervised fine-tuning on `(prompt, canonical_solution)` pairs.

```python
# data: list of {numbers, target, solution}
def make_chat(example):
    return [
        {"role": "system", "content": "Produce an arithmetic expression using each number exactly once that evaluates to the target."},
        {"role": "user",   "content": f"numbers={example['numbers']}, target={example['target']}"},
        {"role": "assistant", "content": example["solution"]},
    ]

policy = load_with_lora("Qwen2.5-1.5B-Instruct", lora_rank=16)
optimizer = AdamW(policy.lora_params(), lr=2e-4)

for epoch in range(2):
    for batch in dataloader(train_data):
        # standard next-token cross-entropy, masked to assistant tokens only
        loss = -mean(policy.log_prob(target_tokens | prompt_tokens))
        loss.backward(); optimizer.step(); optimizer.zero_grad()

save("qwen2.5-1.5b-sft-countdown")
```

The only Countdown-specific bits are the prompt template and the dataset. Everything else is vanilla SFT — TRL's `SFTTrainer` does all of this from a YAML config.

### GRPO

Now we throw away the canonical solutions. The model has to *generate* expressions, the verifier *scores* them, and the policy gets pushed toward high-reward completions.

```python
policy = load_with_lora("qwen2.5-1.5b-sft-countdown")  # warm-started from SFT
ref    = freeze(load("qwen2.5-1.5b-sft-countdown"))    # KL anchor
optimizer = AdamW(policy.lora_params(), lr=5e-6)

G       = 8       # group size: completions per prompt
B       = 2       # prompts per step
EPS     = 0.2     # PPO clip
BETA    = 0.04    # KL coefficient

for step in range(2000):
    prompts = sample(train_data, B)
    step_losses = []

    for p in prompts:
        # 1. Roll out G completions from the current policy
        completions = policy.generate(p, num_return_sequences=G, max_new_tokens=128)

        # 2. Score each completion with the verifier (programmatic, fast)
        rewards = [verify(c, p["numbers"], p["target"]) for c in completions]
        # rewards is e.g. [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]

        # 3. Group-relative advantages (the GRPO trick)
        mu, sd = mean(rewards), std(rewards) + 1e-8
        advantages = [(r - mu) / sd for r in rewards]

        # 4. Token-level log-probs under current and reference policies
        logp     = policy.log_prob(completions, given=p)   # per-token, sum over completion
        logp_old = logp.detach()                            # snapshot of "old" policy
        logp_ref = ref.log_prob(completions, given=p)

        # 5. PPO-clipped surrogate (push up high-advantage completions, but bounded)
        ratio    = exp(logp - logp_old)
        surr1    = ratio * advantages
        surr2    = clip(ratio, 1 - EPS, 1 + EPS) * advantages
        rl_loss  = -mean(min(surr1, surr2))

        # 6. KL penalty against reference — keep policy from drifting off-distribution
        kl_loss  = BETA * mean(logp - logp_ref)

        step_losses.append(rl_loss + kl_loss)

    loss = mean(step_losses)
    loss.backward(); optimizer.step(); optimizer.zero_grad()
```

### What's actually happening per step

For each prompt, the model proposes 8 attempts. Some satisfy the verifier (reward 1), some don't (reward 0). Group-mean baseline says "above-average attempts get pushed up, below-average get pushed down." If all 8 fail (mean=0, std≈0), the advantages are all ~0 and the step is mostly a no-op — that's why the SFT cold-start matters: it has to give us *some* successful completions to start the gradient flowing.

The KL term keeps the policy from collapsing — without it, RL can drive the model into a degenerate distribution that gets high reward but produces gibberish elsewhere.

**TRL's `GRPOTrainer` does all of the above** — you give it the model, the dataset of prompts, and a reward function `(completion, prompt) -> float`. It handles sampling, advantage normalization, the clipped objective, the KL term, and gradient accumulation. See `trl-primer.md`.
