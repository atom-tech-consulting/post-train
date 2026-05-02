# Rollout primer

Background reference for the Stage 0 / Stage 1 plans. Defines what a "rollout" is and why it dominates RL cost.

## Definition

**Rollout = one sampled completion from the policy, given a prompt.**

The term comes from classical RL, where you "roll out" the policy through an environment by simulating forward one action at a time until the episode ends. For an LLM, each token is an action and the "episode" is the generated completion — so a rollout is exactly: feed the prompt in, sample tokens autoregressively until EOS or max-new-tokens, collect the resulting `(prompt, completion, reward)` triple.

In our Countdown GRPO loop, "G=8 rollouts per prompt" means: for each prompt, autoregressively sample 8 different completions from the current policy, run the verifier on each, and use the resulting 8 rewards to compute group-relative advantages.

## Why rollouts dominate RL cost

In RL post-training, almost all wall-clock time is generation, not gradient compute. One GRPO step looks like:

```
generate G·B completions  ← slow (autoregressive, sequential)
score them with verifier  ← fast (the verifier is cheap)
do one gradient update    ← fast (small model, LoRA params only)
```

For 2000 steps × B=2 prompts × G=8 completions, that's ~32,000 rollouts on Stage 0. Each rollout is up to 128 tokens, and on Apple Silicon (no vLLM) generation is one prompt at a time. That's the main reason the Stage-0 wall-clock estimate is conservative — and the main reason Stage 1 *has* to go to cloud GPU: vLLM's batched, paged-attention generation makes rollouts ~10–50× faster than `transformers.generate`, which is the difference between a 2-day Stage-1 run and a 2-week one.

## SFT has no rollouts

In SFT, there are **no rollouts** — we have ground-truth solutions, so it's just standard supervised next-token loss. Rollouts only show up once you cross over into RL/GRPO, where the policy has to *generate* candidates that the verifier scores.
