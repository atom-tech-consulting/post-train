# TRL primer

Background reference for the Stage 0 / Stage 1 plans. Covers what TRL is, what trainers it provides, and where it actually runs.

## What is TRL

**TRL = Transformer Reinforcement Learning** — HuggingFace's first-party library for post-training. Sits on top of `transformers` + `accelerate` + `peft`. It bundles trainers for the common post-training algorithms:

| Trainer | What it does |
|---|---|
| `SFTTrainer` | Supervised fine-tuning on chat-formatted data |
| `DPOTrainer` | Direct Preference Optimization (paired preference data) |
| `RewardTrainer` | Training a reward model |
| `PPOTrainer` | Classic RLHF with critic |
| `GRPOTrainer` | What we use — reward-callback-driven GRPO |

For us, TRL gives us a maintained `GRPOTrainer` so we don't reimplement the loop, plus native LoRA wiring through PEFT and built-in distributed/accelerate support. We pass a Python callable as the reward function and TRL handles the rest of the loop (sampling, advantage computation, gradient updates, logging).

## Where TRL runs

**Local.** TRL is just an open-source Python library (`pip install trl`). It runs wherever your Python process runs — Mac Studio, an EC2 box, a RunPod container, your laptop. There's no managed HF service involved in the actual training.

The HuggingFace account / Hub is only used for adjacent things:

- **Pulling the base model weights** (`Qwen/Qwen2.5-1.5B-Instruct`) when you first load it. After the first download it's cached locally.
- *Optionally* pushing checkpoints back to the Hub (private repo).
- *Optionally* logging metrics to HF's experiment tracker (we'd more likely use wandb or local tensorboard).

So for our plan:

- **Stage 0**: TRL + the model weights run **entirely on the Mac Studio Ultra**. No cloud, no HF compute. Network only on first weight download.
- **Stage 1**: TRL runs **on the cloud GPU we rent** (e.g. a RunPod A100). Same library, same code, just executed on a different machine. The choice of cloud provider is independent of HF.

HF *does* sell hosted compute (AutoTrain for managed fine-tuning, Inference Endpoints for serving) — but those are separate products and we don't use them here. We're just using HF's open-source Python libraries on hardware we control.
