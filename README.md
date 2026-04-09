# GRPO Fine-Tuning for DeepSeek-Math-7B on GSM8K

A reproducible, modular implementation of a GRPO-based reinforcement learning fine-tuning pipeline with a graded reward signal for mathematical reasoning.

---

## Overview

This repository refactors an experimental GRPO workflow into a clean, production-oriented Python codebase for fine-tuning large language models on mathematical reasoning tasks.

The pipeline fine-tunes **DeepSeek-Math-7B-Base** on the **GSM8K** dataset using **TRL's GRPO (Group Relative Policy Optimization)**, incorporating a graded reward mechanism inspired by reinforcement learning approaches such as PPO (Schulman et al., 2017) and subsequent RLHF methodologies.

The key contributions of this implementation are:

- A **graded reward function** that assigns partial credit to near-correct reasoning paths, encouraging structured problem solving rather than binary correctness.
- A **group-relative normalization strategy** that stabilizes policy updates across sampled generations.
- A lightweight **evaluation callback** for monitoring GSM8K performance during training.
- A modular and extensible codebase designed for experimentation and reproducibility.

---

## Repository Structure

The project is organized into three primary modules:

- `train_grpo.py`  
  Main training entrypoint. Handles model initialization, tokenizer setup, reward function definition, GRPO trainer configuration, and execution of the training loop.

- `gsm8k_data.py`  
  Responsible for dataset loading, preprocessing, train-validation splitting, and evaluation callbacks. Includes utilities for probing model performance on GSM8K during training.

- `grpo_config.py`  
  Defines configuration via a dataclass, CLI argument parsing, deterministic seeding, and logging utilities.

---

## Requirements

The implementation assumes an environment with the following dependencies installed:

- `torch`
- `transformers`
- `datasets`
- `trl`

In addition, the pipeline expects a **preprocessed GSM8K dataset stored on disk**, compatible with `datasets.load_from_disk`.

Specify the dataset path using:

```bash
--gsm8k-disk-path
```

---

## Usage

All commands should be executed from the `PRACTICAL/PROJECTS` directory.

### Dry Run

Validate configuration, paths, and initialization without starting training:

```bash
python train_grpo.py --dry-run
```

---

### Training

Start full fine-tuning with:

```bash
python train_grpo.py --train \
  --model-name "/app/models/deepseek-math-7b-base" \
  --gsm8k-disk-path "/app/data/gsm8k" \
  --output-dir "./grpo_finetuned_model"
```

---

### Key Hyperparameters

The training pipeline exposes several important knobs:

* `--num-train-epochs`
* `--per-device-train-batch-size`
* `--gradient-accumulation-steps`
* `--learning-rate`
* `--num-generations`
* `--temperature`
* `--max-new-tokens`

These parameters directly influence exploration, convergence stability, and reward optimization behavior in GRPO.

---

## Design Notes

### Determinism and Reproducibility

The implementation enforces deterministic behavior through global seeding. This is critical for comparing reward trajectories and ensuring consistent RL training outcomes.

### Reward Function Design

The reward function is designed to address a key limitation in standard RLHF pipelines: sparse reward signals.

Instead of binary correctness, this system uses a **graded reward structure**:

* Full reward for exact solutions
* Partial reward for structurally correct reasoning with minor deviations
* Non-zero reward for meaningful intermediate reasoning even when final parsing fails

This approach aligns with recent work in **process supervision** and **reasoning-aware RL**, where intermediate reasoning steps are explicitly encouraged rather than only final outputs.

### Group Relative Policy Optimization (GRPO)

GRPO builds on ideas from policy gradient methods and eliminates the need for a learned value function by using **relative comparisons within a sampled group**.

For each prompt, multiple generations are sampled and normalized relative to the group mean reward. This reduces variance and improves training stability, similar in spirit to techniques used in PPO while simplifying the optimization objective.

### Evaluation Strategy

A lightweight GSM8K evaluation callback is integrated into the training loop. This provides periodic feedback on:

* Accuracy on held-out examples
* Consistency of reasoning outputs
* Stability of the reward function

---

## GRPO-FFT-deepseek-7b-Base

This repository also includes a standalone script:

* `GRPO-FineTuning.py`

This script encapsulates the full training workflow, including dataset preparation, reward computation, evaluation, and logging.

### Features

* Loads **DeepSeek-Math-7B-Base** from a local path or Hugging Face Hub
* Prepares **GSM8K** using existing dataset utilities
* Implements a **graded reward function** with structured reasoning incentives
* Integrates evaluation via `utils.GSM8KEvaluationCallback`
* Provides detailed logging for debugging and analysis

---

## Quick Start

### Dry Run

```bash
python PRACTICAL/PROJECTS/GRPO-FineTuning.py --dry-run
```

### Training

```bash
python PRACTICAL/PROJECTS/GRPO-FineTuning.py --train
```

---

### Advanced Example

```bash
python PRACTICAL/PROJECTS/GRPO-FineTuning.py \
  --train \
  --model-name "/app/models/deepseek-math-7b-base" \
  --gsm8k-disk-path "/app/data/gsm8k" \
  --output-dir "./grpo_finetuned_model" \
  --num-generations 12 \
  --temperature 0.8 \
  --max-new-tokens 400
```

---

## Additional Configuration

* `--model-name`
  Path or identifier for the base model

* `--gsm8k-disk-path`
  Dataset path compatible with `datasets.load_from_disk`

* `--output-dir`
  Directory for checkpoints and final model artifacts

* `--use-8bit`
  Enables memory-efficient loading

* `--no-gradient-checkpointing`
  Disables gradient checkpointing for higher throughput when memory allows

---

## Notes on Compute

Training large language models with GRPO is computationally intensive. Ensure access to suitable GPU resources, particularly for multi-generation sampling and gradient accumulation.

---

## References

* Schulman et al., 2017. *Proximal Policy Optimization Algorithms*
* OpenAI, 2022. *Training language models to follow instructions with human feedback*
* Recent work on process supervision and reasoning in LLMs, including DeepSeek and related architectures

---

## Repository

* GitHub: `AnubhavKarki`
* Repository: `GRPO-FFT-deepseek-7b-Base`