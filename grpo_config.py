"""
Project configuration, CLI parsing, and runtime setup for GRPO fine-tuning.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = "/app/models/deepseek-math-7b-base"
    output_dir: str = "./grpo_finetuned_model"

    num_train_epochs: int = 5
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 32
    learning_rate: float = 5e-6

    num_generations: int = 12
    temperature: float = 0.8
    max_new_tokens: int = 400

    max_prompt_length: int = 512
    train_split_ratio: float = 0.8

    eval_steps: int = 20
    save_steps: int = 20
    logging_steps: int = 20
    save_total_limit: int = 3

    seed: int = 42
    use_8bit: bool = False

    gsm8k_disk_path: str = "/app/data/gsm8k"

    eval_batch_size: int = 64
    eval_sample_size: float = 1.0

    enable_gradient_checkpointing: bool = True


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def setup_logging(*, device: torch.device) -> Tuple[logging.Logger, str]:
    """
    Configure console + file logging with stable formatting.
    """
    logger = logging.getLogger("grpo")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    output_dir = Path(os.getenv("GRPO_LOG_DIR", ".")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = str(output_dir / f"grpo_{device.type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    for h in list(logger.handlers):
        logger.removeHandler(h)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.info("logging_initialized device=%s log_file=%s", device, log_file)
    return logger, log_file


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GRPO fine-tuning for DeepSeek-Math on GSM8K.")
    p.add_argument("--model-name", default=TrainingConfig.model_name)
    p.add_argument("--output-dir", default=TrainingConfig.output_dir)
    p.add_argument("--gsm8k-disk-path", default=TrainingConfig.gsm8k_disk_path)
    p.add_argument("--seed", type=int, default=TrainingConfig.seed)

    p.add_argument("--num-train-epochs", type=int, default=TrainingConfig.num_train_epochs)
    p.add_argument("--per-device-train-batch-size", type=int, default=TrainingConfig.per_device_train_batch_size)
    p.add_argument("--gradient-accumulation-steps", type=int, default=TrainingConfig.gradient_accumulation_steps)
    p.add_argument("--learning-rate", type=float, default=TrainingConfig.learning_rate)

    p.add_argument("--num-generations", type=int, default=TrainingConfig.num_generations)
    p.add_argument("--temperature", type=float, default=TrainingConfig.temperature)
    p.add_argument("--max-new-tokens", type=int, default=TrainingConfig.max_new_tokens)

    p.add_argument("--eval-steps", type=int, default=TrainingConfig.eval_steps)
    p.add_argument("--save-steps", type=int, default=TrainingConfig.save_steps)
    p.add_argument("--logging-steps", type=int, default=TrainingConfig.logging_steps)
    p.add_argument("--save-total-limit", type=int, default=TrainingConfig.save_total_limit)

    p.add_argument("--use-8bit", action="store_true", default=TrainingConfig.use_8bit)
    p.add_argument("--no-gradient-checkpointing", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False, help="Build trainer and exit without training.")
    p.add_argument("--train", action="store_true", default=False, help="Run GRPO training.")
    return p

