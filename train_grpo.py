"""
GRPO fine-tuning pipeline for DeepSeek-Math-7B-Base on GSM8K, with a graded reward signal.
"""

from __future__ import annotations

import logging
import os
import random
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from grpo_config import TrainingConfig, build_arg_parser, set_global_seed, setup_logging
from gsm8k_data import GSM8KEvaluationCallback, load_gsm8k_test_split, prepare_dataset


os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BAR", "1")
warnings.filterwarnings("ignore")


class GSM8KRewardSignal:
    """
    GSM8K reward signal used by GRPO:
    - full credit for correct answers
    - scaled partial credit for near-misses
    - small non-zero reward for substantive, unparseable attempts
    """

    _ANSWER_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
        re.compile(p, flags=re.IGNORECASE | re.MULTILINE)
        for p in (
            r"(?:the answer is|answer:)\s*\$?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)",
            r"(?:equals?|=)\s*\$?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)",
            r"(?:total|sum|result|final answer)\s*(?:is|:|=)?\s*\$?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)",
            r"therefore,?\s*\$?([+-]?\d+(?:,\d{3})*(?:\.\d+)?)",
        )
    )

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def extract_numerical_answer(self, text: str) -> Optional[float]:
        if "####" in text:
            tail = text.split("####")[-1].strip()
            tail = tail.replace(",", "").replace("$", "")
            try:
                return float(tail)
            except ValueError:
                pass

        for pattern in self._ANSWER_PATTERNS:
            matches = pattern.findall(text)
            if matches:
                try:
                    return float(str(matches[-1]).replace(",", "").replace("$", ""))
                except ValueError:
                    continue

        numbers = re.findall(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?", text)
        if numbers:
            try:
                return float(numbers[-1].replace(",", ""))
            except ValueError:
                return None
        return None

    def analyze_response_quality(self, response: str) -> Dict[str, Any]:
        response_lc = response.lower()

        calculation_indicators = ("=", "+", "-", "*", "/", "multiply", "divide", "add", "subtract")
        has_calculation = any(indicator in response_lc for indicator in calculation_indicators)

        sentences = [s.strip() for s in re.split(r"[.!?]+", response) if s.strip()]
        sentence_count = len(sentences)
        has_steps = ("step" in response_lc) or (sentence_count > 1)

        reasoning_words = (
            "therefore",
            "because",
            "since",
            "so",
            "thus",
            "hence",
            "first",
            "then",
            "next",
            "finally",
            "need",
            "must",
        )
        has_reasoning = any(w in response_lc for w in reasoning_words)
        has_numbers = bool(re.search(r"\d", response))
        response_length = len(response)

        return {
            "has_calculation": has_calculation,
            "has_steps": has_steps,
            "has_reasoning": has_reasoning,
            "has_numbers": has_numbers,
            "response_length": response_length,
            "sentence_count": sentence_count,
        }

    def compute_unparseable_reward(
        self,
        response: str,
        correct_answer: float,
        quality: Dict[str, Any],
        question: Optional[str] = None,
    ) -> float:
        response_length = int(quality.get("response_length", 0))
        has_calculation = bool(quality.get("has_calculation", False))
        has_steps = bool(quality.get("has_steps", False))
        has_numbers = bool(quality.get("has_numbers", False))

        if response_length < 20:
            return 0.0

        reward = 0.05
        if has_calculation:
            reward += 0.05
        if has_steps:
            reward += 0.05
        if has_numbers:
            reward += 0.05
        if response_length > 100:
            reward += 0.05
        if response_length >= 200:
            reward += 0.05

        self.logger.info("UNPARSEABLE")
        self.logger.info("expected=%s reward=%.3f", correct_answer, reward)
        return min(0.3, reward)

    def compute_correct_reward(
        self,
        response: str,
        predicted: float,
        correct_answer: float,
        quality: Dict[str, Any],
        question: Optional[str] = None,
    ) -> float:
        reward = 1.0
        if quality.get("has_steps", False):
            reward += 0.1
        if quality.get("response_length", 0) > 100:
            reward += 0.1
        if quality.get("has_reasoning", False):
            reward += 0.05
        if quality.get("has_calculation", False):
            reward += 0.05

        reward = min(reward, 1.3)
        self.logger.info("CORRECT predicted=%s expected=%s reward=%.3f", predicted, correct_answer, reward)
        return reward

    def compute_wrong_reward(
        self,
        response: str,
        predicted: float,
        correct_answer: float,
        quality: Dict[str, Any],
        question: Optional[str] = None,
    ) -> float:
        if correct_answer != 0:
            relative_error = abs(predicted - correct_answer) / abs(correct_answer)
        else:
            relative_error = abs(predicted - correct_answer)

        if relative_error < 0.01:
            reward = 0.9
        elif relative_error < 0.05:
            reward = 0.7
        elif relative_error < 0.10:
            reward = 0.5
        elif relative_error < 0.30:
            reward = 0.3
        else:
            reward = 0.1

        if quality.get("has_calculation", False) and quality.get("has_steps", False):
            reward += 0.1
        elif quality.get("response_length", 0) > 100 and quality.get("has_calculation", False):
            reward += 0.05

        if quality.get("response_length", 0) > 100:
            reward += 0.02

        reward = max(0.1, min(0.9, reward))
        self.logger.info(
            "WRONG predicted=%s expected=%s rel_err=%.4f reward=%.3f",
            predicted,
            correct_answer,
            relative_error,
            reward,
        )
        return reward

    def compute_reward(self, response: str, correct_answer: float, question: Optional[str] = None) -> float:
        predicted = self.extract_numerical_answer(response)
        quality = self.analyze_response_quality(response)

        if predicted is None:
            return self.compute_unparseable_reward(response, correct_answer, quality, question)
        if abs(predicted - correct_answer) < 0.01:
            return self.compute_correct_reward(response, predicted, correct_answer, quality, question)
        return self.compute_wrong_reward(response, predicted, correct_answer, quality, question)


def load_tokenizer(model_name: str) -> Any:
    is_local = os.path.exists(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=is_local)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(model_name: str, use_8bit: bool, device: torch.device) -> Any:
    is_local = os.path.exists(model_name)
    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        "use_cache": True,
        "local_files_only": is_local,
    }
    if use_8bit:
        model_kwargs["load_in_8bit"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.to(device)
    return model


def build_prompt_lookup(train_dataset: Any) -> Dict[str, Tuple[float, str]]:
    prompt2ans: Dict[str, Tuple[float, str]] = {}
    for item in train_dataset:
        prompt2ans[item["prompt"]] = (float(item["answer"]), str(item["question"]))
    return prompt2ans


def build_grpo_config(config: TrainingConfig, tokenizer: Any) -> GRPOConfig:
    return GRPOConfig(
        num_generations=config.num_generations,
        temperature=config.temperature,
        generation_kwargs={
            "max_new_tokens": config.max_new_tokens,
            "temperature": config.temperature,
            "top_p": 0.95,
            "do_sample": True,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        },
        generation_batch_size=min(96, config.per_device_train_batch_size * config.num_generations),
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_grad_norm=1.0,
        adam_beta1=0.9,
        adam_beta2=0.95,
        weight_decay=0.1,
        logging_steps=config.logging_steps,
        eval_steps=config.eval_steps,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        seed=config.seed,
        bf16=True if torch.cuda.is_available() else False,
        fp16=False,
        remove_unused_columns=False,
        push_to_hub=False,
        report_to=[],
    )


def make_reward_function(
    *,
    config: TrainingConfig,
    logger: logging.Logger,
    reward_model: GSM8KRewardSignal,
    prompt2ans: Dict[str, Tuple[float, str]],
) -> Any:
    def compute_rewards(prompts: List[str], completions: List[str], **_: Any) -> List[float]:
        rewards: List[float] = [0.0 for _ in range(len(completions))]

        seen: set[str] = set()
        unique_prompts: List[str] = []
        for p in prompts:
            if p not in seen:
                unique_prompts.append(p)
                seen.add(p)

        logger.info(
            "reward_batch total_prompts=%d total_completions=%d unique_prompts=%d generations=%d",
            len(prompts),
            len(completions),
            len(unique_prompts),
            config.num_generations,
        )

        for unique_prompt in unique_prompts:
            indices = [idx for idx, p in enumerate(prompts) if p == unique_prompt]
            group_completions = [completions[idx] for idx in indices]
            correct_answer, question = prompt2ans.get(unique_prompt, (0.0, "Unknown question"))

            raw: List[float] = []
            for completion in group_completions:
                raw.append(reward_model.compute_reward(completion, correct_answer, question))

            if len(raw) > 1:
                mean_reward = float(sum(raw) / len(raw))
                normalized = [r - mean_reward for r in raw]
            else:
                normalized = [0.0]

            for idx, norm in zip(indices, normalized):
                rewards[idx] = float(norm)

        return rewards

    return compute_rewards


def main() -> int:
    args = build_arg_parser().parse_args()

    config = TrainingConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_generations=args.num_generations,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        seed=args.seed,
        use_8bit=args.use_8bit,
        gsm8k_disk_path=args.gsm8k_disk_path,
        enable_gradient_checkpointing=not args.no_gradient_checkpointing,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger, log_file = setup_logging(device=device)
    logger.info("device=%s log_file=%s", device, log_file)

    set_global_seed(config.seed)

    tokenizer = load_tokenizer(config.model_name)
    model = load_model(config.model_name, config.use_8bit, device)

    if config.enable_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    train_dataset, eval_dataset = prepare_dataset(config, tokenizer)
    test_dataset = load_gsm8k_test_split(config.gsm8k_disk_path)

    eval_callback = GSM8KEvaluationCallback(
        tokenizer=tokenizer,
        test_dataset=test_dataset,
        batch_size=config.eval_batch_size,
        sample_size=config.eval_sample_size,
    )

    reward_model = GSM8KRewardSignal(logger=logger)
    prompt2ans = build_prompt_lookup(train_dataset)

    grpo_args = build_grpo_config(config, tokenizer)
    reward_func = make_reward_function(config=config, logger=logger, reward_model=reward_model, prompt2ans=prompt2ans)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func,
        args=grpo_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.add_callback(eval_callback)

    logger.info(
        "trainer_ready train=%d eval=%d test=%d generations=%d effective_batch=%d",
        len(train_dataset),
        len(eval_dataset),
        len(test_dataset),
        config.num_generations,
        config.per_device_train_batch_size * config.gradient_accumulation_steps,
    )

    if args.dry_run or not args.train:
        logger.info("dry_run=%s train_flag=%s: exiting without training.", args.dry_run, args.train)
        return 0

    trainer.train()
    trainer.save_model(config.output_dir)
    logger.info("training_complete output_dir=%s", config.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

