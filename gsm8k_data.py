"""
GSM8K dataset preparation and lightweight evaluation callback.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from transformers import TrainerCallback

from grpo_config import TrainingConfig


_GSM8K_GOLD_PATTERN = re.compile(r"####\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)")


def _extract_gold_answer(answer_text: str) -> Optional[float]:
    m = _GSM8K_GOLD_PATTERN.search(answer_text)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def load_gsm8k_test_split(gsm8k_disk_path: str) -> Dataset:
    gsm8k: DatasetDict = load_from_disk(gsm8k_disk_path)
    if "test" not in gsm8k:
        raise ValueError(f"Expected a DatasetDict with a 'test' split at {gsm8k_disk_path!r}")
    return gsm8k["test"]


def prepare_dataset(config: TrainingConfig, tokenizer: Any) -> Tuple[Dataset, Dataset]:
    """
    Build GRPO-compatible train/eval datasets with stable prompt strings.

    The downstream reward function assumes examples expose:
    - prompt: str
    - answer: float
    - question: str
    """
    gsm8k: DatasetDict = load_from_disk(config.gsm8k_disk_path)
    if "train" not in gsm8k:
        raise ValueError(f"Expected a DatasetDict with a 'train' split at {config.gsm8k_disk_path!r}")

    raw_train = gsm8k["train"]

    def to_example(ex: Dict[str, Any]) -> Dict[str, Any]:
        question = str(ex.get("question", "")).strip()
        answer_text = str(ex.get("answer", "")).strip()
        gold = _extract_gold_answer(answer_text)
        if gold is None:
            gold = 0.0

        prompt = f"Question:\n{question}\n\nAnswer:"

        if config.max_prompt_length and config.max_prompt_length > 0:
            ids = tokenizer(prompt, truncation=True, max_length=config.max_prompt_length)["input_ids"]
            prompt = tokenizer.decode(ids, skip_special_tokens=True)

        return {"prompt": prompt, "answer": float(gold), "question": question}

    processed = raw_train.map(to_example, remove_columns=list(raw_train.column_names))
    split = processed.train_test_split(
        test_size=max(0.0, min(1.0, 1.0 - float(config.train_split_ratio))),
        seed=config.seed,
        shuffle=True,
    )
    return split["train"], split["test"]


@dataclass
class GSM8KEvaluationCallback(TrainerCallback):
    """
    Periodically runs a small GSM8K accuracy probe during training.
    """

    tokenizer: Any
    test_dataset: Dataset
    batch_size: int = 64
    sample_size: float = 1.0

    def _normalize_num(self, x: Optional[float]) -> Optional[float]:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return None
        return float(x)

    def _extract_pred(self, text: str) -> Optional[float]:
        text = text.strip()
        if "####" in text:
            tail = text.split("####")[-1].strip().replace(",", "").replace("$", "")
            try:
                return float(tail)
            except ValueError:
                pass
        nums = re.findall(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?", text)
        if not nums:
            return None
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            return None

    def _iter_dataset(self, dataset: Dataset) -> Dataset:
        if self.sample_size >= 1.0:
            return dataset
        n = max(1, int(len(dataset) * float(self.sample_size)))
        return dataset.shuffle(seed=0).select(range(n))

    @torch.no_grad()
    def _evaluate(self, model: Any, device: torch.device) -> Dict[str, float]:
        ds = self._iter_dataset(self.test_dataset)

        correct = 0
        total = 0

        for start in range(0, len(ds), self.batch_size):
            batch = ds.select(range(start, min(len(ds), start + self.batch_size)))
            questions = [str(x["question"]).strip() for x in batch]
            prompts = [f"Question:\n{q}\n\nAnswer:" for q in questions]
            answers = [self._normalize_num(_extract_gold_answer(str(x.get("answer", "")))) for x in batch]

            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
            output_ids = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            decoded = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

            for text, gold in zip(decoded, answers):
                pred = self._normalize_num(self._extract_pred(text))
                if gold is None or pred is None:
                    total += 1
                    continue
                total += 1
                if abs(pred - gold) < 0.01:
                    correct += 1

        acc = float(correct) / float(total) if total else 0.0
        return {"gsm8k_acc": acc, "gsm8k_n": float(total)}

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        if model is None:
            return control
        if state.global_step == 0:
            return control
        if args.eval_steps and (state.global_step % int(args.eval_steps) != 0):
            return control

        device = next(model.parameters()).device
        metrics = self._evaluate(model, device)

        logger = kwargs.get("logger")
        if logger is not None:
            logger.info("gsm8k_probe step=%d acc=%.4f n=%d", state.global_step, metrics["gsm8k_acc"], int(metrics["gsm8k_n"]))
        return control

