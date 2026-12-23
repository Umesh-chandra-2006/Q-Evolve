"""GRPO smoke test: LoRA on Qwen2.5-0.5B-Instruct with vLLM in the same process.

Full run (GPU):  python -m qevolve.evolve.smoke
Dry run (CPU):   python -m qevolve.evolve.smoke --dry-run

The dry run takes 1 step with a tiny random model and downloads nothing.
"""

import re
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import typer

from qevolve.io import write_json_atomic

CONFIG = Path("configs/smoke/grpo.yaml")
INSTRUCTION = "Solve the problem step by step. End with the final answer as a number."
# A minus sign after a digit is a subtraction, not part of the number.
NUMBER = re.compile(r"(?<!\d)-?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?")
DRY_RUN = {
    "max_steps": 1,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 1,
    "num_generations": 2,
    "max_completion_length": 8,
    "bf16": False,
    "use_vllm": False,
    "use_cpu": True,
}
CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def final_number(text: str) -> Decimal | None:
    """Return the last number in the text, or None if there is none."""
    numbers = NUMBER.findall(text)
    return Decimal(numbers[-1].replace(",", "")) if numbers else None


def exact_match(completions: list[Any], answer: list[str], **_: Any) -> list[float]:
    """Reward 1.0 when the final number of a completion equals the final number of its answer."""
    predicted = [final_number(completion[-1]["content"]) for completion in completions]
    return [
        float(p is not None and p == final_number(a))
        for p, a in zip(predicted, answer, strict=True)
    ]


def to_row(question: str, answer: str) -> dict[str, Any]:
    """Turn a GSM8K item into a chat prompt with its reference answer."""
    messages = [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": question},
    ]
    return {"prompt": messages, "answer": answer}


def tiny_model() -> tuple[Any, Any]:
    """Return a random two-layer Qwen2 model and a byte-level tokenizer, built without downloads."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=CHAT_TEMPLATE,
    )
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        bos_token_id=None,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return Qwen2ForCausalLM(config), tokenizer


def run(config: dict[str, Any], out_dir: Path, dry_run: bool = False) -> list[dict[str, Any]]:
    """Train, print the reward of each step, and save config.json and rewards.json in out_dir."""
    from datasets import Dataset, load_dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    config = {**config, "dry_run": dry_run}
    if dry_run:
        config |= {"model": "tiny-random", "n_questions": 2, "grpo": config["grpo"] | DRY_RUN}
    set_seed(config["seed"])
    if dry_run:
        model, tokenizer = tiny_model()
        rows = [to_row(f"What is {n} + 1?", f"#### {n + 1}") for n in range(config["n_questions"])]
    else:
        model, tokenizer = config["model"], None
        data = load_dataset("openai/gsm8k", "main", split=f"train[:{config['n_questions']}]")
        rows = [to_row(item["question"], item["answer"]) for item in data]

    write_json_atomic(out_dir / "config.json", config)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=exact_match,
        args=GRPOConfig(output_dir=str(out_dir), seed=config["seed"], **config["grpo"]),
        train_dataset=Dataset.from_list(rows),
        peft_config=LoraConfig(**config["lora"]),
    )
    trainer.train()

    rewards = [
        {"step": log["step"], "reward": log["reward"]}
        for log in trainer.state.log_history
        if "reward" in log
    ]
    for row in rewards:
        print(f"step {row['step']}: reward {row['reward']:.3f}")
    write_json_atomic(out_dir / "rewards.json", {"rewards": rewards})
    return rewards


def main(
    config: Annotated[Path, typer.Option(help="The YAML config.")] = CONFIG,
    out_dir: Annotated[Path, typer.Option(help="Where results go.")] = Path("runs/smoke-grpo"),
    dry_run: Annotated[bool, typer.Option("--dry-run", help="1 CPU step, tiny model.")] = False,
) -> None:
    """Run the GRPO smoke test."""
    import yaml

    run(yaml.safe_load(config.read_text()), out_dir, dry_run)


if __name__ == "__main__":
    typer.run(main)
