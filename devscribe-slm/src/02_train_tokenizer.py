#!/usr/bin/env python3
"""
02_train_tokenizer.py - DevScribe 16,384-Vocab Byte-Level BPE Tokenizer

Trains a custom Byte-Level BPE tokenizer tailored for:
- Developer keywords (SQL, JSON, TypeScript, Mermaid, PlantUML)
- Multi-task control tokens (<|task:sql|>, <|task:hld|>, <|task:uml|>, <|task:erd|>)
- Chat structure tokens (<|user|>, <|assistant|>)
- Special tokens (<|pad|>, <|bos|>, <|eos|>, <|unk|>)

Saves Hugging Face compatible tokenizer artifacts for LlamaForCausalLM and llama.cpp.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Iterator, List

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from transformers import PreTrainedTokenizerFast

# Exact special tokens and IDs
SPECIAL_TOKENS = [
    "<|pad|>",           # 0
    "<|bos|>",           # 1
    "<|eos|>",           # 2
    "<|unk|>",           # 3
    "<|task:sql|>",      # 4
    "<|task:postgres|>", # 5
    "<|task:mongodb|>",  # 6
    "<|task:elastic|>",  # 7
    "<|user|>",          # 8
    "<|assistant|>"      # 9
]

TASK_TOKENS = [
    "<|task:sql|>",
    "<|task:postgres|>",
    "<|task:mongodb|>",
    "<|task:elastic|>"
]


def data_iterator(data_file: Path) -> Iterator[str]:
    """Yields formatted text strings from jsonl data."""
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found at: {data_file}")

    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            task = item.get("task", "")
            prompt = item.get("prompt", "")
            completion = item.get("completion", "")
            # Yield unified text format
            yield f"<|task:{task}|><|user|>\n{prompt}\n<|assistant|>\n{completion}"


def train_bpe_tokenizer(
    data_path: Path,
    output_dir: Path,
    vocab_size: int = 16384,
    min_frequency: int = 2
) -> PreTrainedTokenizerFast:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Training custom Byte-Level BPE Tokenizer (vocab_size={vocab_size})...")

    # 1. Initialize empty BPE model with unknown token
    model = BPE(unk_token="<|unk|>")
    tokenizer = Tokenizer(model)

    # 2. Byte-Level Pre-tokenizer (byte-fallback, lossless across all utf-8 characters)
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, trim_offsets=True)
    tokenizer.decoder = ByteLevelDecoder()

    # 3. Configure Trainer with exact special tokens order
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )

    # 4. Train on dataset iterator
    print(f"[*] Reading data from {data_path}...")
    tokenizer.train_from_iterator(data_iterator(data_path), trainer=trainer)

    # 5. Wrap into Hugging Face PreTrainedTokenizerFast
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        unk_token="<|unk|>",
        pad_token="<|pad|>",
        additional_special_tokens=TASK_TOKENS + ["<|user|>", "<|assistant|>"],
        clean_up_tokenization_spaces=False
    )

    # Pad vocabulary to exact target vocab_size (16,384) for strict LlamaConfig & GGUF alignment
    current_size = len(hf_tokenizer)
    if current_size < vocab_size:
        needed = vocab_size - current_size
        print(f"[*] Padding vocabulary with {needed} reserved tokens to reach {vocab_size}...")
        reserved = [f"<|reserved_{i}|>" for i in range(current_size, vocab_size)]
        hf_tokenizer.add_tokens(reserved)

    # 6. Save Hugging Face tokenizer artifacts
    hf_tokenizer.save_pretrained(output_dir)
    print(f"[+] Tokenizer saved to: {output_dir}")

    # 7. Verification and round-trip smoke test
    print("\n" + "=" * 55)
    print("Tokenizer Verification & Smoke Test")
    print("=" * 55)
    print(f"Vocab size: {len(hf_tokenizer)}")
    for tok in SPECIAL_TOKENS:
        tok_id = hf_tokenizer.convert_tokens_to_ids(tok)
        print(f"  {tok:<16} -> ID: {tok_id}")

    test_sample = (
        "<|bos|><|task:sql|><|user|>\n"
        "Find active users with email like '%@devscribe.com'\n"
        "<|assistant|>\n"
        "SELECT id, name FROM users WHERE email LIKE '%@devscribe.com' AND is_active = TRUE;<|eos|>"
    )
    encoded = hf_tokenizer.encode(test_sample)
    decoded = hf_tokenizer.decode(encoded, skip_special_tokens=False)

    print(f"\nOriginal text length: {len(test_sample)} chars")
    print(f"Encoded token count:  {len(encoded)} tokens")
    print(f"Decoded match:        {'EXACT MATCH [OK]' if decoded == test_sample else 'MISMATCH'}")
    print("=" * 55 + "\n")

    return hf_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Train DevScribe 16k Byte-Level BPE Tokenizer")
    parser.add_argument("--data_path", type=str, default="./data/train.jsonl", help="Training jsonl dataset")
    parser.add_argument("--output_dir", type=str, default="./tokenizer", help="Output directory for tokenizer")
    parser.add_argument("--vocab_size", type=int, default=16384, help="Target vocabulary size (default 16384)")
    parser.add_argument("--min_frequency", type=int, default=2, help="Minimum token frequency")
    args = parser.parse_args()

    train_bpe_tokenizer(
        data_path=Path(args.data_path),
        output_dir=Path(args.output_dir),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency
    )


if __name__ == "__main__":
    main()
