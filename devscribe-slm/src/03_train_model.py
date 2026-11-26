#!/usr/bin/env python3
"""
03_train_model.py - DevScribe SLM Training Pipeline (From Scratch)

Initializes and trains a ~135M parameter LlamaForCausalLM completely from scratch
(random weights) using prompt loss masking for multi-task instruction fine-tuning.

Tasks supported:
- <|task:sql|>
- <|task:hld|>
- <|task:uml|>
- <|task:erd|>

Hardware: Automatically detects CUDA (bf16/fp16), Apple MPS, or CPU fallback.
"""

import os
import sys
import math
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    get_cosine_schedule_with_warmup
)
from tqdm import tqdm


# =====================================================================
# DATASET & PROMPT LOSS MASKING
# =====================================================================

class MultiTaskDataset(Dataset):
    """
    Dataset implementing prompt loss masking for causal language modeling.
    
    Tokens in the prompt:
      <|bos|><|task:{task}|><|user|>\n{prompt}\n<|assistant|>\n
    receive label = -100 so cross-entropy loss is computed ONLY on completion tokens.
    """
    def __init__(
        self,
        data_path: Path,
        tokenizer: PreTrainedTokenizerFast,
        max_seq_len: int = 1024,
        max_samples: Optional[int] = None
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples = []

        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found at: {data_path}")

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.samples.append(json.loads(line))
                if max_samples and len(self.samples) >= max_samples:
                    break

        print(f"[*] Loaded {len(self.samples)} samples from {data_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.samples[idx]
        task = item.get("task", "sql")
        prompt = item.get("prompt", "")
        completion = item.get("completion", "")

        # Format prompt prefix and completion
        prompt_text = f"<|bos|><|task:{task}|><|user|>\n{prompt}\n<|assistant|>\n"
        completion_text = f"{completion}<|eos|>"

        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        completion_ids = self.tokenizer.encode(completion_text, add_special_tokens=False)

        input_ids = prompt_ids + completion_ids
        # Prompt tokens have label -100 (ignored in loss computation)
        labels = [-100] * len(prompt_ids) + completion_ids

        # Truncate to max_seq_len
        if len(input_ids) > self.max_seq_len:
            input_ids = input_ids[:self.max_seq_len]
            labels = labels[:self.max_seq_len]

        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "task": task
        }


def collate_fn(batch: List[Dict[str, Any]], pad_token_id: int = 0) -> Dict[str, torch.Tensor]:
    """Collates and dynamically pads batches to maximum length in batch."""
    max_len = max(len(item["input_ids"]) for item in batch)

    batch_input_ids = []
    batch_labels = []
    batch_attention_mask = []

    for item in batch:
        seq_len = len(item["input_ids"])
        pad_len = max_len - seq_len

        # Right-padding
        input_ids = torch.cat([item["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        labels = torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        attention_mask = torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])

        batch_input_ids.append(input_ids)
        batch_labels.append(labels)
        batch_attention_mask.append(attention_mask)

    return {
        "input_ids": torch.stack(batch_input_ids),
        "labels": torch.stack(batch_labels),
        "attention_mask": torch.stack(batch_attention_mask)
    }


# =====================================================================
# HARDWARE & PRECISION SETUP
# =====================================================================

def detect_device_and_dtype() -> Tuple[torch.device, torch.dtype, str]:
    """Detects available acceleration hardware and optimal precision."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        # Check bfloat16 support
        if torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
            precision_str = "bfloat16"
        else:
            dtype = torch.float16
            precision_str = "float16"
        print(f"[+] Hardware: CUDA GPU ({device_name}) with {precision_str} precision")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "Apple Silicon (MPS)"
        dtype = torch.float32  # MPS float32 is stable for training from scratch
        precision_str = "float32 (MPS)"
        print(f"[+] Hardware: {device_name} with {precision_str}")
    else:
        device = torch.device("cpu")
        device_name = "CPU Fallback"
        dtype = torch.float32
        precision_str = "float32"
        print(f"[*] Hardware: {device_name} with {precision_str}")

    return device, dtype, precision_str


# =====================================================================
# MODEL INITIALIZATION (FROM SCRATCH)
# =====================================================================

def initialize_model_from_scratch(
    config_path: Path,
    vocab_size: int = 16384
) -> LlamaForCausalLM:
    """
    Initializes LlamaForCausalLM strictly from scratch using LlamaConfig.
    Guarantees no pre-trained weights are loaded.
    """
    print(f"[*] Loading model configuration from: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    # Ensure vocab_size matches
    config_dict["vocab_size"] = vocab_size

    config = LlamaConfig(**config_dict)

    print("[*] Initializing LlamaForCausalLM from scratch (random initial weights)...")
    # NEVER use .from_pretrained() here
    model = LlamaForCausalLM(config)

    # Calculate model parameter statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "=" * 55)
    print("DevScribe SLM Architecture Summary")
    print("=" * 55)
    print(f"Architecture:             {config.architectures[0] if config.architectures else 'LlamaForCausalLM'}")
    print(f"Total Parameters:         {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"Trainable Parameters:     {trainable_params:,} ({trainable_params / 1e6:.2f}M)")
    print(f"Hidden Size:              {config.hidden_size}")
    print(f"Intermediate Size:        {config.intermediate_size}")
    print(f"Hidden Layers:            {config.num_hidden_layers}")
    print(f"Attention Heads:          {config.num_attention_heads}")
    print(f"Key/Value Heads (GQA):    {config.num_key_value_heads}")
    print(f"Vocabulary Size:          {config.vocab_size}")
    print(f"Max Position Embeddings:  {config.max_position_embeddings}")
    print(f"Tie Word Embeddings:      {config.tie_word_embeddings}")
    print("=" * 55 + "\n")

    return model


# =====================================================================
# EVALUATION LOOP
# =====================================================================

@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    dtype: torch.dtype
) -> float:
    """Evaluates validation cross-entropy loss."""
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        use_autocast = device.type in ["cuda", "cpu"]
        device_type = device.type if device.type in ["cuda", "cpu"] else "cpu"

        with torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=use_autocast):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss

        if not torch.isnan(loss) and not torch.isinf(loss):
            total_loss += loss.item()
            total_batches += 1

    model.train()
    return total_loss / max(total_batches, 1)


# =====================================================================
# TRAINING LOOP
# =====================================================================

def train(
    model: LlamaForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    train_dataset: Dataset,
    val_dataset: Dataset,
    output_dir: Path,
    epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 50,
    max_steps: Optional[int] = None,
    save_steps: int = 100,
    eval_steps: int = 50,
    logging_steps: int = 10
):
    output_dir.mkdir(parents=True, exist_ok=True)
    device, dtype, precision_str = detect_device_and_dtype()
    model = model.to(device)
    model.train()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_token_id=tokenizer.pad_token_id or 0)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_token_id=tokenizer.pad_token_id or 0)
    )

    # Optimizer (AdamW with decoupled weight decay)
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in ["bias", "layernorm", "rms_norm"]):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer_grouped_parameters = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0}
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=learning_rate, betas=(0.9, 0.95))

    total_training_steps = (len(train_loader) // gradient_accumulation_steps) * epochs
    if max_steps and max_steps < total_training_steps:
        total_training_steps = max_steps

    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(total_training_steps, 1)
    )

    print(f"[*] Commencing training:")
    print(f"    Epochs:                 {epochs}")
    print(f"    Per-device Batch Size:  {batch_size}")
    print(f"    Grad Accumulation:      {gradient_accumulation_steps}")
    print(f"    Effective Batch Size:   {batch_size * gradient_accumulation_steps}")
    print(f"    Total Optimizer Steps:  {total_training_steps}")
    print(f"    Learning Rate:          {learning_rate}")
    print("-" * 55)

    global_step = 0
    running_loss = 0.0
    best_val_loss = float("inf")
    start_time = time.time()

    progress_bar = tqdm(total=total_training_steps, desc="Training Steps")

    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} ---")
        epoch_loss = 0.0
        step_in_epoch = 0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            use_autocast = device.type in ["cuda", "cpu"]
            device_type = device.type if device.type in ["cuda", "cpu"] else "cpu"

            with torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=use_autocast):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss / gradient_accumulation_steps

            loss.backward()
            running_loss += loss.item() * gradient_accumulation_steps
            epoch_loss += loss.item() * gradient_accumulation_steps

            if (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                progress_bar.update(1)

                if global_step % logging_steps == 0:
                    avg_loss = running_loss / logging_steps
                    current_lr = scheduler.get_last_lr()[0]
                    progress_bar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{current_lr:.2e}"})
                    running_loss = 0.0

                if global_step % eval_steps == 0:
                    val_loss = evaluate_model(model, val_loader, device, dtype)
                    print(f"\n[*] Step {global_step}: Val Loss = {val_loss:.4f}")
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_checkpoint = output_dir / "best_checkpoint"
                        print(f"[+] New best model! Saving to {best_checkpoint}...")
                        model.save_pretrained(best_checkpoint)
                        tokenizer.save_pretrained(best_checkpoint)

                if max_steps and global_step >= max_steps:
                    print(f"\n[*] Reached max_steps ({max_steps}). Ending training.")
                    break

        if max_steps and global_step >= max_steps:
            break

    progress_bar.close()
    elapsed = time.time() - start_time
    print(f"\n[+] Training finished in {elapsed:.2f}s ({elapsed/60:.2f} mins)")

    # Save final model checkpoint and tokenizer
    final_output = output_dir / "final_checkpoint"
    print(f"[*] Saving final model checkpoint to: {final_output}...")
    model.save_pretrained(final_output)
    tokenizer.save_pretrained(final_output)

    # Save generation config
    gen_config = {
        "bos_token_id": tokenizer.bos_token_id or 1,
        "eos_token_id": tokenizer.eos_token_id or 2,
        "pad_token_id": tokenizer.pad_token_id or 0,
        "max_new_tokens": 512,
        "temperature": 0.2,
        "top_p": 0.95
    }
    with open(final_output / "generation_config.json", "w", encoding="utf-8") as f:
        json.dump(gen_config, f, indent=2)

    print(f"[+] All artifacts successfully saved to: {final_output}\n")


# =====================================================================
# CLI ENTRYPOINT
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="DevScribe SLM Training & Fine-Tuning")
    parser.add_argument("--config_path", type=str, default="./configs/model_config.json", help="Path to model config")
    parser.add_argument("--tokenizer_dir", type=str, default="./tokenizer", help="Directory with trained tokenizer")
    parser.add_argument("--train_data", type=str, default="./data/train.jsonl", help="Training dataset JSONL")
    parser.add_argument("--val_data", type=str, default="./data/val.jsonl", help="Validation dataset JSONL")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Path to existing checkpoint to resume / fine-tune from")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per step")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--max_seq_len", type=int, default=1024, help="Max sequence length")
    parser.add_argument("--max_steps", type=int, default=None, help="Cap training at max optimizer steps")
    parser.add_argument("--smoke_test", action="store_true", help="Quick smoke test mode (20 steps on small subset)")
    args = parser.parse_args()

    tokenizer_path = Path(args.tokenizer_dir)
    print(f"[*] Loading tokenizer from {tokenizer_path}...")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_path))

    # Initialize model: either load from existing checkpoint or start from scratch
    if args.checkpoint_dir and Path(args.checkpoint_dir).exists():
        print(f"[*] Resuming/Fine-tuning from existing checkpoint: {args.checkpoint_dir}")
        model = LlamaForCausalLM.from_pretrained(args.checkpoint_dir)
        print(f"[+] Successfully loaded {sum(p.numel() for p in model.parameters()):,} parameters from checkpoint.")
    else:
        # Initialize model from scratch
        print("[*] Initializing model with random weights from scratch...")
        model = initialize_model_from_scratch(
            config_path=Path(args.config_path),
            vocab_size=len(tokenizer)
        )

    # Smoke test mode configuration
    max_samples = 64 if args.smoke_test else None
    max_steps = 20 if args.smoke_test else args.max_steps
    epochs = 1 if args.smoke_test else args.epochs
    eval_steps = 10 if args.smoke_test else 50
    logging_steps = 5 if args.smoke_test else 10

    if args.smoke_test:
        print("[!] Running in SMOKE TEST mode (fast verification of forward/backward pass & saving)...")

    train_dataset = MultiTaskDataset(
        data_path=Path(args.train_data),
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        max_samples=max_samples
    )

    val_dataset = MultiTaskDataset(
        data_path=Path(args.val_data),
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        max_samples=32 if args.smoke_test else None
    )

    train(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        output_dir=Path(args.output_dir),
        epochs=epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_steps=5 if args.smoke_test else 50,
        max_steps=max_steps,
        eval_steps=eval_steps,
        logging_steps=logging_steps
    )


if __name__ == "__main__":
    main()
