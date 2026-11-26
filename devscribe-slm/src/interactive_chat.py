#!/usr/bin/env python3
"""
interactive_chat.py - Interactive CLI tester for DevScribe SLM

Quickly test prompts for any of the 4 tasks:
1. sql  - Natural language query to SQL
2. hld  - System design to React Flow JSON
3. uml  - Requirements to Mermaid class/sequence diagram
4. erd  - Schema to Mermaid Entity-Relationship diagram
"""

import os
import sys
import argparse
from pathlib import Path
import torch
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

TASKS = ["sql", "postgres", "mongodb", "elastic"]

def main():
    parser = argparse.ArgumentParser(description="Interactive DevScribe SLM Tester")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints/final_checkpoint", help="Path to model checkpoint")
    parser.add_argument("--task", type=str, default="sql", choices=TASKS, help="Task type (sql, postgres, mongodb, elastic)")
    parser.add_argument("--prompt", type=str, default=None, help="Optional direct prompt to run")
    parser.add_argument("--max_tokens", type=int, default=256, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint_dir)
    if not checkpoint_path.exists():
        print(f"[-] Checkpoint directory not found at: {checkpoint_path}")
        print("    Please run training first: python src/03_train_model.py")
        sys.exit(1)

    print(f"[*] Loading model from {checkpoint_path}...")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(checkpoint_path))

    # Detect device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model = LlamaForCausalLM.from_pretrained(str(checkpoint_path)).to(device)
    model.eval()
    print(f"[+] Model loaded on {device}!\n")

    def run_inference(task: str, user_prompt: str):
        full_input = f"<|bos|><|task:{task}|><|user|>\n{user_prompt.strip()}\n<|assistant|>\n"
        input_ids = tokenizer.encode(full_input, return_tensors="pt").to(device)
        
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=args.max_tokens,
                do_sample=args.temperature > 0.0,
                temperature=args.temperature if args.temperature > 0.0 else None,
                top_p=0.95 if args.temperature > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id or 0,
                eos_token_id=tokenizer.eos_token_id or 2
            )
        generated_ids = output_ids[0][input_ids.shape[1]:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True)
        return response

    if args.prompt:
        print(f"Task:   <|task:{args.task}|>")
        print(f"Prompt: {args.prompt}")
        print("-" * 55)
        out = run_inference(args.task, args.prompt)
        print(f"Response:\n{out}")
        return

    print("=" * 60)
    print("DevScribe SLM Interactive Mode")
    print("=" * 60)
    print(f"Current task: <|task:{args.task}|> (type /task <name> to switch: sql, postgres, mongodb, elastic)")
    print("Type your prompt and press Enter. (Type 'exit' to quit)\n")

    current_task = args.task
    while True:
        try:
            line = input(f"[{current_task}] > ").strip()
            if not line:
                continue
            if line.lower() in ["exit", "quit", "q"]:
                break
            if line.startswith("/task "):
                new_task = line.split()[1].lower()
                if new_task in TASKS:
                    current_task = new_task
                    print(f"[*] Switched task to: <|task:{current_task}|>")
                else:
                    print(f"[-] Invalid task. Choose from: {TASKS}")
                continue

            print("\nGenerating...")
            response = run_inference(current_task, line)
            print("-" * 50)
            print(response.strip())
            print("-" * 50 + "\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

if __name__ == "__main__":
    main()
