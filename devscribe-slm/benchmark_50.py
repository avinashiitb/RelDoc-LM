#!/usr/bin/env python3
"""
benchmark_50.py - Automated 50-Query per Task Benchmark Runner
Evaluates 50 unseen samples for each task:
1. <|task:sql|>
2. <|task:postgres|>
3. <|task:mongodb|>
4. <|task:elastic|>
Outputs performance, pass rate, generation latency, and failure analysis table.
"""

import os
import sys
import time
import json
import torch
from pathlib import Path
from collections import defaultdict
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

# Import validation functions from 04_evaluate
import importlib.util

spec = importlib.util.spec_from_file_location("eval_module", "src/04_evaluate.py")
eval_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_module)
evaluate_sample = eval_module.evaluate_sample

CKPT_DIR = Path("checkpoints/best_checkpoint")
VAL_DATA = Path("data/val.jsonl")
SAMPLES_PER_TASK = 50

def run_benchmark():
    print("=" * 70)
    print("DevScribe 240M Benchmark: 50 Samples Per Database (200 Total)")
    print("=" * 70)
    
    # 1. Load data
    samples_by_task = defaultdict(list)
    with open(VAL_DATA, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            task = item.get("task")
            if task in ["sql", "postgres", "mongodb", "elastic"]:
                if len(samples_by_task[task]) < SAMPLES_PER_TASK:
                    samples_by_task[task].append(item)
                    
    total_samples = sum(len(v) for v in samples_by_task.values())
    print(f"[*] Loaded {total_samples} samples across 4 tasks ({SAMPLES_PER_TASK} each).")
    
    # 2. Load model
    print(f"[*] Loading model from {CKPT_DIR}...")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(CKPT_DIR))
    
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    model = LlamaForCausalLM.from_pretrained(str(CKPT_DIR)).to(device)
    model.eval()
    print(f"[+] Model loaded on {device}!\n")
    
    results = {}
    
    for task in ["sql", "postgres", "mongodb", "elastic"]:
        items = samples_by_task[task]
        print(f"[*] Running benchmark on <|task:{task}|> ({len(items)} queries)...")
        
        valid_count = 0
        total_time = 0.0
        total_tokens = 0
        failures = []
        
        for idx, item in enumerate(items):
            prompt = item["prompt"]
            prompt_input = f"<|bos|><|task:{task}|><|user|>\n{prompt}\n<|assistant|>\n"
            input_ids = tokenizer.encode(prompt_input, return_tensors="pt").to(device)
            
            t0 = time.time()
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=256,
                    pad_token_id=tokenizer.pad_token_id or 0,
                    eos_token_id=tokenizer.eos_token_id or 2,
                    do_sample=False
                )
            gen_time = time.time() - t0
            
            gen_ids = output_ids[0][input_ids.shape[1]:]
            response = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            
            total_time += gen_time
            total_tokens += len(gen_ids)
            
            is_valid, msg = evaluate_sample(task, response)
            if is_valid:
                valid_count += 1
            else:
                failures.append({
                    "idx": idx,
                    "reason": msg,
                    "preview": response[:100].replace("\n", " ")
                })
                
        pass_rate = (valid_count / len(items)) * 100.0 if items else 0.0
        avg_latency_ms = (total_time / len(items)) * 1000.0 if items else 0.0
        tokens_per_sec = (total_tokens / total_time) if total_time > 0 else 0.0
        
        results[task] = {
            "total": len(items),
            "valid": valid_count,
            "pass_rate": pass_rate,
            "avg_latency_ms": avg_latency_ms,
            "tokens_per_sec": tokens_per_sec,
            "failures": failures
        }
        
    # Print Markdown Summary Table
    print("\n" + "=" * 70)
    print("DevScribe 240M Performance Benchmark Summary (50 Queries Each)")
    print("=" * 70)
    print(f"| Database Category | Queries | Valid | Pass Rate (%) | Avg Latency (ms) | Tokens / Sec |")
    print(f"| :--- | :--- | :--- | :--- | :--- | :--- |")
    
    overall_total = sum(r["total"] for r in results.values())
    overall_valid = sum(r["valid"] for r in results.values())
    overall_pass = (overall_valid / overall_total) * 100.0 if overall_total else 0.0
    overall_latency = sum(r["avg_latency_ms"] for r in results.values()) / len(results)
    overall_tps = sum(r["tokens_per_sec"] for r in results.values()) / len(results)
    
    for task, r in results.items():
        name = {
            "sql": "Standard SQL",
            "postgres": "PostgreSQL",
            "mongodb": "MongoDB (MQL)",
            "elastic": "Elasticsearch"
        }.get(task, task)
        print(f"| {name:<17} | {r['total']:<7} | {r['valid']:<5} | {r['pass_rate']:>11.1f}% | {r['avg_latency_ms']:>14.1f}ms | {r['tokens_per_sec']:>10.1f} t/s |")
        
    print(f"| **OVERALL**       | **{overall_total}** | **{overall_valid}** | **{overall_pass:>9.1f}%** | **{overall_latency:>12.1f}ms** | **{overall_tps:>8.1f} t/s** |")
    print("=" * 70 + "\n")
    
    # Save results to json
    with open("benchmark_50_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("[+] Detailed benchmark report saved to: benchmark_50_results.json")

if __name__ == "__main__":
    run_benchmark()
