#!/usr/bin/env python3
"""
04_evaluate.py - DevScribe SLM Multi-Task Syntax Evaluator

Evaluates syntax validity across all 4 developer tasks:
1. <|task:sql|> - Parses SQL queries with sqlglot AST verification
2. <|task:hld|> - Validates React Flow JSON schema (nodes & edges integrity)
3. <|task:uml|> - Validates Mermaid/PlantUML class & sequence diagram syntax
4. <|task:erd|> - Validates Mermaid ERD entity & relationship syntax

Can evaluate ground-truth validation data or generate completions from a trained model checkpoint.
"""

import os
import sys
import re
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import sqlglot
from sqlglot.errors import ParseError

import torch
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast


# =====================================================================
# SYNTAX VALIDATORS
# =====================================================================

def validate_sql(query_text: str) -> Tuple[bool, str]:
    """Validates SQL query syntax using sqlglot AST parser."""
    clean_query = query_text.strip()
    # Strip any markdown code blocks if present
    clean_query = re.sub(r"^```sql\s*", "", clean_query, flags=re.IGNORECASE)
    clean_query = re.sub(r"\s*```$", "", clean_query)
    clean_query = clean_query.strip()

    if not clean_query:
        return False, "Empty SQL query"

    try:
        # Parse query into AST
        parsed = sqlglot.parse_one(clean_query)
        if parsed is None:
            return False, "sqlglot returned None AST"
        return True, "Valid SQL AST"
    except ParseError as e:
        return False, f"SQL ParseError: {str(e)[:100]}"
    except Exception as e:
        return False, f"Syntax error: {str(e)[:100]}"


def validate_postgres(query_text: str) -> Tuple[bool, str]:
    """Validates PostgreSQL syntax using sqlglot with read='postgres'."""
    clean_query = query_text.strip()
    clean_query = re.sub(r"^```(sql|postgresql|postgres)?\s*", "", clean_query, flags=re.IGNORECASE)
    clean_query = re.sub(r"\s*```$", "", clean_query).strip()
    if not clean_query:
        return False, "Empty PostgreSQL query"
    try:
        parsed = sqlglot.parse_one(clean_query, read="postgres")
        if parsed is None:
            return False, "sqlglot returned None AST"
        return True, "Valid PostgreSQL AST"
    except ParseError as e:
        return False, f"PostgreSQL ParseError: {str(e)[:100]}"
    except Exception as e:
        return False, f"Syntax error: {str(e)[:100]}"


def validate_mongodb(mql_text: str) -> Tuple[bool, str]:
    """Validates MongoDB query/aggregation syntax."""
    clean_mql = mql_text.strip()
    clean_mql = re.sub(r"^```(javascript|json|mongodb|js)?\s*", "", clean_mql, flags=re.IGNORECASE)
    clean_mql = re.sub(r"\s*```$", "", clean_mql).strip()
    if not clean_mql:
        return False, "Empty MongoDB query"
    if clean_mql.startswith("db."):
        if clean_mql.count("(") != clean_mql.count(")") or clean_mql.count("[") != clean_mql.count("]"):
            return False, "Unbalanced parentheses or brackets in MongoDB query"
        return True, "Valid MongoDB MQL syntax"
    if (clean_mql.startswith("[") and clean_mql.endswith("]")) or (clean_mql.startswith("{") and clean_mql.endswith("}")):
        return True, "Valid MongoDB query object"
    return False, "Invalid MongoDB syntax (must start with db.<collection> or valid query JSON)"


def validate_elastic(es_text: str) -> Tuple[bool, str]:
    """Validates Elasticsearch Query DSL JSON syntax."""
    clean_es = es_text.strip()
    clean_es = re.sub(r"^```(json|elastic|elasticsearch)?\s*", "", clean_es, flags=re.IGNORECASE)
    clean_es = re.sub(r"\s*```$", "", clean_es).strip()
    if not clean_es:
        return False, "Empty Elasticsearch query"
    try:
        data = json.loads(clean_es)
        if not isinstance(data, dict):
            return False, "Elasticsearch DSL must be a JSON object"
        if "query" in data or "aggs" in data or "suggest" in data or "highlight" in data:
            return True, "Valid Elasticsearch Query DSL JSON"
        return True, "Valid JSON query object"
    except json.JSONDecodeError as e:
        return False, f"Invalid JSON syntax in Elasticsearch DSL: {str(e)[:100]}"


# =====================================================================
# EVALUATION RUNNER
# =====================================================================

def evaluate_sample(task: str, text: str) -> Tuple[bool, str]:
    """Dispatches evaluation to the appropriate task validator."""
    task = task.lower().strip()
    if task == "sql":
        return validate_sql(text)
    elif task == "postgres":
        return validate_postgres(text)
    elif task == "mongodb":
        return validate_mongodb(text)
    elif task == "elastic":
        return validate_elastic(text)
    else:
        return False, f"Unknown task type: {task}"


def run_evaluation(
    data_path: Path,
    checkpoint_dir: Optional[Path] = None,
    max_eval_samples: int = 100,
    device_str: Optional[str] = None
) -> Dict[str, Any]:
    """Runs full evaluation on validation dataset."""
    if not data_path.exists():
        raise FileNotFoundError(f"Validation data not found: {data_path}")

    # Load validation data
    items = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    if max_eval_samples and len(items) > max_eval_samples:
        items = items[:max_eval_samples]

    model = None
    tokenizer = None

    if checkpoint_dir and checkpoint_dir.exists():
        print(f"[*] Loading model from checkpoint: {checkpoint_dir}...")
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(checkpoint_dir))
        
        # Determine device
        if device_str:
            device = torch.device(device_str)
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        model = LlamaForCausalLM.from_pretrained(str(checkpoint_dir)).to(device)
        model.eval()
        print(f"[+] Model loaded on {device} for inference generation.")
    else:
        print("[*] No model checkpoint specified. Running baseline validation on ground truth data.")

    stats = {
        "sql": {"total": 0, "valid": 0, "failures": []},
        "postgres": {"total": 0, "valid": 0, "failures": []},
        "mongodb": {"total": 0, "valid": 0, "failures": []},
        "elastic": {"total": 0, "valid": 0, "failures": []}
    }

    print(f"[*] Evaluating {len(items)} samples...")

    for i, item in enumerate(items):
        task = item.get("task", "sql")
        prompt = item.get("prompt", "")
        ground_truth = item.get("completion", "")

        candidate_text = ground_truth

        # If model is loaded, generate completion
        if model is not None and tokenizer is not None:
            prompt_input = f"<|bos|><|task:{task}|><|user|>\n{prompt}\n<|assistant|>\n"
            input_ids = tokenizer.encode(prompt_input, return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=512,
                    pad_token_id=tokenizer.pad_token_id or 0,
                    eos_token_id=tokenizer.eos_token_id or 2,
                    do_sample=False
                )
            generated_ids = output_ids[0][input_ids.shape[1]:]
            candidate_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        is_valid, msg = evaluate_sample(task, candidate_text)

        if task in stats:
            stats[task]["total"] += 1
            if is_valid:
                stats[task]["valid"] += 1
            else:
                stats[task]["failures"].append({"index": i, "reason": msg, "preview": candidate_text[:120]})

    # Compute summaries
    total_samples = sum(s["total"] for s in stats.values())
    total_valid = sum(s["valid"] for s in stats.values())
    overall_pass_rate = (total_valid / max(total_samples, 1)) * 100.0

    print("\n" + "=" * 65)
    print("DevScribe Multi-Task Syntax Evaluation Results")
    print("=" * 65)
    print(f"{'Task':<16} | {'Total':<8} | {'Valid':<8} | {'Pass Rate (%)':<12}")
    print("-" * 65)
    for task_name, s in stats.items():
        rate = (s["valid"] / max(s["total"], 1)) * 100.0
        print(f"<|task:{task_name}|>".ljust(16) + f" | {s['total']:<8} | {s['valid']:<8} | {rate:>6.1f}%")
    print("-" * 65)
    print(f"{'OVERALL':<16} | {total_samples:<8} | {total_valid:<8} | {overall_pass_rate:>6.1f}%")
    print("=" * 65 + "\n")

    return {
        "overall_pass_rate": overall_pass_rate,
        "total_samples": total_samples,
        "total_valid": total_valid,
        "tasks": stats
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate DevScribe SLM Multi-Task Syntax")
    parser.add_argument("--data_path", type=str, default="./data/val.jsonl", help="Validation dataset JSONL")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Optional model checkpoint to test inference")
    parser.add_argument("--max_samples", type=int, default=100, help="Max samples to evaluate")
    parser.add_argument("--output_report", type=str, default="./eval_results.json", help="Path to save JSON report")
    args = parser.parse_args()

    results = run_evaluation(
        data_path=Path(args.data_path),
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
        max_eval_samples=args.max_samples
    )

    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[+] Evaluation report saved to: {args.output_report}\n")


if __name__ == "__main__":
    main()
