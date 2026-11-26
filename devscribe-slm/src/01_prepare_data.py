#!/usr/bin/env python3
"""
01_prepare_data.py - DevScribe Database SLM Data Preparation Pipeline

Generates & prepares multi-database training and validation datasets for:
1. <|task:sql|>      - Standard SQL (DDL + Question -> SQL Query)
2. <|task:postgres|> - PostgreSQL (Advanced SQL, JSONB, CTEs, Window Functions, Upsert)
3. <|task:mongodb|>  - MongoDB MQL (Collection schema + Question -> db.col.aggregate / find)
4. <|task:elastic|>  - Elasticsearch Query DSL (Index + Question -> JSON Query DSL)

Outputs data/train.jsonl and data/val.jsonl.
"""

import os
import sys
import re
import json
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any

from datasets import load_dataset

# Set random seed
random.seed(42)

# =====================================================================
# 1. SQL (Standard SQL & High-Precision Multi-Table JOINs)
# =====================================================================
def get_sql_join_samples(count: int = 5000) -> List[Dict[str, Any]]:
    print(f"[*] Extracting up to {count} multi-table JOIN samples from gretelai/synthetic_text_to_sql...")
    dataset = load_dataset("gretelai/synthetic_text_to_sql", split="train")
    
    samples = []
    for item in dataset:
        sql = item.get("sql", "").strip()
        ctx = item.get("sql_context", "").strip()
        prompt = item.get("sql_prompt", "").strip()
        
        if not sql or not ctx or not prompt:
            continue
            
        # Must be a JOIN query with at least two CREATE TABLE declarations
        if " JOIN " in sql.upper() and ctx.upper().count("CREATE TABLE") >= 2:
            # Clean out INSERT INTO statements to keep prompt concise
            clean_schema = re.sub(r"INSERT INTO[^;]+;", "", ctx, flags=re.IGNORECASE).strip()
            # Normalize whitespace
            clean_schema = re.sub(r"\n\s*\n+", "\n", clean_schema)
            
            p = f"Schema:\n{clean_schema}\n\nQuestion:\n{prompt}"
            c = sql if sql.endswith(";") else sql + ";"
            samples.append({
                "task": "sql",
                "prompt": p,
                "completion": c
            })
            
            if len(samples) >= count:
                break
                
    print(f"[+] Extracted {len(samples)} multi-table JOIN samples.")
    return samples


def get_sql_samples(count: int = 2500) -> List[Dict[str, Any]]:
    print(f"[*] Extracting {count} SQL single-table samples from b-mc2/sql-create-context...")
    dataset = load_dataset("b-mc2/sql-create-context", split="train")
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    chosen_indices = indices[:count]
    
    samples = []
    for idx in chosen_indices:
        item = dataset[idx]
        schema = item.get("context", "").strip()
        question = item.get("question", "").strip()
        answer = item.get("answer", "").strip()
        
        if not schema or not question or not answer:
            continue
            
        prompt = f"Schema:\n{schema}\n\nQuestion:\n{question}"
        completion = answer if answer.endswith(";") else answer + ";"
        samples.append({
            "task": "sql",
            "prompt": prompt,
            "completion": completion
        })
    return samples


# =====================================================================
# 2. POSTGRESQL (Advanced Postgres from gretelai + Curated JSONB/CTEs)
# =====================================================================
POSTGRES_CURATED = [
    {
        "schema": """CREATE TABLE app_users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    profile JSONB NOT NULL DEFAULT '{}'::jsonb,
    tags TEXT[] DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);""",
        "question": "Find all users whose profile status is 'active' and age is greater than 25.",
        "sql": "SELECT * FROM app_users WHERE profile->>'status' = 'active' AND (profile->>'age')::int > 25;"
    },
    {
        "schema": """CREATE TABLE audit_logs (
    id BIGSERIAL PRIMARY KEY,
    event_name VARCHAR(100),
    metadata JSONB,
    occurred_at TIMESTAMPTZ DEFAULT NOW()
);""",
        "question": "Extract distinct event names where metadata contains a key 'error_code' with value 500.",
        "sql": "SELECT DISTINCT event_name FROM audit_logs WHERE metadata @> '{\"error_code\": 500}';"
    },
    {
        "schema": """CREATE TABLE user_sessions (
    id UUID PRIMARY KEY,
    user_id INT,
    device_info JSONB,
    session_start TIMESTAMPTZ
);""",
        "question": "Count user sessions grouped by browser from the device_info JSON object.",
        "sql": "SELECT device_info->>'browser' AS browser, COUNT(*) AS session_count FROM user_sessions GROUP BY device_info->>'browser';"
    },
    {
        "schema": """CREATE TABLE employee_salaries (
    emp_id INT,
    dept_id INT,
    salary NUMERIC(10, 2),
    hired_date DATE
);""",
        "question": "Rank employees by salary within each department using dense rank.",
        "sql": "SELECT emp_id, dept_id, salary, DENSE_RANK() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS salary_rank FROM employee_salaries;"
    },
    {
        "schema": """CREATE TABLE monthly_revenue (
    id SERIAL PRIMARY KEY,
    account_id INT,
    amount NUMERIC(12, 2),
    trans_date DATE
);""",
        "question": "Calculate the running total of revenue per account ordered by transaction date.",
        "sql": "SELECT account_id, trans_date, amount, SUM(amount) OVER (PARTITION BY account_id ORDER BY trans_date) AS running_total FROM monthly_revenue;"
    },
    {
        "schema": """CREATE TABLE daily_metrics (
    metric_date DATE PRIMARY KEY,
    active_users INT,
    signups INT
);""",
        "question": "Insert daily metrics with date 2024-11-14, 500 active users, and 45 signups; on conflict update the active users count.",
        "sql": "INSERT INTO daily_metrics (metric_date, active_users, signups) VALUES ('2024-11-14', 500, 45) ON CONFLICT (metric_date) DO UPDATE SET active_users = EXCLUDED.active_users;"
    },
    {
        "schema": """CREATE TABLE customer_orders (
    order_id SERIAL PRIMARY KEY,
    customer_id INT,
    total NUMERIC(10, 2),
    created_at TIMESTAMPTZ DEFAULT NOW()
);""",
        "question": "Insert a new order for customer 101 with total 199.99 and return the generated order_id.",
        "sql": "INSERT INTO customer_orders (customer_id, total) VALUES (101, 199.99) RETURNING order_id;"
    },
    {
        "schema": """CREATE TABLE sales_records (
    id SERIAL PRIMARY KEY,
    region VARCHAR(50),
    amount NUMERIC(10, 2),
    sale_date DATE
);""",
        "question": "Using a Common Table Expression (CTE), find the average sales per region and list regions above the overall average.",
        "sql": "WITH regional_avg AS (SELECT region, AVG(amount) AS avg_sales FROM sales_records GROUP BY region), overall_avg AS (SELECT AVG(amount) AS benchmark FROM sales_records) SELECT r.region, r.avg_sales FROM regional_avg r, overall_avg o WHERE r.avg_sales > o.benchmark;"
    },
    {
        "schema": """CREATE TABLE user_logins (
    user_id INT,
    login_time TIMESTAMPTZ
);""",
        "question": "Count user logins truncated by month for the year 2024.",
        "sql": "SELECT DATE_TRUNC('month', login_time) AS login_month, COUNT(*) AS total_logins FROM user_logins WHERE login_time >= '2024-01-01' AND login_time < '2025-01-01' GROUP BY login_month ORDER BY login_month;"
    },
    {
        "schema": """CREATE TABLE articles (
    id SERIAL PRIMARY KEY,
    title VARCHAR(200),
    body TEXT
);""",
        "question": "Search articles where title or body matches case-insensitive pattern '%kubernetes%'.",
        "sql": "SELECT * FROM articles WHERE title ILIKE '%kubernetes%' OR body ILIKE '%kubernetes%';"
    }
]

def get_postgres_samples(count: int = 5000) -> List[Dict[str, Any]]:
    print(f"[*] Extracting up to {count} advanced PostgreSQL samples...")
    samples = []
    
    # 1. Add curated advanced Postgres queries (JSONB, CTEs, Window, Upsert)
    for cur in POSTGRES_CURATED:
        samples.append({
            "task": "postgres",
            "prompt": f"Schema:\n{cur['schema']}\n\nQuestion:\n{cur['question']}",
            "completion": cur["sql"]
        })
        
    # 2. Extract advanced PostgreSQL queries from gretelai/synthetic_text_to_sql
    # Prioritizing: CTEs (WITH), Window functions (OVER), Joins, ILIKE, DATE_TRUNC
    dataset = load_dataset("gretelai/synthetic_text_to_sql", split="train")
    
    for item in dataset:
        if len(samples) >= count:
            break
            
        sql = item.get("sql", "").strip()
        ctx = item.get("sql_context", "").strip()
        prompt = item.get("sql_prompt", "").strip()
        
        if not sql or not ctx or not prompt:
            continue
            
        u_sql = sql.upper()
        # Prefer queries with CTEs, Window functions, Joins, or Postgres-specific clauses
        is_advanced = (
            " OVER " in u_sql or "OVER(" in u_sql or
            "WITH " in u_sql or
            "ILIKE" in u_sql or
            "DATE_TRUNC" in u_sql or
            " JOIN " in u_sql
        )
        
        if is_advanced and "CREATE TABLE" in ctx.upper():
            # Clean out INSERT INTO statements to maximize token efficiency
            clean_schema = re.sub(r"INSERT INTO[^;]+;", "", ctx, flags=re.IGNORECASE).strip()
            clean_schema = re.sub(r"\n\s*\n+", "\n", clean_schema)
            
            p = f"Schema:\n{clean_schema}\n\nQuestion:\n{prompt}"
            c = sql if sql.endswith(";") else sql + ";"
            samples.append({
                "task": "postgres",
                "prompt": p,
                "completion": c
            })
            
    print(f"[+] Extracted {len(samples)} advanced PostgreSQL samples.")
    return samples


# =====================================================================
# 3. MONGODB (MQL from channudambal/text-to-mongodb-queries-llm)
# =====================================================================
def get_mongodb_samples(count: int = 2500) -> List[Dict[str, Any]]:
    print(f"[*] Extracting {count} MongoDB samples from channudambal/text-to-mongodb-queries-llm...")
    dataset = load_dataset("channudambal/text-to-mongodb-queries-llm", split="train")
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    
    samples = []
    for idx in indices[:count]:
        item = dataset[idx]
        inp = item.get("input", "").strip()
        out = item.get("output", "").strip()
        
        if not inp or not out:
            continue
            
        samples.append({
            "task": "mongodb",
            "prompt": inp,
            "completion": out
        })
    return samples


# =====================================================================
# 4. ELASTICSEARCH (Query DSL from Barry1915/Text-to-ES)
# =====================================================================
def get_elastic_samples(count: int = 2500) -> List[Dict[str, Any]]:
    print(f"[*] Extracting {count} Elasticsearch Query DSL samples from Barry1915/Text-to-ES...")
    dataset = load_dataset("Barry1915/Text-to-ES", data_files="DataSet/BirdES/BirdES_train.json", split="train")
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    
    samples = []
    for idx in indices:
        if len(samples) >= count:
            break
        item = dataset[idx]
        question = item.get("question", "").strip()
        es_code = item.get("ES", "").strip()
        
        if not question or not es_code:
            continue
            
        # Extract query = { ... }
        m_query = re.search(r"query\s*=\s*(\{[\s\S]*?\n\})", es_code)
        m_index = re.search(r"index_name\s*=\s*[\"\x27]([\w\-_]+)[\"\x27]", es_code)
        index_name = m_index.group(1) if m_index else "documents"
        
        if m_query:
            try:
                dsl_dict = eval(m_query.group(1))
                dsl_json = json.dumps(dsl_dict, indent=2)
                
                prompt = f"Index: {index_name}\nQuestion:\n{question}"
                samples.append({
                    "task": "elastic",
                    "prompt": prompt,
                    "completion": dsl_json
                })
            except Exception:
                continue
                
    return samples[:count]


# =====================================================================
# PACKAGING & EXPORT
# =====================================================================
def prepare_all_data(
    output_dir: Path,
    samples_per_task: int = 2500,
    val_ratio: float = 0.1,
    sql_only: bool = False,
    postgres_focus: bool = False
):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 65)
    print("DevScribe Database SLM Dataset Generator")
    if postgres_focus:
        print("Mode: POSTGRESQL FOCUS (CTEs, Windows, Joins + SQL Retention)")
    elif sql_only:
        print("Mode: SQL FOCUS (Single-table + Multi-table JOINs)")
    else:
        print("Mode: Full Multi-Database (SQL, Postgres, Mongo, Elastic)")
    print(f"Target count: {samples_per_task} per task")
    print("=" * 65 + "\n")
    
    if postgres_focus:
        # 80% advanced PostgreSQL + 20% SQL buffer to prevent forgetting
        pg_count = int(samples_per_task * 0.8)
        sql_count = samples_per_task - pg_count
        pg_samples = get_postgres_samples(pg_count)
        sql_samples = get_sql_join_samples(sql_count // 2) + get_sql_samples(sql_count // 2)
        all_samples = pg_samples + sql_samples
    elif sql_only:
        # 50% multi-table JOINs, 50% single-table aggregations/filters
        join_count = samples_per_task // 2
        single_count = samples_per_task - join_count
        sql_join_samples = get_sql_join_samples(join_count)
        sql_single_samples = get_sql_samples(single_count)
        all_samples = sql_join_samples + sql_single_samples
    else:
        # Full Multi-Database Mode: High-precision mix for all 4 databases
        # When scaling to 50k-60k+, SQL and Postgres scale up while Mongo and Elastic use max available
        if samples_per_task >= 10000:
            sql_target = int(samples_per_task * 1.5)  # e.g., 15k-20k
            pg_target = int(samples_per_task * 1.5)   # e.g., 15k-20k
        else:
            sql_target = samples_per_task
            pg_target = samples_per_task
            
        # 1. SQL: 50% multi-table JOINs + 50% single-table aggregations/filters
        sql_join_target = sql_target // 2
        sql_single_target = sql_target - sql_join_target
        sql_samples = get_sql_join_samples(sql_join_target) + get_sql_samples(sql_single_target)
        
        # 2. PostgreSQL: Window functions, CTEs, complex joins
        pg_samples = get_postgres_samples(pg_target)
        
        # 3. MongoDB: Aggregation pipelines (up to 10k available)
        mongo_samples = get_mongodb_samples(min(samples_per_task, 10000))
        
        # 4. Elasticsearch: Query DSL (up to ~9.4k available)
        es_samples = get_elastic_samples(min(samples_per_task, 9400))
        
        all_samples = sql_samples + pg_samples + mongo_samples + es_samples
    
    random.shuffle(all_samples)
    
    total_count = len(all_samples)
    val_count = int(total_count * val_ratio)
    train_count = total_count - val_count
    
    train_data = all_samples[:train_count]
    val_data = all_samples[train_count:]
    
    train_file = output_dir / "train.jsonl"
    val_file = output_dir / "val.jsonl"
    
    print(f"\n[*] Saving {len(train_data)} training samples to {train_file}...")
    with open(train_file, "w", encoding="utf-8") as f:
        for s in train_data:
            f.write(json.dumps(s) + "\n")
            
    print(f"[*] Saving {len(val_data)} validation samples to {val_file}...")
    with open(val_file, "w", encoding="utf-8") as f:
        for s in val_data:
            f.write(json.dumps(s) + "\n")
            
    # Print summary statistics
    print("\n" + "=" * 65)
    print("DevScribe Database Dataset Summary")
    print("=" * 65)
    print(f"Total samples:     {total_count}")
    print(f"Train samples:     {train_count}")
    print(f"Validation:        {val_count}")
    task_counts = {}
    for s in all_samples:
        task_counts[s["task"]] = task_counts.get(s["task"], 0) + 1
    for task, cnt in task_counts.items():
        print(f"  <|task:{task}|>: {cnt} samples")
    print("=" * 65)
    print("[+] Database data preparation complete!\n")


def main():
    parser = argparse.ArgumentParser(description="DevScribe Database SLM Data Preparation")
    parser.add_argument("--output_dir", type=str, default="./data", help="Output directory for jsonl datasets")
    parser.add_argument("--samples_per_task", type=int, default=2500, help="Number of samples to generate per task")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--sql_only", action="store_true", help="Generate SQL dataset only (single-table + JOINs)")
    parser.add_argument("--postgres_focus", action="store_true", help="Generate PostgreSQL-focused dataset (CTEs, Window, Joins + SQL retention)")
    args = parser.parse_args()

    prepare_all_data(
        output_dir=Path(args.output_dir),
        samples_per_task=args.samples_per_task,
        val_ratio=args.val_ratio,
        sql_only=args.sql_only,
        postgres_focus=args.postgres_focus
    )


if __name__ == "__main__":
    main()
