# DevScribe Custom ~135M Multi-Task SLM (From Scratch)

An end-to-end Python training, evaluation, and export pipeline that trains a **~135M parameter decoder-only Small Language Model (SLM) completely from scratch** (random initialization, custom 16,384 Byte-Level BPE tokenizer) and exports it to a quantized **GGUF (`Q4_K_M`, ~100 MB)** file for local offline execution with `llama.cpp` (`llama-server`) inside the **DevScribe** desktop application.

---

## 1. Supported Developer Tasks & Control Tokens

The model uses explicit control tokens to switch modalities with zero ambiguity:

| Control Token | Modality | Output Format | Description |
| :--- | :--- | :--- | :--- |
| `<|task:sql|>` | Text-to-SQL | Valid SQL Query | Natural language + DDL schema to executable SQL queries |
| `<|task:hld|>` | System Architecture | React Flow JSON | System requirements to structured `{nodes, edges}` JSON |
| `<|task:uml|>` | Software Diagrams | Mermaid / PlantUML | Specifications to valid class and sequence diagrams |
| `<|task:erd|>` | Entity-Relationship | Mermaid ERD | Schema descriptions to valid ER diagrams (`erDiagram`) |

### Standard Prompt Format
```text
<|bos|><|task:{task_name}|><|user|>
{user_prompt_or_specification}
<|assistant|>
{assistant_completion}<|eos|>
```

During training, **prompt loss masking** sets the labels for all tokens up to and including `<|assistant|>\n` to `-100`, ensuring cross-entropy loss is computed **only on completion tokens**.

---

## 2. Model Architecture & Hyperparameters

Configured in [`configs/model_config.json`](./configs/model_config.json) using Hugging Face `LlamaConfig` and `LlamaForCausalLM` initialized from scratch:

```json
{
  "model_type": "llama",
  "architectures": ["LlamaForCausalLM"],
  "vocab_size": 16384,
  "hidden_size": 768,
  "intermediate_size": 2048,
  "num_hidden_layers": 12,
  "num_attention_heads": 12,
  "num_key_value_heads": 4,
  "max_position_embeddings": 2048,
  "tie_word_embeddings": true,
  "rms_norm_eps": 1e-05,
  "torch_dtype": "bfloat16"
}
```

- **Total Parameters:** ~88M (with tied embeddings) / ~101M (untied)
- **Quantized GGUF Target Size:** ~60 MB – 100 MB (`Q4_K_M`)
- **Attention Mechanism:** Grouped-Query Attention (GQA, 12 Q heads, 4 KV heads) for fast KV-cache inference on local hardware.
- **Hardware Acceleration:** Auto-detects NVIDIA CUDA (`bfloat16`/`float16`), Apple Silicon MPS (`float32`/`float16`), and CPU fallback.

---

## 3. Directory Layout

```text
devscribe-slm/
├── requirements.txt           # Python dependencies
├── configs/
│   └── model_config.json      # Exact 135M LlamaConfig parameters
├── grammars/
│   ├── react_flow.gbnf        # GBNF grammar enforcing valid nodes/edges JSON
│   └── sql.gbnf               # GBNF grammar enforcing valid SQL output
├── src/
│   ├── 01_prepare_data.py     # Multi-task dataset generator (SQL, HLD, UML, ERD)
│   ├── 02_train_tokenizer.py  # Custom 16,384 Byte-Level BPE tokenizer trainer
│   ├── 03_train_model.py      # From-scratch Llama trainer with prompt loss masking
│   ├── 04_evaluate.py         # Syntax validator (sqlglot AST + JSON schema)
│   └── 05_export_gguf.py      # HF to GGUF converter & Q4_K_M quantizer
└── README.md                  # Complete documentation & execution guide
```

---

## 4. Quickstart Guide

### 4.1 Environment Setup
```bash
# Clone or navigate to the repository
cd devscribe-slm

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install required packages
pip install --upgrade pip
pip install -r requirements.txt
```

---

### 4.2 Step 1: Prepare Multi-Task Datasets
Generates balanced datasets for all 4 tasks with train/validation splits:
```bash
python src/01_prepare_data.py \
  --output_dir ./data \
  --samples_per_task 500 \
  --val_ratio 0.1
```
*Outputs:* `data/train.jsonl` (1,800 samples) and `data/val.jsonl` (200 samples).

---

### 4.3 Step 2: Train Custom 16k Byte-Level BPE Tokenizer
Trains a domain-specialized tokenizer including code tokens and special task tokens:
```bash
python src/02_train_tokenizer.py \
  --data_path ./data/train.jsonl \
  --output_dir ./tokenizer \
  --vocab_size 16384
```
*Outputs:* `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json`, `tokenizer/special_tokens_map.json`.

---

### 4.4 Step 3: Train the Model From Scratch

#### Option A: Quick Smoke Test (Verifies pipeline in ~20 seconds on Mac/CPU)
```bash
python src/03_train_model.py \
  --config_path ./configs/model_config.json \
  --tokenizer_dir ./tokenizer \
  --train_data ./data/train.jsonl \
  --val_data ./data/val.jsonl \
  --output_dir ./checkpoints \
  --smoke_test
```

#### Option B: Full Training (Apple Silicon MPS / CUDA GPU)
```bash
python src/03_train_model.py \
  --config_path ./configs/model_config.json \
  --tokenizer_dir ./tokenizer \
  --train_data ./data/train.jsonl \
  --val_data ./data/val.jsonl \
  --output_dir ./checkpoints \
  --epochs 5 \
  --batch_size 4 \
  --grad_accum 4 \
  --learning_rate 3e-4 \
  --max_seq_len 1024
```
*Outputs:* `checkpoints/final_checkpoint/` (`model.safetensors`, `config.json`, `tokenizer.json`).

---

### 4.5 Step 4: Evaluate Syntax Validity
Evaluates output syntax across all 4 tasks using `sqlglot` and JSON schema checks:
```bash
# Evaluate baseline validation dataset:
python src/04_evaluate.py \
  --data_path ./data/val.jsonl \
  --output_report ./eval_results.json

# Or evaluate model inference generations from a checkpoint:
python src/04_evaluate.py \
  --data_path ./data/val.jsonl \
  --checkpoint_dir ./checkpoints/final_checkpoint \
  --max_samples 50 \
  --output_report ./eval_results.json
```

---

### 4.6 Step 5: Export to GGUF (`Q4_K_M`)
Converts the PyTorch / SafeTensors checkpoint into GGUF format and quantizes it:
```bash
python src/05_export_gguf.py \
  --checkpoint_dir ./checkpoints/final_checkpoint \
  --output_dir ./exports \
  --quant_type Q4_K_M \
  --llama_cpp_dir ./llama.cpp
```
*Outputs:*
- `exports/devscribe-135m-f16.gguf` (~176 MB)
- `exports/devscribe-135m-q4_k_m.gguf` (~60-90 MB)

---

## 5. Serving with `llama-server`

Run `llama-server` locally with Metal acceleration and constrained decoding grammars:

```bash
# Install llama.cpp if not already installed
brew install llama.cpp

# Start llama-server on port 8080
llama-server \
  --model ./exports/devscribe-135m-q4_k_m.gguf \
  --port 8080 \
  --ctx-size 2048 \
  --n-gpu-layers 99
```

### 5.1 Enforcing Grammar Constraints

#### Enforcing React Flow JSON
```bash
llama-server \
  --model ./exports/devscribe-135m-q4_k_m.gguf \
  --port 8080 \
  --ctx-size 2048 \
  --grammar-file ./grammars/react_flow.gbnf
```

#### Enforcing Valid SQL Queries
```bash
llama-server \
  --model ./exports/devscribe-135m-q4_k_m.gguf \
  --port 8080 \
  --ctx-size 2048 \
  --grammar-file ./grammars/sql.gbnf
```

---

## 6. Calling the Local SLM from DevScribe Desktop App

DevScribe's Electron process can query the local server using standard OpenAI-compatible fetch requests:

```typescript
// Example: src/electron/ai/providers/localSlmProvider.ts
export async function queryDevScribeSLM(task: 'sql' | 'hld' | 'uml' | 'erd', prompt: string) {
  const formattedPrompt = `<|task:${task}|> ${prompt}`;
  
  const response = await fetch('http://localhost:8080/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'devscribe-135m-q4_k_m',
      messages: [
        { role: 'user', content: formattedPrompt }
      ],
      temperature: 0.1,
      max_tokens: 1024
    })
  });

  const data = await response.json();
  return data.choices[0].message.content;
}
```

---

## 7. Pipeline Summary

| Step | Script | Input | Output |
| :--- | :--- | :--- | :--- |
| **1. Data Prep** | `01_prepare_data.py` | Built-in generators & HuggingFace | `data/train.jsonl`, `data/val.jsonl` |
| **2. Tokenizer** | `02_train_tokenizer.py` | `data/train.jsonl` | `tokenizer/` (16,384 vocab BPE) |
| **3. Training** | `03_train_model.py` | `model_config.json`, data, tokenizer | `checkpoints/final_checkpoint/` |
| **4. Evaluation** | `04_evaluate.py` | `data/val.jsonl`, checkpoint | `eval_results.json` (sqlglot, JSON schema) |
| **5. GGUF Export** | `05_export_gguf.py` | `final_checkpoint/` | `exports/devscribe-135m-q4_k_m.gguf` |
| **6. Local Inference** | `llama-server` | GGUF + `.gbnf` grammars | OpenAI-compatible REST API on `:8080` |
