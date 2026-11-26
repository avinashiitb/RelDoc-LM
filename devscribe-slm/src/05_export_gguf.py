#!/usr/bin/env python3
"""
05_export_gguf.py - DevScribe SLM GGUF Export & Quantization Pipeline

Converts the trained Hugging Face Llama checkpoint to:
1. Full-precision / half-precision GGUF (FP16)
2. Quantized GGUF (Q4_K_M, ~100 MB) for local offline execution with llama.cpp

Validates GGUF header, tensors, and metadata with gguf.GGUFReader.
"""

import os
import sys
import shutil
import subprocess
import argparse
from pathlib import Path
from typing import Optional

import gguf


def find_llama_quantize(llama_cpp_dir: Path) -> Optional[str]:
    """Finds llama-quantize binary in PATH or local build directories."""
    # 1. System PATH (e.g. /opt/homebrew/bin/llama-quantize or /usr/local/bin)
    system_quant = shutil.which("llama-quantize")
    if system_quant:
        return system_quant

    # 2. Local llama.cpp build paths
    candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "quantize",
        llama_cpp_dir / "quantize"
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)

    return None


def convert_hf_to_f16_gguf(
    checkpoint_dir: Path,
    output_f16_path: Path,
    llama_cpp_dir: Path,
    python_bin: str = sys.executable
) -> Path:
    """Invokes convert_hf_to_gguf.py to create FP16 GGUF file."""
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        raise FileNotFoundError(
            f"convert_hf_to_gguf.py not found at {convert_script}.\n"
            "Please ensure llama.cpp is present or run: git clone --depth 1 https://github.com/ggerganov/llama.cpp"
        )

    print(f"[*] Converting Hugging Face checkpoint to FP16 GGUF...")
    print(f"    Source: {checkpoint_dir}")
    print(f"    Target: {output_f16_path}")

    cmd = [
        python_bin,
        str(convert_script),
        str(checkpoint_dir),
        "--outfile", str(output_f16_path),
        "--outtype", "f16"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        print("[-] convert_hf_to_gguf.py stderr:\n" + result.stderr)
        raise RuntimeError(f"GGUF conversion failed with exit code {result.returncode}")

    print(f"[+] Successfully generated FP16 GGUF: {output_f16_path}")
    return output_f16_path


def quantize_gguf(
    input_gguf: Path,
    output_quant_path: Path,
    quant_type: str = "Q4_K_M",
    llama_cpp_dir: Optional[Path] = None
) -> Path:
    """Runs llama-quantize to produce quantized GGUF (e.g. Q4_K_M)."""
    quantize_bin = find_llama_quantize(llama_cpp_dir or Path("./llama.cpp"))

    if not quantize_bin:
        print("[!] Warning: 'llama-quantize' binary not found.")
        print("[!] Install via Homebrew: brew install llama.cpp")
        print("[!] Or build in llama.cpp directory: cmake -B build && cmake --build build --config Release -t llama-quantize")
        print(f"[*] Retaining FP16 GGUF: {input_gguf}")
        return input_gguf

    print(f"[*] Quantizing GGUF with '{quant_type}' using {quantize_bin}...")
    cmd = [
        quantize_bin,
        str(input_gguf),
        str(output_quant_path),
        quant_type
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        print("[-] llama-quantize stderr:\n" + result.stderr)
        raise RuntimeError(f"Quantization failed with exit code {result.returncode}")

    print(f"[+] Successfully quantized model to {quant_type}: {output_quant_path}")
    return output_quant_path


def inspect_gguf_metadata(gguf_file: Path):
    """Inspects and validates GGUF header, architecture, and tensors."""
    if not gguf_file.exists():
        raise FileNotFoundError(f"GGUF file does not exist: {gguf_file}")

    file_size_bytes = gguf_file.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)

    reader = gguf.GGUFReader(str(gguf_file))

    arch = reader.get_field("general.architecture")
    arch_str = str(arch.parts[arch.data[0]], "utf-8") if arch else "unknown"

    ctx_len = reader.get_field(f"{arch_str}.context_length")
    ctx_val = ctx_len.parts[ctx_len.data[0]] if ctx_len else "n/a"

    emb_len = reader.get_field(f"{arch_str}.embedding_length")
    emb_val = emb_len.parts[emb_len.data[0]] if emb_len else "n/a"

    block_cnt = reader.get_field(f"{arch_str}.block_count")
    block_val = block_cnt.parts[block_cnt.data[0]] if block_cnt else "n/a"

    head_cnt = reader.get_field(f"{arch_str}.attention.head_count")
    head_val = head_cnt.parts[head_cnt.data[0]] if head_cnt else "n/a"

    head_kv_cnt = reader.get_field(f"{arch_str}.attention.head_count_kv")
    head_kv_val = head_kv_cnt.parts[head_kv_cnt.data[0]] if head_kv_cnt else "n/a"

    print("\n" + "=" * 60)
    print("DevScribe Exported GGUF Model Inspection")
    print("=" * 60)
    print(f"File Path:            {gguf_file}")
    print(f"File Size:            {file_size_mb:.2f} MB")
    print(f"Architecture:         {arch_str}")
    print(f"Context Length:       {ctx_val}")
    print(f"Embedding Length:     {emb_val}")
    print(f"Transformer Layers:   {block_val}")
    print(f"Attention Heads:      {head_val}")
    print(f"Key/Value Heads (GQA):{head_kv_val}")
    print(f"Total Tensors:        {len(reader.tensors)}")
    print("=" * 60 + "\n")


def print_serving_instructions(gguf_path: Path):
    """Prints instructions for running llama-server inside DevScribe."""
    print("=" * 70)
    print("DevScribe Local Serving Guide (llama-server)")
    print("=" * 70)
    print("1. Start the local server with grammar constraint support:")
    print(f"   llama-server \\")
    print(f"     --model {gguf_path} \\")
    print(f"     --port 8080 \\")
    print(f"     --ctx-size 2048 \\")
    print(f"     --n-gpu-layers 99 \\")
    print(f"     --grammar-file ./grammars/react_flow.gbnf\n")

    print("2. Test completion via OpenAI-compatible endpoint:")
    print(f"""   curl http://localhost:8080/v1/chat/completions \\
     -H "Content-Type: application/json" \\
     -d '{{
       "model": "{gguf_path.stem}",
       "messages": [
         {{"role": "user", "content": "<|task:sql|> Find active users from New York"}}
       ],
       "temperature": 0.2
     }}'\n""")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Export DevScribe SLM to GGUF (Q4_K_M)")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints/final_checkpoint", help="Path to HF model")
    parser.add_argument("--output_dir", type=str, default="./exports", help="Output directory for GGUF files")
    parser.add_argument("--quant_type", type=str, default="Q4_K_M", help="Quantization type (default: Q4_K_M)")
    parser.add_argument("--llama_cpp_dir", type=str, default="./llama.cpp", help="Path to llama.cpp repo")
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    llama_cpp_dir = Path(args.llama_cpp_dir)

    f16_path = output_dir / "devscribe-240m-f16.gguf"
    quant_path = output_dir / f"devscribe-240m-{args.quant_type.lower()}.gguf"

    # Step 1: Convert HF to FP16 GGUF
    convert_hf_to_f16_gguf(
        checkpoint_dir=checkpoint_dir,
        output_f16_path=f16_path,
        llama_cpp_dir=llama_cpp_dir
    )

    # Step 2: Quantize to target format
    final_gguf = quantize_gguf(
        input_gguf=f16_path,
        output_quant_path=quant_path,
        quant_type=args.quant_type,
        llama_cpp_dir=llama_cpp_dir
    )

    # Step 3: Inspect metadata
    inspect_gguf_metadata(final_gguf)

    # Step 4: Print serving command
    print_serving_instructions(final_gguf)


if __name__ == "__main__":
    main()
