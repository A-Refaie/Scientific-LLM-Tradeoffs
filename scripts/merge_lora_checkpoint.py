#!/usr/bin/env python3
"""Merge a LoRA fine-tuned checkpoint into its base model, writing a standalone
16-bit HF model directory (no GGUF/llama.cpp step -- see scripts/export_to_gguf.py
for that if a deployable quantized export is ever needed instead).

Built for task C10's CPT+SFT condition: merges a CPT-alone LoRA adapter into
base weights so a fresh SFT LoRA can be trained on top of it. The merge pattern
itself (FastLanguageModel.from_pretrained + save_pretrained_merged) is the same
one already used in export_to_gguf.py, just without the downstream GGUF
conversion this use case doesn't need.

The output directory is a normal HF model dir (config.json + safetensors +
tokenizer files) and is reloadable as a fresh base via
FastLanguageModel.from_pretrained(model_name=<output_dir>, ...) -- ft_qa_sft.py's
/ ft_qa_cpt.py's _resolve_model_path() already handles an arbitrary local path
via its Path(model_name).exists() branch, no special-casing needed there.
"""
import argparse
from pathlib import Path

import unsloth
from unsloth import FastLanguageModel

import unsloth.models._utils as _unsloth_utils
import unsloth.models.vision as _unsloth_vision
_noop = lambda *a, **kw: None  # noqa: E731
_unsloth_utils.get_statistics = _noop
_unsloth_vision.get_statistics = _noop


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=str, required=True,
                     help="Path to the fine-tuned LoRA checkpoint directory")
    ap.add_argument("--output_dir", type=str, required=True,
                     help="Where the merged 16-bit HF model is written")
    ap.add_argument("--max_seq_length", type=int, default=2048)
    args = ap.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[merge_lora_checkpoint] Loading checkpoint: {checkpoint}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(checkpoint),
        max_seq_length=args.max_seq_length,
    )

    print(f"[merge_lora_checkpoint] Merging LoRA into 16-bit weights -> {output_dir}")
    model.save_pretrained_merged(str(output_dir), tokenizer, save_method="merged_16bit")
    print(f"[merge_lora_checkpoint] Done -> {output_dir}")


if __name__ == "__main__":
    main()
