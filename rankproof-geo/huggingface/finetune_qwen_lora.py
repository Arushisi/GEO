"""
finetune_qwen_lora.py
Lightweight QLoRA fine-tuning script for Qwen/Qwen2.5-3B-Instruct on the
RankProof GEO dataset (datasets/geo_sft_train.jsonl).

Designed to run on a free Google Colab T4 GPU (16 GB VRAM) or single-GPU machine.
Set HF_REPO_ID (e.g., "arushisingh/rankproof-geo-qwen-lora") and run:
    huggingface-cli login
    python finetune_qwen_lora.py
"""

import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

BASE_MODEL   = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
DATASET_PATH = os.getenv("DATASET_PATH", os.path.join(os.path.dirname(__file__), "datasets", "geo_sft_train.jsonl"))
OUTPUT_DIR   = os.getenv("OUTPUT_DIR", "./outputs/rankproof-geo-lora")
HF_REPO_ID   = os.getenv("HF_REPO_ID", "")  # Optional: e.g. "your-hf-username/rankproof-geo-lora"


def main():
    print(f"Loading dataset from {DATASET_PATH}...")
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
    split = dataset.train_test_split(test_size=0.15, seed=42)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        max_length=512,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved LoRA adapter to {OUTPUT_DIR}")

    if HF_REPO_ID:
        print(f"Pushing LoRA adapter to Hugging Face Hub: {HF_REPO_ID}")
        trainer.model.push_to_hub(HF_REPO_ID)
        tokenizer.push_to_hub(HF_REPO_ID)
        print("Upload complete!")


if __name__ == "__main__":
    main()
