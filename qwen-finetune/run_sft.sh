#!/bin/bash
# Qwen3.5-2B-Instruct QLoRA fine-tuning
# GPU: 4060 8GB

set -e

cd "$(dirname "$0")"

CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3.5-2B-Instruct \
    --tuner_type lora \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#500' \
              'AI-ModelScope/alpaca-gpt4-data-en#500' \
              'swift/self-cognition#500' \
    --bnb_4bit_quant_type nf4 \
    --bnb_4bit_use_double_quant true \
    --quant_method bnb \
    --quant_bits 4 \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --max_length 1024 \
    --output_dir output/qwen3.5-2b-lora \
    --system '你是我的私人助手。' \
    --warmup_ratio 0.05 \
    --logging_steps 5 \
    --eval_steps 50 \
    --save_steps 50 \
    --save_total_limit 2 \
    --dataloader_num_workers 4
