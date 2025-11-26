#!/usr/bin/env python3
"""
LoRA微调训练脚本 - 使用transformers + PEFT
"""

import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from datasets import load_dataset
from config import model_config, data_config, training_config

def load_tokenizer_and_model():
    """加载分词器和模型"""
    print("=" * 60)
    print("步骤1: 加载基础模型和分词器")
    print("=" * 60)
    
    # 加载分词器
    print(f"加载分词器: {model_config.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name,
        cache_dir=model_config.model_cache_dir,
        trust_remote_code=True,
        use_fast=False
    )
    
    # 设置pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    print(f"加载模型: {model_config.model_name}")
    print("提示: 首次运行会下载模型，约14GB，请耐心等待...")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name,
        cache_dir=model_config.model_cache_dir,
        torch_dtype=torch.bfloat16 if training_config.bf16 else torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 启用梯度检查点（节省显存）
    if training_config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False  # 与梯度检查点不兼容
    
    print(f"✓ 模型加载完成")
    print(f"  模型参数量: {model.num_parameters() / 1e9:.2f}B")
    
    return tokenizer, model

def setup_lora(model):
    """配置LoRA"""
    print("\n" + "=" * 60)
    print("步骤2: 配置LoRA")
    print("=" * 60)
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        lora_dropout=model_config.lora_dropout,
        target_modules=model_config.target_modules,
        bias="none"
    )
    
    print(f"LoRA配置:")
    print(f"  rank (r): {model_config.lora_r}")
    print(f"  alpha: {model_config.lora_alpha}")
    print(f"  dropout: {model_config.lora_dropout}")
    print(f"  目标模块: {model_config.target_modules}")
    
    # 应用LoRA
    model = get_peft_model(model, lora_config)
    
    # 打印可训练参数
    model.print_trainable_parameters()
    
    return model

def load_and_process_data(tokenizer):
    """加载并处理数据"""
    print("\n" + "=" * 60)
    print("步骤3: 加载训练数据")
    print("=" * 60)
    
    # 加载数据
    data_files = {
        "train": f"{data_config.processed_data_dir}/train.jsonl",
        "validation": f"{data_config.processed_data_dir}/val.jsonl"
    }
    
    print(f"训练数据: {data_files['train']}")
    print(f"验证数据: {data_files['validation']}")
    
    dataset = load_dataset("json", data_files=data_files)
    
    print(f"✓ 数据加载完成")
    print(f"  训练集: {len(dataset['train'])} 条")
    print(f"  验证集: {len(dataset['validation'])} 条")
    
    # 数据预处理函数
    def tokenize_function(examples):
        """将对话格式转换为模型输入"""
        # 使用Qwen2.5的chat template
        texts = []
        for messages in examples["messages"]:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)
        
        # 分词
        model_inputs = tokenizer(
            texts,
            max_length=data_config.max_length,
            truncation=True,
            padding=False  # 使用DataCollator动态padding
        )
        
        # 设置labels（用于计算loss）
        model_inputs["labels"] = model_inputs["input_ids"].copy()
        
        return model_inputs
    
    print("\n正在处理数据...")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing"
    )
    
    return tokenized_dataset

def train(model, tokenizer, tokenized_dataset):
    """执行训练"""
    print("\n" + "=" * 60)
    print("步骤4: 开始训练")
    print("=" * 60)
    
    # 训练参数
    args = TrainingArguments(
        output_dir=training_config.output_dir,
        num_train_epochs=training_config.num_train_epochs,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=training_config.per_device_eval_batch_size,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        learning_rate=training_config.learning_rate,
        warmup_ratio=training_config.warmup_ratio,
        lr_scheduler_type=training_config.lr_scheduler_type,
        optim=training_config.optim,
        weight_decay=training_config.weight_decay,
        max_grad_norm=training_config.max_grad_norm,
        fp16=training_config.fp16,
        bf16=training_config.bf16,
        logging_dir=training_config.logging_dir,
        logging_steps=training_config.logging_steps,
        save_strategy=training_config.save_strategy,
        save_steps=training_config.save_steps,
        save_total_limit=training_config.save_total_limit,
        evaluation_strategy=training_config.eval_strategy,
        eval_steps=training_config.eval_steps,
        load_best_model_at_end=training_config.load_best_model_at_end,
        metric_for_best_model=training_config.metric_for_best_model,
        report_to=training_config.report_to,
        remove_unused_columns=training_config.remove_unused_columns,
        seed=training_config.seed,
        ddp_find_unused_parameters=False,
    )
    
    # Data collator（动态padding）
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    # 创建Trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=data_collator,
    )
    
    # 打印训练信息
    total_steps = len(tokenized_dataset["train"]) * training_config.num_train_epochs // (
        training_config.per_device_train_batch_size * training_config.gradient_accumulation_steps
    )
    print(f"\n训练配置:")
    print(f"  训练轮数: {training_config.num_train_epochs}")
    print(f"  批次大小: {training_config.per_device_train_batch_size}")
    print(f"  梯度累积: {training_config.gradient_accumulation_steps}")
    print(f"  有效批次: {training_config.per_device_train_batch_size * training_config.gradient_accumulation_steps}")
    print(f"  总训练步数: {total_steps}")
    print(f"  学习率: {training_config.learning_rate}")
    print(f"  预估训练时间: ~2-3小时 (RTX 4090)")
    print()
    
    # 开始训练
    print("开始训练...")
    print("提示: 可以使用 tensorboard --logdir logs 查看训练曲线")
    print()
    
    trainer.train()
    
    # 保存最终模型
    final_model_path = f"{training_config.output_dir}/final_model"
    print(f"\n保存最终模型到: {final_model_path}")
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    
    print("\n✓ 训练完成!")
    print(f"  最佳模型: {training_config.output_dir}/checkpoint-best")
    print(f"  最终模型: {final_model_path}")

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("金融领域LoRA微调训练流程")
    print("=" * 60)
    print(f"基础模型: {model_config.model_name}")
    print(f"训练数据: ~{data_config.max_samples * data_config.train_split_ratio:.0f} 条")
    print(f"验证数据: ~{data_config.max_samples * (1-data_config.train_split_ratio):.0f} 条")
    print()
    
    # 1. 加载模型
    tokenizer, model = load_tokenizer_and_model()
    
    # 2. 配置LoRA
    model = setup_lora(model)
    
    # 3. 加载数据
    tokenized_dataset = load_and_process_data(tokenizer)
    
    # 4. 训练
    train(model, tokenizer, tokenized_dataset)

if __name__ == "__main__":
    main()
