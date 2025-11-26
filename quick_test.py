#!/usr/bin/env python3
"""
快速测试 - 从验证集随机抽取几个问题，测试基础模型的回答效果
无需等待完整评估，快速了解模型表现
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import random
from config import model_config, data_config, evaluation_config

def load_base_model():
    """加载基础模型"""
    print("加载基础模型...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name,
        cache_dir=model_config.model_cache_dir,
        trust_remote_code=True,
        use_fast=False
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_name,
        cache_dir=model_config.model_cache_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    model.eval()
    print("✓ 模型加载完成\n")
    
    return model, tokenizer

def generate_response(model, tokenizer, messages):
    """生成回复"""
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=evaluation_config.max_new_tokens,
            temperature=evaluation_config.temperature,
            top_p=evaluation_config.top_p,
            do_sample=evaluation_config.do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    
    return response

def main():
    """主函数"""
    print("\n" + "=" * 100)
    print("快速测试 - 基础模型金融问答能力")
    print("=" * 100)
    print()
    
    # 检查数据
    val_file = f"{data_config.processed_data_dir}/val.jsonl"
    if not os.path.exists(val_file):
        print(f"错误: 验证数据不存在: {val_file}")
        print("请先运行 python data_preparation.py 准备数据")
        return
    
    # 加载验证集
    print("加载验证集...")
    dataset = load_dataset("json", data_files=val_file)["train"]
    print(f"验证集样本数: {len(dataset)}")
    
    # 随机抽取5个样本
    num_samples = 5
    random.seed(42)
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    selected_samples = [dataset[i] for i in indices]
    
    print(f"随机抽取 {len(selected_samples)} 个问题进行测试\n")
    
    # 加载模型
    model, tokenizer = load_base_model()
    
    # 测试每个样本
    for i, example in enumerate(selected_samples, 1):
        messages = example["messages"]
        
        # 提取问题和参考答案
        user_message = [msg for msg in messages if msg["role"] == "user"][0]
        reference = [msg for msg in messages if msg["role"] == "assistant"][0]["content"]
        
        # 提取纯问题（去掉系统提示）
        question = user_message["content"].split("\n\n", 1)[-1] if "\n\n" in user_message["content"] else user_message["content"]
        
        print("=" * 100)
        print(f"测试 {i}/{len(selected_samples)}")
        print("=" * 100)
        print(f"\n【问题】\n{question}")
        print(f"\n【模型回答】")
        print("─" * 100)
        
        # 生成回答
        response = generate_response(model, tokenizer, [user_message])
        print(response)
        
        print("─" * 100)
        print(f"\n【参考答案】\n{reference}")
        print("\n")
    
    print("=" * 100)
    print("测试完成!")
    print("=" * 100)
    print("\n观察要点:")
    print("1. 模型是否理解了问题？")
    print("2. 回答是否包含关键信息？")
    print("3. 是否使用了金融专业术语？")
    print("4. 回答的完整性和准确性如何？")
    print("\n提示: 这是微调前的基础模型表现，微调后应该有明显提升")
    print("=" * 100)

if __name__ == "__main__":
    main()
