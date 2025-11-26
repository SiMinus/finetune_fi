#!/usr/bin/env python3
"""
数据准备脚本 - 下载和预处理DISC-FinLLM数据集
"""

import json
import random
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
from config import data_config

def download_and_filter_dataset():
    """下载DISC-FinLLM数据集并筛选前3000条"""
    print("=" * 60)
    print("步骤1: 下载DISC-FinLLM数据集")
    print("=" * 60)
    
    # 下载数据集
    print(f"正在从HuggingFace下载数据集: {data_config.dataset_name}")
    dataset = load_dataset(
        data_config.dataset_name,
        split=data_config.dataset_split,
        trust_remote_code=True
    )
    
    print(f"原始数据集大小: {len(dataset)} 条")
    
    # 筛选前N条
    if len(dataset) > data_config.max_samples:
        print(f"筛选前 {data_config.max_samples} 条数据...")
        dataset = dataset.select(range(data_config.max_samples))
    
    print(f"筛选后数据集大小: {len(dataset)} 条")
    return dataset

def format_instruction(example):
    """
    将DISC-FinLLM格式转换为训练格式
    
    DISC-FinLLM格式:
    {
        "instruction": "问题",
        "input": "可能的补充输入",
        "output": "答案"
    }
    
    转换为:
    {
        "messages": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
        ]
    }
    """
    # 构建用户消息
    user_content = example.get("instruction", "")
    if example.get("input", "").strip():
        user_content = f"{user_content}\n{example['input']}"
    
    # 添加系统提示（内嵌到user消息中）
    system_prompt = (
        "你是一个专业的金融领域AI助手，请基于你的金融知识回答问题。"
        "回答需要准确、专业，并在必要时给出风险提示。"
    )
    
    full_user_content = f"{system_prompt}\n\n{user_content}"
    
    return {
        "messages": [
            {"role": "user", "content": full_user_content},
            {"role": "assistant", "content": example.get("output", "")}
        ]
    }

def process_and_split_dataset(dataset):
    """处理数据并划分训练集/验证集"""
    print("\n" + "=" * 60)
    print("步骤2: 格式转换和数据集划分")
    print("=" * 60)
    
    # 格式转换
    print("正在转换数据格式...")
    processed_data = []
    for example in tqdm(dataset, desc="格式化数据"):
        try:
            formatted = format_instruction(example)
            # 验证数据完整性
            if formatted["messages"][0]["content"] and formatted["messages"][1]["content"]:
                processed_data.append(formatted)
        except Exception as e:
            print(f"处理数据时出错: {e}")
            continue
    
    print(f"成功处理 {len(processed_data)} 条数据")
    
    # 随机打乱
    random.seed(42)
    random.shuffle(processed_data)
    
    # 划分训练集和验证集
    split_point = int(len(processed_data) * data_config.train_split_ratio)
    train_data = processed_data[:split_point]
    val_data = processed_data[split_point:]
    
    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_data)} 条 ({data_config.train_split_ratio*100}%)")
    print(f"  验证集: {len(val_data)} 条 ({(1-data_config.train_split_ratio)*100}%)")
    
    return train_data, val_data

def save_dataset(train_data, val_data):
    """保存处理后的数据集"""
    print("\n" + "=" * 60)
    print("步骤3: 保存数据集")
    print("=" * 60)
    
    # 创建目录
    processed_dir = Path(data_config.processed_data_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存为JSONL格式
    train_file = processed_dir / "train.jsonl"
    val_file = processed_dir / "val.jsonl"
    
    print(f"保存训练集到: {train_file}")
    with open(train_file, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"保存验证集到: {val_file}")
    with open(val_file, "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print("\n✓ 数据准备完成!")
    print(f"  训练数据: {train_file}")
    print(f"  验证数据: {val_file}")
    
    # 显示数据样例
    print("\n数据样例:")
    print("-" * 60)
    print(json.dumps(train_data[0], ensure_ascii=False, indent=2))

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("金融领域数据准备流程")
    print("=" * 60)
    print(f"目标数据量: {data_config.max_samples} 条")
    print(f"训练/验证比例: {data_config.train_split_ratio}/{1-data_config.train_split_ratio}")
    print()
    
    # 1. 下载数据
    dataset = download_and_filter_dataset()
    
    # 2. 处理和划分
    train_data, val_data = process_and_split_dataset(dataset)
    
    # 3. 保存数据
    save_dataset(train_data, val_data)

if __name__ == "__main__":
    main()
