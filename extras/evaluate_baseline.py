#!/usr/bin/env python3
"""
基线评估脚本 - 在微调前评估基础模型性能
这是微调项目的第一步，建立性能基准
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from rouge_score import rouge_scorer
from tqdm import tqdm
from config import model_config, data_config, evaluation_config

def load_base_model():
    """加载基础模型"""
    print(f"加载基础模型: {model_config.model_name}")
    print("提示: 首次运行会下载模型，约14GB，请耐心等待...")
    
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
    
    print(f"✓ 模型加载完成\n")
    
    return model, tokenizer

def generate_response(model, tokenizer, messages):
    """生成回复"""
    # 格式化输入
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # 编码
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    # 生成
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
    
    # 解码
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    
    return response

def calculate_rouge(predictions, references):
    """计算ROUGE分数"""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        rouge1_scores.append(scores['rouge1'].fmeasure)
        rouge2_scores.append(scores['rouge2'].fmeasure)
        rougeL_scores.append(scores['rougeL'].fmeasure)
    
    return {
        "rouge1": sum(rouge1_scores) / len(rouge1_scores),
        "rouge2": sum(rouge2_scores) / len(rouge2_scores),
        "rougeL": sum(rougeL_scores) / len(rougeL_scores)
    }

def calculate_exact_match(predictions, references):
    """计算精确匹配率"""
    matches = sum(1 for pred, ref in zip(predictions, references) 
                  if pred.strip() == ref.strip())
    return matches / len(predictions)

def calculate_financial_accuracy(predictions, references):
    """计算金融术语准确率"""
    financial_keywords = [
        "股票", "债券", "基金", "投资", "收益", "风险", "利率", "通货膨胀",
        "市场", "交易", "证券", "资产", "负债", "现金流", "财务", "盈利",
        "亏损", "分红", "市值", "估值", "融资", "贷款", "信用", "保险"
    ]
    
    keyword_recall_scores = []
    
    for pred, ref in zip(predictions, references):
        ref_keywords = [kw for kw in financial_keywords if kw in ref]
        
        if not ref_keywords:
            continue
        
        matched_keywords = [kw for kw in ref_keywords if kw in pred]
        recall = len(matched_keywords) / len(ref_keywords)
        keyword_recall_scores.append(recall)
    
    return sum(keyword_recall_scores) / len(keyword_recall_scores) if keyword_recall_scores else 0.0

def evaluate_baseline(model, tokenizer, dataset):
    """评估基线模型"""
    print(f"\n{'='*80}")
    print("基线评估 - 评估微调前的基础模型性能")
    print(f"{'='*80}")
    
    predictions = []
    references = []
    questions = []
    
    # 生成预测
    print("\n生成预测...")
    for example in tqdm(dataset, desc="评估进度"):
        messages = example["messages"]
        
        # 提取问题和答案
        user_message = [msg for msg in messages if msg["role"] == "user"][0]
        reference = [msg for msg in messages if msg["role"] == "assistant"][0]["content"]
        
        # 生成预测
        prediction = generate_response(model, tokenizer, [user_message])
        
        predictions.append(prediction)
        references.append(reference)
        questions.append(user_message["content"])
    
    # 计算指标
    print("\n计算评估指标...")
    
    rouge_scores = calculate_rouge(predictions, references)
    exact_match = calculate_exact_match(predictions, references)
    financial_accuracy = calculate_financial_accuracy(predictions, references)
    
    # 输出结果
    results = {
        "model": "基础模型 (未微调)",
        "model_name": model_config.model_name,
        "num_samples": len(predictions),
        "rouge1": rouge_scores["rouge1"],
        "rouge2": rouge_scores["rouge2"],
        "rougeL": rouge_scores["rougeL"],
        "exact_match": exact_match,
        "financial_accuracy": financial_accuracy
    }
    
    print(f"\n{'='*80}")
    print("基线评估结果")
    print(f"{'='*80}")
    print(f"  模型: {results['model_name']}")
    print(f"  样本数量: {results['num_samples']}")
    print(f"  ROUGE-1: {results['rouge1']:.4f}")
    print(f"  ROUGE-2: {results['rouge2']:.4f}")
    print(f"  ROUGE-L: {results['rougeL']:.4f}")
    print(f"  精确匹配: {results['exact_match']:.4f}")
    print(f"  金融术语准确率: {results['financial_accuracy']:.4f}")
    print(f"{'='*80}")
    
    return results, predictions, references, questions

def save_baseline_results(results, predictions, references, questions, output_dir):
    """保存基线评估结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存评估指标
    with open(f"{output_dir}/baseline_metrics.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # 保存详细预测结果
    detailed_results = []
    for i, (q, pred, ref) in enumerate(zip(questions, predictions, references)):
        detailed_results.append({
            "id": i,
            "question": q,
            "prediction": pred,
            "reference": ref
        })
    
    with open(f"{output_dir}/baseline_predictions.json", 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ 基线评估结果已保存到: {output_dir}/")
    print(f"  - baseline_metrics.json: 评估指标")
    print(f"  - baseline_predictions.json: 详细预测结果")

def main():
    """主函数"""
    print("\n" + "=" * 80)
    print("微调项目 - 步骤0: 基线评估")
    print("=" * 80)
    print("\n目的: 评估基础模型在金融问答任务上的表现，建立性能基准")
    print("重要性: 只有知道起点在哪里，才能衡量微调的提升效果")
    print()
    
    # 检查数据是否准备好
    val_file = f"{data_config.processed_data_dir}/val.jsonl"
    if not os.path.exists(val_file):
        print(f"错误: 验证数据不存在: {val_file}")
        print("请先运行 data_preparation.py 准备数据")
        return
    
    # 加载验证集
    print("加载验证集...")
    dataset = load_dataset("json", data_files=val_file)["train"]
    print(f"验证集样本数: {len(dataset)}")
    
    # 限制评估样本数（可选）
    if evaluation_config.max_eval_samples and len(dataset) > evaluation_config.max_eval_samples:
        dataset = dataset.select(range(evaluation_config.max_eval_samples))
        print(f"使用前 {evaluation_config.max_eval_samples} 个样本进行评估")
    
    # 加载基础模型
    print()
    model, tokenizer = load_base_model()
    
    # 执行基线评估
    results, predictions, references, questions = evaluate_baseline(
        model, tokenizer, dataset
    )
    
    # 保存结果
    save_baseline_results(
        results, 
        predictions, 
        references, 
        questions,
        evaluation_config.results_dir
    )
    
    # 提供下一步指引
    print("\n" + "=" * 80)
    print("下一步:")
    print("=" * 80)
    print("1. 查看基线评估结果，了解基础模型的优缺点")
    print("2. 运行 python train.py 开始微调训练")
    print("3. 训练完成后运行 python evaluate.py 对比微调前后的性能")
    print("=" * 80)

if __name__ == "__main__":
    main()
