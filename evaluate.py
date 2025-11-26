#!/usr/bin/env python3
"""
评估脚本 - 评估微调后的模型性能
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset
from rouge_score import rouge_scorer
from tqdm import tqdm
from config import model_config, data_config, evaluation_config

def load_model_and_tokenizer(model_path, is_peft=False):
    """加载模型和分词器"""
    print(f"加载模型: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=False
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if is_peft:
        # 加载基础模型
        base_model = AutoModelForCausalLM.from_pretrained(
            model_config.model_name,
            cache_dir=model_config.model_cache_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        # 加载LoRA权重
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.merge_and_unload()  # 合并权重，提升推理速度
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
    
    model.eval()
    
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
    
    # 解码（只取生成的部分）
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
    """计算金融术语准确率（简化版）"""
    # 常见金融关键词
    financial_keywords = [
        "股票", "债券", "基金", "投资", "收益", "风险", "利率", "通货膨胀",
        "市场", "交易", "证券", "资产", "负债", "现金流", "财务", "盈利",
        "亏损", "分红", "市值", "估值", "融资", "贷款", "信用", "保险"
    ]
    
    keyword_recall_scores = []
    
    for pred, ref in zip(predictions, references):
        # 统计参考答案中的金融关键词
        ref_keywords = [kw for kw in financial_keywords if kw in ref]
        
        if not ref_keywords:
            continue
        
        # 统计预测中包含的关键词
        matched_keywords = [kw for kw in ref_keywords if kw in pred]
        
        # 计算召回率
        recall = len(matched_keywords) / len(ref_keywords)
        keyword_recall_scores.append(recall)
    
    return sum(keyword_recall_scores) / len(keyword_recall_scores) if keyword_recall_scores else 0.0

def evaluate_model(model, tokenizer, dataset, model_name="model"):
    """评估模型"""
    print(f"\n{'='*60}")
    print(f"评估模型: {model_name}")
    print(f"{'='*60}")
    
    predictions = []
    references = []
    
    # 生成预测
    print("生成预测...")
    for example in tqdm(dataset):
        messages = example["messages"]
        
        # 提取用户问题和参考答案
        user_message = [msg for msg in messages if msg["role"] == "user"][0]
        reference = [msg for msg in messages if msg["role"] == "assistant"][0]["content"]
        
        # 生成预测
        prediction = generate_response(
            model, 
            tokenizer, 
            [user_message]
        )
        
        predictions.append(prediction)
        references.append(reference)
    
    # 计算指标
    print("计算评估指标...")
    
    # ROUGE
    rouge_scores = calculate_rouge(predictions, references)
    
    # 精确匹配
    exact_match = calculate_exact_match(predictions, references)
    
    # 金融术语准确率
    financial_accuracy = calculate_financial_accuracy(predictions, references)
    
    # 输出结果
    results = {
        "model": model_name,
        "num_samples": len(predictions),
        "rouge1": rouge_scores["rouge1"],
        "rouge2": rouge_scores["rouge2"],
        "rougeL": rouge_scores["rougeL"],
        "exact_match": exact_match,
        "financial_accuracy": financial_accuracy
    }
    
    print(f"\n评估结果:")
    print(f"  样本数量: {results['num_samples']}")
    print(f"  ROUGE-1: {results['rouge1']:.4f}")
    print(f"  ROUGE-2: {results['rouge2']:.4f}")
    print(f"  ROUGE-L: {results['rougeL']:.4f}")
    print(f"  精确匹配: {results['exact_match']:.4f}")
    print(f"  金融术语准确率: {results['financial_accuracy']:.4f}")
    
    return results, predictions, references

def compare_models(base_results, finetuned_results):
    """对比基础模型和微调模型"""
    print(f"\n{'='*60}")
    print("模型对比")
    print(f"{'='*60}")
    print(f"\n{'指标':<20} {'基础模型':>12} {'微调模型':>12} {'提升':>12}")
    print("-" * 60)
    
    metrics = [
        ("ROUGE-1", "rouge1"),
        ("ROUGE-2", "rouge2"),
        ("ROUGE-L", "rougeL"),
        ("精确匹配", "exact_match"),
        ("金融术语准确率", "financial_accuracy")
    ]
    
    for name, key in metrics:
        base_val = base_results[key]
        ft_val = finetuned_results[key]
        improvement = ((ft_val - base_val) / base_val * 100) if base_val > 0 else 0
        
        print(f"{name:<20} {base_val:>12.4f} {ft_val:>12.4f} {improvement:>11.2f}%")

def save_predictions(predictions, references, output_path):
    """保存预测结果"""
    results = []
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        results.append({
            "id": i,
            "prediction": pred,
            "reference": ref
        })
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n预测结果已保存到: {output_path}")

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("金融领域微调模型评估")
    print("=" * 60)
    
    # 加载验证集
    print("\n加载验证集...")
    val_file = f"{data_config.processed_data_dir}/val.jsonl"
    dataset = load_dataset("json", data_files=val_file)["train"]
    print(f"验证集样本数: {len(dataset)}")
    
    # 限制评估样本数
    if evaluation_config.max_eval_samples and len(dataset) > evaluation_config.max_eval_samples:
        dataset = dataset.select(range(evaluation_config.max_eval_samples))
        print(f"使用前 {evaluation_config.max_eval_samples} 个样本进行评估")
    
    # 评估基础模型
    print("\n" + "=" * 60)
    print("1. 评估基础模型")
    print("=" * 60)
    base_model, base_tokenizer = load_model_and_tokenizer(model_config.model_name)
    base_results, base_predictions, references = evaluate_model(
        base_model, 
        base_tokenizer, 
        dataset,
        "基础模型"
    )
    
    # 清理显存
    del base_model
    torch.cuda.empty_cache()
    
    # 评估微调模型
    print("\n" + "=" * 60)
    print("2. 评估微调模型")
    print("=" * 60)
    finetuned_model_path = f"{evaluation_config.finetuned_model_path}/final_model"
    
    if not os.path.exists(finetuned_model_path):
        print(f"警告: 微调模型不存在: {finetuned_model_path}")
        print("请先运行 train.py 完成模型训练")
        return
    
    ft_model, ft_tokenizer = load_model_and_tokenizer(finetuned_model_path)
    ft_results, ft_predictions, _ = evaluate_model(
        ft_model,
        ft_tokenizer,
        dataset,
        "微调模型"
    )
    
    # 对比结果
    compare_models(base_results, ft_results)
    
    # 保存结果
    os.makedirs(evaluation_config.results_dir, exist_ok=True)
    
    # 保存评估指标
    with open(f"{evaluation_config.results_dir}/eval_metrics.json", 'w', encoding='utf-8') as f:
        json.dump({
            "base_model": base_results,
            "finetuned_model": ft_results
        }, f, ensure_ascii=False, indent=2)
    
    # 保存预测结果
    save_predictions(
        base_predictions, 
        references, 
        f"{evaluation_config.results_dir}/base_predictions.json"
    )
    save_predictions(
        ft_predictions,
        references,
        f"{evaluation_config.results_dir}/finetuned_predictions.json"
    )
    
    print(f"\n✓ 评估完成!")
    print(f"  结果保存在: {evaluation_config.results_dir}/")

if __name__ == "__main__":
    main()
