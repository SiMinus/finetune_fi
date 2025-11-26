#!/usr/bin/env python3
"""
失败案例分析工具 - 分析模型在哪些情况下表现不佳
帮助定位模型短板，指导后续优化方向
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from rouge_score import rouge_scorer
from tqdm import tqdm
from config import model_config, data_config, evaluation_config

def load_model(model_path, is_peft=False):
    """加载模型"""
    from peft import PeftModel
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if is_peft:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_config.model_name,
            cache_dir=model_config.model_cache_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.merge_and_unload()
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
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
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

def analyze_failures(model, tokenizer, dataset, top_k=20):
    """分析失败案例"""
    print("\n生成预测并计算得分...")
    
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
    
    results = []
    
    for example in tqdm(dataset):
        messages = example["messages"]
        
        user_message = [msg for msg in messages if msg["role"] == "user"][0]
        reference = [msg for msg in messages if msg["role"] == "assistant"][0]["content"]
        
        # 提取问题（去掉系统提示）
        question = user_message["content"].split("\n\n", 1)[-1] if "\n\n" in user_message["content"] else user_message["content"]
        
        # 生成预测
        prediction = generate_response(model, tokenizer, [user_message])
        
        # 计算ROUGE-L得分
        rouge_score = scorer.score(reference, prediction)['rougeL'].fmeasure
        
        # 分析失败类型
        failure_types = []
        
        # 1. 答非所问
        if rouge_score < 0.2:
            failure_types.append("答非所问")
        
        # 2. 回答过短
        if len(prediction) < len(reference) * 0.3:
            failure_types.append("回答过短")
        
        # 3. 回答冗长
        if len(prediction) > len(reference) * 2:
            failure_types.append("回答冗长")
        
        # 4. 缺少关键术语
        financial_keywords = ["股票", "债券", "基金", "投资", "收益", "风险", "市场", "资产", "利率"]
        ref_keywords = [kw for kw in financial_keywords if kw in reference]
        pred_keywords = [kw for kw in ref_keywords if kw in prediction]
        
        if ref_keywords and len(pred_keywords) / len(ref_keywords) < 0.5:
            failure_types.append("缺少关键术语")
        
        # 5. 重复内容
        if len(set(prediction.split())) / len(prediction.split()) < 0.6:
            failure_types.append("重复内容")
        
        results.append({
            "question": question,
            "prediction": prediction,
            "reference": reference,
            "rouge_l": rouge_score,
            "failure_types": failure_types,
            "pred_length": len(prediction),
            "ref_length": len(reference)
        })
    
    # 按ROUGE-L得分排序，取得分最低的top_k个
    results.sort(key=lambda x: x['rouge_l'])
    worst_cases = results[:top_k]
    
    return worst_cases, results

def categorize_failures(failure_cases):
    """失败案例分类统计"""
    failure_stats = {
        "答非所问": [],
        "回答过短": [],
        "回答冗长": [],
        "缺少关键术语": [],
        "重复内容": []
    }
    
    for case in failure_cases:
        for failure_type in case['failure_types']:
            if failure_type in failure_stats:
                failure_stats[failure_type].append(case)
    
    return failure_stats

def print_failure_analysis(worst_cases, failure_stats):
    """打印失败分析报告"""
    print("\n" + "=" * 100)
    print("失败案例分析报告")
    print("=" * 100)
    
    # 统计信息
    print(f"\n【统计概览】")
    print(f"最差案例数: {len(worst_cases)}")
    print(f"平均ROUGE-L: {sum(c['rouge_l'] for c in worst_cases) / len(worst_cases):.4f}")
    print()
    
    print("【失败类型分布】")
    for failure_type, cases in failure_stats.items():
        if cases:
            print(f"  {failure_type}: {len(cases)} 例")
    print()
    
    # 展示典型失败案例
    print("=" * 100)
    print("典型失败案例（ROUGE-L最低的5个）")
    print("=" * 100)
    
    for i, case in enumerate(worst_cases[:5], 1):
        print(f"\n【案例 {i}】ROUGE-L: {case['rouge_l']:.4f}")
        print(f"失败类型: {', '.join(case['failure_types']) if case['failure_types'] else '无明显失败'}")
        print(f"{'─'*100}")
        print(f"问题:\n{case['question']}")
        print(f"\n模型回答 (长度: {case['pred_length']}):\n{case['prediction']}")
        print(f"\n参考答案 (长度: {case['ref_length']}):\n{case['reference']}")
        print(f"{'─'*100}")
    
    # 改进建议
    print("\n" + "=" * 100)
    print("改进建议")
    print("=" * 100)
    
    if failure_stats["答非所问"]:
        print("\n✗ 答非所问 ({} 例)".format(len(failure_stats["答非所问"])))
        print("  原因: 模型未能正确理解问题意图")
        print("  建议: 增加类似问题的训练样本，强化问题理解能力")
    
    if failure_stats["回答过短"]:
        print("\n✗ 回答过短 ({} 例)".format(len(failure_stats["回答过短"])))
        print("  原因: 生成长度不足，信息不完整")
        print("  建议: 调整max_new_tokens参数，或在数据中增加详细回答示例")
    
    if failure_stats["回答冗长"]:
        print("\n✗ 回答冗长 ({} 例)".format(len(failure_stats["回答冗长"])))
        print("  原因: 生成内容过于啰嗦")
        print("  建议: 在训练数据中强调简洁性，或调整temperature降低随机性")
    
    if failure_stats["缺少关键术语"]:
        print("\n✗ 缺少关键术语 ({} 例)".format(len(failure_stats["缺少关键术语"])))
        print("  原因: 未使用金融领域专业术语")
        print("  建议: 增加术语相关训练数据，或使用术语增强的损失函数")
    
    if failure_stats["重复内容"]:
        print("\n✗ 重复内容 ({} 例)".format(len(failure_stats["重复内容"])))
        print("  原因: 生成过程中出现重复")
        print("  建议: 增加repetition_penalty参数，或调整训练数据质量")
    
    print("\n" + "=" * 100)

def save_failure_analysis(worst_cases, failure_stats, output_dir):
    """保存失败分析结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存最差案例
    with open(f"{output_dir}/worst_cases.json", 'w', encoding='utf-8') as f:
        json.dump(worst_cases, f, ensure_ascii=False, indent=2)
    
    # 保存失败分类
    failure_summary = {}
    for failure_type, cases in failure_stats.items():
        failure_summary[failure_type] = {
            "count": len(cases),
            "examples": [
                {
                    "question": c["question"],
                    "rouge_l": c["rouge_l"]
                }
                for c in cases[:3]  # 只保存前3个例子
            ]
        }
    
    with open(f"{output_dir}/failure_stats.json", 'w', encoding='utf-8') as f:
        json.dump(failure_summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ 失败分析结果已保存到: {output_dir}/")
    print(f"  - worst_cases.json: 最差案例详情")
    print(f"  - failure_stats.json: 失败类型统计")

def main():
    """主函数"""
    print("\n" + "=" * 100)
    print("失败案例分析工具")
    print("=" * 100)
    print("\n目的: 分析微调模型在哪些情况下表现不佳，找出改进方向")
    print()
    
    # 检查数据
    val_file = f"{data_config.processed_data_dir}/val.jsonl"
    if not os.path.exists(val_file):
        print(f"错误: 验证数据不存在: {val_file}")
        print("请先运行 data_preparation.py 准备数据")
        return
    
    # 加载验证集
    print("加载验证集...")
    dataset = load_dataset("json", data_files=val_file)["train"]
    print(f"验证集样本数: {len(dataset)}")
    
    # 加载微调模型
    finetuned_model_path = f"{evaluation_config.finetuned_model_path}/final_model"
    
    if not os.path.exists(finetuned_model_path):
        print(f"错误: 微调模型不存在: {finetuned_model_path}")
        print("请先运行 train.py 完成模型训练")
        return
    
    print(f"\n加载微调模型: {finetuned_model_path}")
    model, tokenizer = load_model(finetuned_model_path)
    print("✓ 模型加载完成")
    
    # 分析失败案例
    worst_cases, all_results = analyze_failures(model, tokenizer, dataset, top_k=20)
    
    # 失败分类
    failure_stats = categorize_failures(worst_cases)
    
    # 打印分析报告
    print_failure_analysis(worst_cases, failure_stats)
    
    # 保存结果
    save_failure_analysis(worst_cases, failure_stats, evaluation_config.results_dir)
    
    print("\n建议后续行动:")
    print("1. 人工审核最差案例，深入分析失败原因")
    print("2. 针对性地增加训练数据或调整超参数")
    print("3. 重新训练后再次运行失败分析，对比改进效果")
    print("=" * 100)

if __name__ == "__main__":
    main()
