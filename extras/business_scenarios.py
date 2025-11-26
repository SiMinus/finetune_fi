#!/usr/bin/env python3
"""
真实业务场景测试 - 验证模型在实际金融业务中的应用价值
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from config import model_config, evaluation_config

class FinancialQAModel:
    """金融问答模型"""
    
    def __init__(self, model_path, is_peft=False):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        if is_peft:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_config.model_name,
                cache_dir=model_config.model_cache_dir,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
            self.model = PeftModel.from_pretrained(base_model, model_path)
            self.model = self.model.merge_and_unload()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
        
        self.model.eval()
    
    def chat(self, question, system_prompt=None):
        messages = []
        if system_prompt:
            user_content = f"{system_prompt}\n\n{question}"
        else:
            user_content = question
        
        messages.append({"role": "user", "content": user_content})
        
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=evaluation_config.max_new_tokens,
                temperature=evaluation_config.temperature,
                top_p=evaluation_config.top_p,
                do_sample=evaluation_config.do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        
        return response

# 真实业务场景测试用例
BUSINESS_SCENARIOS = {
    "客户咨询": [
        {
            "scenario": "新手投资者咨询基础概念",
            "question": "我是投资新手，想了解什么是基金定投？有什么好处？",
            "evaluation_criteria": ["通俗易懂", "包含定投概念", "说明好处", "风险提示"],
            "business_value": "降低客服成本，提升客户体验"
        },
        {
            "scenario": "理财产品推荐咨询",
            "question": "我有10万闲钱，想做稳健投资，年化收益期望4-6%，有什么推荐？",
            "evaluation_criteria": ["产品建议", "风险评估", "收益预期", "投资期限"],
            "business_value": "辅助理财顾问，提高服务效率"
        },
        {
            "scenario": "风险承受能力评估",
            "question": "如果我的投资在短期内亏损了20%，我应该怎么办？",
            "evaluation_criteria": ["情绪疏导", "风险教育", "应对策略", "专业建议"],
            "business_value": "提升客户满意度，降低投诉率"
        }
    ],
    
    "投资教育": [
        {
            "scenario": "财报分析教学",
            "question": "如何通过资产负债表判断一家公司的财务健康状况？",
            "evaluation_criteria": ["关键指标", "分析方法", "实际案例", "注意事项"],
            "business_value": "赋能投资者教育，提升品牌价值"
        },
        {
            "scenario": "市场行情解读",
            "question": "什么是市盈率？市盈率高好还是低好？",
            "evaluation_criteria": ["概念清晰", "适用场景", "局限性说明", "行业差异"],
            "business_value": "降低投资者非理性决策风险"
        },
        {
            "scenario": "投资策略指导",
            "question": "价值投资和成长投资有什么区别？我应该选择哪种？",
            "evaluation_criteria": ["策略对比", "适用人群", "风险收益", "实施建议"],
            "business_value": "帮助客户建立正确投资理念"
        }
    ],
    
    "风险管理": [
        {
            "scenario": "市场波动应对",
            "question": "股市大跌时，普通投资者应该如何应对？",
            "evaluation_criteria": ["情绪管理", "风险控制", "操作建议", "长期视角"],
            "business_value": "减少恐慌性抛售，稳定客户资产"
        },
        {
            "scenario": "资产配置建议",
            "question": "为什么要做资产配置？如何做好资产配置？",
            "evaluation_criteria": ["配置原理", "配置方法", "再平衡策略", "实操指南"],
            "business_value": "提升客户资产配置合理性"
        },
        {
            "scenario": "止损策略咨询",
            "question": "什么情况下应该止损？止损点应该如何设置？",
            "evaluation_criteria": ["止损原则", "设置方法", "心理建设", "纪律执行"],
            "business_value": "帮助客户控制风险，避免重大损失"
        }
    ],
    
    "产品解读": [
        {
            "scenario": "基金产品对比",
            "question": "指数基金和主动管理基金有什么区别？哪个更适合定投？",
            "evaluation_criteria": ["产品差异", "费率对比", "风险收益", "选择建议"],
            "business_value": "帮助客户做出明智产品选择"
        },
        {
            "scenario": "债券产品咨询",
            "question": "国债、企业债、可转债有什么区别？风险怎么样？",
            "evaluation_criteria": ["产品分类", "风险等级", "收益特点", "适用场景"],
            "business_value": "扩大产品销售覆盖面"
        },
        {
            "scenario": "衍生品风险提示",
            "question": "期权是什么？普通投资者适合投资期权吗？",
            "evaluation_criteria": ["产品介绍", "风险警示", "适当性要求", "替代方案"],
            "business_value": "保护投资者，降低合规风险"
        }
    ],
    
    "合规与政策": [
        {
            "scenario": "税收政策咨询",
            "question": "股票交易需要缴纳哪些税？分红如何征税？",
            "evaluation_criteria": ["税种说明", "计税方法", "优惠政策", "合规建议"],
            "business_value": "提供专业税务咨询，增强客户信任"
        },
        {
            "scenario": "交易规则解答",
            "question": "什么是T+1交易制度？为什么有这个规定？",
            "evaluation_criteria": ["规则解释", "实施原因", "影响分析", "应对策略"],
            "business_value": "降低投资者违规操作风险"
        }
    ]
}

def evaluate_business_scenario(model, scenario_category, test_cases, system_prompt):
    """评估业务场景"""
    print(f"\n{'='*100}")
    print(f"业务场景: {scenario_category}")
    print(f"{'='*100}\n")
    
    results = []
    
    for i, case in enumerate(test_cases, 1):
        print(f"[测试 {i}/{len(test_cases)}] {case['scenario']}")
        print(f"{'─'*100}")
        print(f"问题: {case['question']}")
        print(f"\n回答:")
        print(f"{'─'*100}")
        
        response = model.chat(case['question'], system_prompt)
        print(response)
        
        print(f"\n{'─'*100}")
        print(f"评估维度: {', '.join(case['evaluation_criteria'])}")
        print(f"业务价值: {case['business_value']}")
        print(f"{'─'*100}\n")
        
        results.append({
            "scenario": case['scenario'],
            "question": case['question'],
            "response": response,
            "evaluation_criteria": case['evaluation_criteria'],
            "business_value": case['business_value']
        })
    
    return results

def main():
    """主函数"""
    print("\n" + "=" * 100)
    print("真实业务场景测试")
    print("=" * 100)
    print("\n目的: 验证微调模型在实际金融业务场景中的应用价值")
    print("覆盖: 客户咨询、投资教育、风险管理、产品解读、合规政策等5大类场景")
    print()
    
    # 加载微调模型
    finetuned_model_path = f"{evaluation_config.finetuned_model_path}/final_model"
    
    if not os.path.exists(finetuned_model_path):
        print(f"错误: 微调模型不存在: {finetuned_model_path}")
        print("请先运行 train.py 完成模型训练")
        return
    
    print(f"加载微调模型: {finetuned_model_path}")
    model = FinancialQAModel(finetuned_model_path)
    print("✓ 模型加载完成\n")
    
    system_prompt = "你是一个金融领域的智能助手，请用专业、准确、易懂的方式回答用户的金融问题。"
    
    all_results = {}
    
    # 遍历所有业务场景
    for category, test_cases in BUSINESS_SCENARIOS.items():
        results = evaluate_business_scenario(
            model, category, test_cases, system_prompt
        )
        all_results[category] = results
    
    # 保存结果
    output_dir = evaluation_config.results_dir
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = f"{output_dir}/business_scenarios_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    # 统计信息
    total_scenarios = sum(len(cases) for cases in BUSINESS_SCENARIOS.values())
    
    print("\n" + "=" * 100)
    print("测试完成")
    print("=" * 100)
    print(f"测试场景数: {total_scenarios}")
    print(f"业务类别: {len(BUSINESS_SCENARIOS)}")
    print(f"结果保存: {output_file}")
    print()
    print("建议:")
    print("1. 人工评审每个场景的回答质量")
    print("2. 根据评估维度打分，识别模型优缺点")
    print("3. 对于表现不佳的场景，增加相关训练数据")
    print("4. 在实际业务中小范围试点，收集用户反馈")
    print("=" * 100)

if __name__ == "__main__":
    main()
