#!/usr/bin/env python3
"""
推理测试脚本 - 测试微调后的模型
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from config import model_config, evaluation_config

class FinancialQAModel:
    """金融问答模型"""
    
    def __init__(self, model_path, is_peft=False):
        """初始化模型"""
        print(f"加载模型: {model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        if is_peft:
            # 加载基础模型
            base_model = AutoModelForCausalLM.from_pretrained(
                model_config.model_name,
                cache_dir=model_config.model_cache_dir,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
            # 加载LoRA权重并合并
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
        print("✓ 模型加载完成\n")
    
    def chat(self, question, system_prompt=None):
        """对话接口"""
        # 构建消息
        messages = []
        
        if system_prompt:
            # 将系统提示嵌入到用户消息中
            user_content = f"{system_prompt}\n\n{question}"
        else:
            user_content = question
        
        messages.append({
            "role": "user",
            "content": user_content
        })
        
        # 格式化输入
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # 编码
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        # 生成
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
        
        # 解码
        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        
        return response

def test_financial_scenarios():
    """测试金融场景"""
    # 测试用例
    test_cases = [
        {
            "question": "什么是股票?",
            "category": "基础概念"
        },
        {
            "question": "如何计算股票的市盈率?",
            "category": "计算问题"
        },
        {
            "question": "投资基金和股票有什么区别?",
            "category": "对比分析"
        },
        {
            "question": "什么是通货膨胀?它对投资有什么影响?",
            "category": "经济概念"
        },
        {
            "question": "如何评估一只股票的投资价值?",
            "category": "投资策略"
        },
        {
            "question": "什么是债券收益率?",
            "category": "债券知识"
        },
        {
            "question": "简述现金流量表的作用",
            "category": "财务报表"
        },
        {
            "question": "什么是资产负债表?",
            "category": "财务报表"
        },
        {
            "question": "如何理解风险和收益的关系?",
            "category": "投资理论"
        },
        {
            "question": "什么是分散投资?为什么重要?",
            "category": "风险管理"
        }
    ]
    
    # 系统提示（与训练时一致）
    system_prompt = "你是一个金融领域的智能助手，请用专业、准确、易懂的方式回答用户的金融问题。"
    
    # 加载微调模型
    finetuned_model_path = f"{evaluation_config.finetuned_model_path}/final_model"
    
    if not os.path.exists(finetuned_model_path):
        print(f"错误: 微调模型不存在: {finetuned_model_path}")
        print("请先运行 train.py 完成模型训练")
        return
    
    print("=" * 80)
    print("金融领域微调模型测试")
    print("=" * 80)
    print()
    
    model = FinancialQAModel(finetuned_model_path)
    
    # 测试
    for i, test_case in enumerate(test_cases, 1):
        question = test_case["question"]
        category = test_case["category"]
        
        print(f"\n{'='*80}")
        print(f"测试 {i}/{len(test_cases)} - {category}")
        print(f"{'='*80}")
        print(f"\n问题: {question}")
        print(f"\n回答:")
        print("-" * 80)
        
        response = model.chat(question, system_prompt)
        print(response)
        print("-" * 80)

def interactive_chat():
    """交互式对话"""
    # 加载模型
    finetuned_model_path = f"{evaluation_config.finetuned_model_path}/final_model"
    
    if not os.path.exists(finetuned_model_path):
        print(f"错误: 微调模型不存在: {finetuned_model_path}")
        print("请先运行 train.py 完成模型训练")
        return
    
    print("=" * 80)
    print("金融领域智能助手 - 交互式对话")
    print("=" * 80)
    print()
    
    model = FinancialQAModel(finetuned_model_path)
    
    system_prompt = "你是一个金融领域的智能助手，请用专业、准确、易懂的方式回答用户的金融问题。"
    
    print("提示: 输入 'quit' 或 'exit' 退出对话\n")
    
    while True:
        try:
            question = input("\n问题: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\n再见!")
                break
            
            if not question:
                continue
            
            print("\n回答:")
            print("-" * 80)
            response = model.chat(question, system_prompt)
            print(response)
            print("-" * 80)
            
        except KeyboardInterrupt:
            print("\n\n再见!")
            break
        except Exception as e:
            print(f"\n错误: {e}")

def main():
    """主函数"""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        # 交互式模式
        interactive_chat()
    else:
        # 批量测试模式
        test_financial_scenarios()
        
        print("\n\n" + "=" * 80)
        print("提示: 使用 --interactive 参数启动交互式对话模式")
        print("例如: python inference.py --interactive")
        print("=" * 80)

if __name__ == "__main__":
    main()
