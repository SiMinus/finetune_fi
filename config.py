"""
配置文件 - 所有超参数和路径配置
"""

from dataclasses import dataclass
from pathlib import Path

# 路径配置
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"
LOGS_DIR = BASE_DIR / "logs"

# 创建必要目录
for dir_path in [DATA_DIR, MODEL_DIR, OUTPUT_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)

@dataclass
class ModelConfig:
    """模型配置"""
    # 基础模型
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    model_cache_dir: str = str(MODEL_DIR / "base_model")
    
    # LoRA配置
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list = None
    
    def __post_init__(self):
        if self.target_modules is None:
            # Qwen2.5的所有线性层
            self.target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]

@dataclass
class DataConfig:
    """数据配置"""
    # 数据集
    dataset_name: str = "sufe-ai4finance/DISC-FinLLM"
    dataset_split: str = "train"
    max_samples: int = 3000  # 使用3000条数据
    
    # 数据处理
    max_length: int = 2048
    train_split_ratio: float = 0.95  # 95%训练，5%验证
    
    # 数据路径
    processed_data_dir: str = str(DATA_DIR / "processed")
    raw_data_dir: str = str(DATA_DIR / "raw")

@dataclass
class TrainingConfig:
    """训练配置"""
    # 基础训练参数
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4  # 有效batch=16
    
    # 学习率调度
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    
    # 优化器
    optim: str = "adamw_torch"
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    
    # 精度和性能
    fp16: bool = False
    bf16: bool = True  # 使用BF16混合精度
    gradient_checkpointing: bool = True  # 节省显存
    
    # 保存和日志
    output_dir: str = str(OUTPUT_DIR / "checkpoints")
    logging_dir: str = str(LOGS_DIR)
    logging_steps: int = 10
    save_strategy: str = "steps"
    save_steps: int = 100
    save_total_limit: int = 3
    
    # 评估
    eval_strategy: str = "steps"
    eval_steps: int = 100
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    
    # 其他
    seed: int = 42
    report_to: str = "tensorboard"
    remove_unused_columns: bool = False

@dataclass
class EvaluationConfig:
    """评估配置"""
    # 生成参数
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    
    # 评估路径
    finetuned_model_path: str = str(OUTPUT_DIR / "checkpoints")
    results_dir: str = str(OUTPUT_DIR / "eval_results")
    max_eval_samples: int = None  # None表示使用全部验证集
    
    # 评估指标
    metrics: list = None
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["rouge", "exact_match", "financial_accuracy"]

# 实例化配置
model_config = ModelConfig()
data_config = DataConfig()
training_config = TrainingConfig()
eval_config = EvaluationConfig()
