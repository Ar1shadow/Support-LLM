"""将 LoRA 权重合并回基座模型。"""
# src/merge_lora.py  用法: python src/merge_lora.py adapters/sft-r16 merged/sft-r16
import sys, torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

adapter_dir, out_dir = sys.argv[1], sys.argv[2]
# 按 adapter_config.json 里记录的基座路径，用 bf16 加载基座再挂 adapter
model = AutoPeftModelForCausalLM.from_pretrained(adapter_dir, dtype=torch.bfloat16)
model = model.merge_and_unload()      # W <- W + (alpha / r) * B @ A，之后就是普通模型
model.save_pretrained(out_dir)
AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)