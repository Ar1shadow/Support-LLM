"""vLLM 批量生成：对评测集批量生成回复。"""
# src/generate.py
import argparse, json
from datasets import load_from_disk
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from prompts import SCOPED_SYSTEM_PROMPT, with_system

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
p.add_argument("--adapter", default=None)      # LoRA 目录，可选
p.add_argument("--dtype", default="bfloat16")    # T4 上传 half
p.add_argument("--tp", type=int, default=1)      # Kaggle 双 T4 可以传 2
p.add_argument("--split", default="test")
p.add_argument("--n", type=int, default=1)     # 每个 prompt 采样几条
p.add_argument("--temperature", type=float, default=0.0)
p.add_argument("--max_tokens", type=int, default=512)
p.add_argument("--scoped_prompt", action="store_true")   # 做法 A 基线：system prompt 加范围说明
p.add_argument("--out", required=True)
args = p.parse_args()





ds = load_from_disk("data/support")[args.split]
llm = LLM(model=args.model, dtype=args.dtype, tensor_parallel_size=args.tp,
          max_model_len=2048, seed=0,
          enable_lora=args.adapter is not None, max_lora_rank=64)
sp = SamplingParams(n=args.n, temperature=args.temperature,
                    top_p=0.95 if args.temperature > 0 else 1.0, max_tokens=args.max_tokens)
lora = LoRARequest("adapter", 1, args.adapter) if args.adapter else None

prompts = [with_system(ex["prompt"], SCOPED_SYSTEM_PROMPT) if args.scoped_prompt else ex["prompt"] for ex in ds]
outputs = llm.chat(prompts, sp, lora_request=lora)
with open(args.out, "w") as f:
    for ex, prompt, out in zip(ds, prompts, outputs):
        f.write(json.dumps({
            "prompt": prompt,
            "question": ex["prompt"][-1]["content"],
            "reference": ex["completion"][0]["content"],
            "intent": ex["intent"],
            "responses": [o.text for o in out.outputs],
        }, ensure_ascii=False) + "\n")