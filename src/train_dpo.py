"""DPO 训练（TRL）。"""
# src/train_dpo.py
import argparse, json, torch
from datasets import load_from_disk
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

p = argparse.ArgumentParser()
p.add_argument("--model", default="merged/sft-r16")
p.add_argument("--run_name", required=True)
p.add_argument("--beta", type=float, default=0.1)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--sft_weight", type=float, default=0.0)  # >0 时在 DPO loss 上叠加 SFT loss
p.add_argument("--label_smoothing", type=float, default=0.0)  # cDPO：假设该比例的偏好对标签是反的，裁判噪声约 20% 时取 0.1~0.2
args = p.parse_args()

prefs = load_from_disk("data/prefs")
cols = ["prompt", "chosen", "rejected"]
train, test = prefs["train"].select_columns(cols), prefs["test"].select_columns(cols)

loss_type, loss_weights = ["sigmoid"], None          # sigmoid = 原始 DPO
if args.sft_weight > 0:
    loss_type, loss_weights = ["sigmoid", "sft"], [1.0, args.sft_weight]

cfg = DPOConfig(
    output_dir=f"runs/{args.run_name}", run_name=args.run_name, report_to="wandb",
    beta=args.beta, loss_type=loss_type, loss_weights=loss_weights,
    label_smoothing=args.label_smoothing,
    learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=10,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=4, per_device_eval_batch_size=4, gradient_accumulation_steps=4,
    max_length=1024, bf16=True, gradient_checkpointing=True,
    logging_steps=5, eval_strategy="steps", eval_steps=25, save_strategy="no",
    model_init_kwargs={"dtype": torch.bfloat16}, seed=42,
)
peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                         target_modules="all-linear", task_type="CAUSAL_LM")
trainer = DPOTrainer(model=args.model, args=cfg, train_dataset=train,
                     eval_dataset=test, peft_config=peft_config)
trainer.train()
trainer.save_model(f"adapters/{args.run_name}")
json.dump(trainer.evaluate(), open(f"results/train_{args.run_name}.json", "w"), indent=2)