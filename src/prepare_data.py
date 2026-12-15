"""切分数据：读取原始数据，划分 train/val/test,写入 data/。"""

# src/prepare_data.py
import json, os, random
from collections import defaultdict
from datasets import load_dataset, Dataset, DatasetDict
import numpy as np
from datasets import load_from_disk
from transformers import AutoTokenizer



from prompts import SYSTEM_PROMPT
SEED = 42
N_TEST, N_VAL, N_PREF, N_SFT_MAX = 10, 5, 75, 8000   # 前三个是每个意图的条数

def to_example(instruction, response, intent, category):
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                   {"role": "user", "content": instruction}],
        "completion": [{"role": "assistant", "content": response}],
        "intent": intent, "category": category,
    }

def normalize(text):
    """小写并合并空白：和 Bitext 去重、refusal_data.normalize 一致"""
    return " ".join(text.lower().split())

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

def refusal_examples(rows):
    """拒答样本 {"instruction", "response"?, "label", "source"?} 转成和 Bitext 相同的格式；
    intent 列放 label，category 列放 source（手写题没有 source，记为 handwritten）"""
    return [to_example(r["instruction"], r.get("response", ""), r["label"], r.get("source", "handwritten"))
            for r in rows]

def assert_disjoint(named):
    """named: {组名: [问题文本]}；任意两组按 normalize 有重叠就抛 ValueError"""
    names = list(named)
    keys = {k: {normalize(t) for t in v} for k, v in named.items()}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = keys[a] & keys[b]
            if common:
                raise ValueError(f"overlap between {a} and {b}: {sorted(common)[:5]}")

REFUSAL_DIR = "data/refusal"          # refusal_data.py 的输出
REFUSAL_RAW = "data/refusal_raw.jsonl"  # 手写测试题

def add_refusal(out, bitext_questions):
    """在 Bitext 切分之后追加拒答样本（阶段 1）：sft/val 追加，新增 refusal_dev 和 refusal split。
    Bitext 部分不变，只有 sft 合并后重新打乱"""
    train_r, val_r = load_jsonl(f"{REFUSAL_DIR}/train.jsonl"), load_jsonl(f"{REFUSAL_DIR}/val.jsonl")
    dev_r = load_jsonl(f"{REFUSAL_DIR}/dev.jsonl")
    test_r = load_jsonl(REFUSAL_RAW) + load_jsonl(f"{REFUSAL_DIR}/clinc_test.jsonl")
    assert_disjoint({"refusal_train": [r["instruction"] for r in train_r + val_r],
                     "refusal_dev": [r["instruction"] for r in dev_r],
                     "refusal": [r["instruction"] for r in test_r],
                     "bitext": bitext_questions})
    sft = list(out["sft"]) + refusal_examples(train_r)
    random.Random(SEED + 1).shuffle(sft)
    out["sft"] = Dataset.from_list(sft)
    out["val"] = Dataset.from_list(list(out["val"]) + refusal_examples(val_r))
    out["refusal_dev"] = Dataset.from_list(refusal_examples(dev_r))
    out["refusal"] = Dataset.from_list(refusal_examples(test_r))

def main():
    random.seed(SEED)
    raw = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")

    # 去重：同一句用户问题只留一条，避免同句同时出现在训练集和测试集
    seen, by_intent = set(), defaultdict(list)
    for r in raw:
        key = " ".join(r["instruction"].lower().split())
        if key not in seen:
            seen.add(key)
            by_intent[r["intent"]].append(r)

    splits = defaultdict(list)
    for intent in sorted(by_intent):
        items = by_intent[intent]
        random.shuffle(items)
        a, b, c = N_TEST, N_TEST + N_VAL, N_TEST + N_VAL + N_PREF
        splits["test"] += items[:a]
        splits["val"] += items[a:b]
        splits["pref"] += items[b:c]
        splits["sft"] += items[c:]
    random.shuffle(splits["sft"])
    splits["sft"] = splits["sft"][:N_SFT_MAX]

    out = {k: Dataset.from_list([to_example(r["instruction"], r["response"], r["intent"], r["category"])
                                 for r in v]) for k, v in splits.items()}

    # 自己写的分布外问题，每行 {"instruction": "...", "lang": "en|fr"}，没有参考答案。
    # lang 写进 intent 列，评测时按 intent 分组即可分层统计（en 同语言泛化，fr 跨语言迁移）
    path = "data/ood_raw.jsonl"
    if os.path.exists(path):
        with open(path) as f:
            ood = [json.loads(line) for line in f if line.strip()]
        out["ood"] = Dataset.from_list(
            [to_example(o["instruction"], "", "OOD", o["lang"]) for o in ood])

    if os.path.isdir(REFUSAL_DIR):
        add_refusal(out, [r["instruction"] for v in by_intent.values() for r in v])

    dd = DatasetDict(out)
    dd.save_to_disk("data/support")
    for k, v in dd.items():
        print(k, len(v))


    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    ds = load_from_disk("data/support")["sft"].select(range(2000))
    texts = [tok.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False) for ex in ds]
    lens = [len(tok(t).input_ids) for t in texts]
    print(np.percentile(lens, [50, 90, 99, 100]))   # 一般 99 分位远小于 1024

if __name__ == "__main__":
    main()