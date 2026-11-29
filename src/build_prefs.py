"""构建 DPO 偏好对（chosen / rejected）。
默认：每个 prompt 的采样里最高分作 chosen、最低分作 rejected。
--revise：最高分那条若不干净（有编造或分数 < clean_min），让裁判做最小编辑改写，
改写后作 chosen、原回答作 rejected；最高分那条无编造但分数 <= drop_max 的 prompt 直接丢弃（有编造的一律尝试改写，
因为裁判对编造封顶 4 分，再加规则 -3，按分数丢会把可修的样本全丢掉）。"""
# src/build_prefs.py
import argparse, json, random, statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datasets import Dataset, DatasetDict
from judge import score_with_reason, revise
from metrics import invented_specifics, n_words

p = argparse.ArgumentParser()
p.add_argument("--samples", required=True)        # generate.py --n 4 的输出
p.add_argument("--min_gap", type=int, default=2)  # chosen 与 rejected 的最小分差
p.add_argument("--revise", action="store_true")   # 最好的采样有缺陷时改写它作 chosen
p.add_argument("--clean_min", type=int, default=7)  # 干净回答的最低分
p.add_argument("--drop_max", type=int, default=3)   # 最好的采样无编造但 <= 该分数时丢弃 prompt
p.add_argument("--out", default="data/prefs")
args = p.parse_args()

recs = [json.loads(l) for l in open(args.samples)]

def judge_one(question, reference, resp):
    """返回 (分数, 理由, 裁判 invented 列表, 规则是否命中编造)；裁判失败返回 None"""
    s, reason, invented = score_with_reason(question, reference, resp)
    if s is None:
        return None
    regex_hit = invented_specifics(resp)
    if regex_hit:
        s -= 3                                     # 去除编造具体信息是主要训练的目标, 给大惩罚
    return s, reason, invented, regex_hit

def is_clean(j):
    s, _, invented, regex_hit = j
    return s >= args.clean_min and not invented and not regex_hit

def pair(rec, chosen, rejected, hi, lo, source):
    return {"prompt": rec["prompt"],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "score_chosen": hi, "score_rejected": lo, "source": source}

def rate(rec):
    """返回 (pair 或 None, 类别)"""
    scored = []
    for resp in dict.fromkeys(rec["responses"]):  # 去掉完全相同的采样
        j = judge_one(rec["question"], rec["reference"], resp)
        if j is not None:
            scored.append((j, resp))
    if not scored:
        return None, "judge_failed"
    scored.sort(key=lambda x: x[0][0])
    (lo_j, worst), (hi_j, best) = scored[0], scored[-1]

    if not args.revise or is_clean(hi_j):
        if len(scored) < 2 or hi_j[0] - lo_j[0] < args.min_gap:
            return None, "small_gap"
        return pair(rec, best, worst, hi_j[0], lo_j[0], "sampled"), "sampled"

    s, reason, invented, regex_hit = hi_j
    if not invented and not regex_hit and s <= args.drop_max:
        return None, "all_bad"                     # 没有编造却仍很差（偏题等），改写救不了
    rev = revise(rec["question"], best, invented, reason)
    if rev is None or rev == best:
        return None, "revise_failed"
    rev_j = judge_one(rec["question"], rec["reference"], rev)
    if rev_j is None or not is_clean(rev_j) or rev_j[0] <= hi_j[0]:
        return None, "revise_rejected"             # 改写后仍不干净或没变好，丢弃
    return pair(rec, rev, best, rev_j[0], hi_j[0], "revised"), "revised"

with ThreadPoolExecutor(16) as ex:
    results = list(ex.map(rate, recs))
pairs = [x for x, _ in results if x]

print(f"kept {len(pairs)} pairs out of {len(recs)} prompts")
print("outcomes:", dict(Counter(c for _, c in results)))
for src in sorted({x["source"] for x in pairs}):
    sub = [x for x in pairs if x["source"] == src]
    print(f"[{src}] n={len(sub)} "
          f"mean words chosen={statistics.mean(n_words(x['chosen'][0]['content']) for x in sub):.1f} "
          f"rejected={statistics.mean(n_words(x['rejected'][0]['content']) for x in sub):.1f}")

random.seed(0)
random.shuffle(pairs)
n_test = max(50, len(pairs) // 20)
DatasetDict({"train": Dataset.from_list(pairs[n_test:]),
             "test": Dataset.from_list(pairs[:n_test])}).save_to_disk(args.out)
