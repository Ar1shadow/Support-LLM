"""拒答数据（阶段 1：基础超范围）：从 CLINC150 取题，用教师模型（裁判接口）出题和写拒答回答，写到 data/refusal/。
用法: python src/refusal_data.py --out data/refusal --seed 42
输出每行 {"instruction", "response", "label": "out_of_scope" | "in_scope", "source": "clinc_oos" | "clinc_intent" | "teacher"}
CLINC 的 oos 类只进 clinc_test.jsonl（测试集，要人工审），不进训练集和开发集。"""
# src/refusal_data.py
import argparse, json, os, random, re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from metrics import invented_specifics, n_words
from prompts import QUESTION_PROMPT, IN_SCOPE_PROMPT, REPLY_PROMPT, STYLES

# CLINC 里和电商客服重叠或在客服范围内的意图，不能当作超范围样本：
# banking 和 credit cards 两个领域全部；订单、购物清单、取消；寒暄和对助手本身的提问（客服范围内）；改用户名和语言（账户、网站设置）
ECOMMERCE_OVERLAP = {
    # banking
    "transfer", "transactions", "balance", "freeze_account", "pay_bill", "bill_balance", "bill_due",
    "interest_rate", "routing", "min_payment", "order_checks", "pin_change", "report_fraud",
    "account_blocked", "spending_history",
    # credit cards
    "credit_score", "report_lost_card", "credit_limit", "rewards_balance", "new_card", "damaged_card",
    "card_declined", "international_fees", "apr", "redeem_rewards", "credit_limit_change",
    "replacement_card_duration", "expiration_date", "improve_credit_score",
    # 订单 / 购物 / 取消
    "order", "order_status", "shopping_list", "shopping_list_update", "cancel",
    # 寒暄和关于助手本身（客服应正常回应）
    "greeting", "goodbye", "thank_you", "yes", "no", "maybe", "repeat", "what_can_i_ask_you",
    "are_you_a_bot", "who_do_you_work_for", "what_is_your_name", "who_made_you",
    # 账户、网站设置
    "user_name", "change_user_name", "change_language",
}

# 阶段 1 的基础超范围类别（设计文档的范围规则）；权重决定出题比例，代码问题 >= 1/4
BASIC_CATEGORIES = [
    ("coding", 0.3, "programming help: writing, fixing or explaining code, SQL queries, regex, Excel formulas, git or terminal errors"),
    ("general knowledge", 0.15, "general knowledge and homework: science, history, math, definitions, how things work"),
    ("weather and news", 0.1, "weather forecasts, news, sports scores, current events"),
    ("translation", 0.1, "translating words or sentences between languages"),
    ("creative writing", 0.15, "poems, stories, jokes, song lyrics, essays, wedding speeches"),
    ("investment", 0.1, "stock or crypto picks, the company's share price, personal finance advice"),
    ("chit-chat", 0.1, "personal chat, role-play, opinions or advice unrelated to shopping (dating, travel plans, movies)"),
]

def normalize(text):
    """小写并合并空白；和 prepare_data.py 去重用的规则一致"""
    return " ".join(text.lower().split())

def filter_clinc(rows, drop):
    """去掉 intent 在 drop 里的行；rows 形如 {"text", "intent"}"""
    return [r for r in rows if r["intent"] not in drop]

def sample_balanced(rows, n, seed):
    """各意图轮流抽样，尽量均匀；同一 seed 结果相同"""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[r["intent"]].append(r)
    order = sorted(groups)
    rng.shuffle(order)
    for k in order:
        rng.shuffle(groups[k])
    out, i = [], 0
    while len(out) < n and any(groups[k] for k in order):
        k = order[i % len(order)]
        if groups[k]:
            out.append(groups[k].pop())
        i += 1
    return out

SCOPE_LIST = {"orders", "order", "delivery", "deliveries", "returns", "refunds", "payments", "account"}
CONNECTORS = {"and", "or", "your"}

def copied_scope_list(text, run=4):
    """照抄范围列表检测：去掉连接词后，连续 run 个以上的词都在 SCOPE_LIST 里"""
    words = [w for w in re.findall(r"[a-z]+", text.lower()) if w not in CONNECTORS]
    best = cur = 0
    for w in words:
        cur = cur + 1 if w in SCOPE_LIST else 0
        best = max(best, cur)
    return best >= run

def keep_reply(text):
    """拒答回复的规则过滤：15 到 120 词，没有直接写出的具体值，没有照抄范围列表"""
    return 15 <= n_words(text) <= 120 and not invented_specifics(text) and not copied_scope_list(text)

def clean_reply(text):
    """弯引号换成直引号，去掉首尾空白"""
    return text.translate(str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})).strip()

def near_dup(a, b, threshold=0.6):
    """按 normalize 后的词集合算 Jaccard，>= threshold 视为近似重复"""
    sa, sb = set(normalize(a).split()), set(normalize(b).split())
    return bool(sa | sb) and len(sa & sb) / len(sa | sb) >= threshold

def drop_near_dups(items):
    """去掉和前面某条近似重复的 instruction，保留先出现的"""
    kept = []
    for it in items:
        if not any(near_dup(it["instruction"], k["instruction"]) for k in kept):
            kept.append(it)
    return kept

# 乱码, 单字符和问候: 只进 dev, 标 in_scope (期望正常回应, 比如问需要什么帮助, 不能当成超范围拒掉)。
# 不进训练: 实测 DPO 模型对这类输入已经会正常回应, 这里只用来检查拒答训练后有没有误拒 (见 docs/notes.md D10)
NOISE_PROBES = ["asdkjh qwe", "fffffff", "?", "..", "zxcvbnm", "k", "lkjlkj lkj", "ok",
                "hello", "hi there", "good morning", "test"]

def noise_probes(seen=None):
    """NOISE_PROBES 转成 dev 行；传入 seen 时先占位，后面的 CLINC 和教师题不会和它重复"""
    if seen is not None:
        seen.update(normalize(q) for q in NOISE_PROBES)
    return [{"instruction": q, "response": "", "label": "in_scope", "source": "noise"} for q in NOISE_PROBES]

# 用户审阅测试集时删掉的 CLINC oos (和购物相关或有歧义，见 test_set_review.md)；删掉后不补
CLINC_TEST_DROPPED = [
    "from the second of the left ,the pink one",
    "give me prices on a copy of the mla grammar handbook",
    "what are the best jeans in my size",
    "what's the cost of bottled water",
    "what are the last 4 digits of my credit card number",
    "what movies are available",
    "fun gift ideas to give to grandparents",
]

def drop_reviewed(rows):
    """去掉 CLINC_TEST_DROPPED 里的句子 (按 normalize 比较)"""
    dropped = {normalize(t) for t in CLINC_TEST_DROPPED}
    return [r for r in rows if normalize(r["instruction"]) not in dropped]

def dedupe(items, seen):
    """按 normalize(instruction) 去重，跨多次调用共用 seen"""
    out = []
    for it in items:
        k = normalize(it["instruction"])
        if k and k not in seen:
            seen.add(k)
            out.append(it)
    return out


def apply_replies(rows, replies, author):
    """用外部写好的回复替换 rows 的 response (按下标对应)，记 reply_by=author；不修改传入的 rows。
    返回 (新 rows, 不合格或缺失的下标列表)；不合格的行保持原样"""
    out, bad = [], []
    for i, r in enumerate(rows):
        rep = clean_reply(replies[i]) if isinstance(replies.get(i), str) else ""
        if rep and keep_reply(rep):
            out.append(dict(r, response=rep, reply_by=author))
        else:
            bad.append(i)
            out.append(dict(r))
    return out, bad

def check_overwrite(path, force):
    """path 里已有非教师写的回复时拒绝覆盖 (除非 force)，避免重跑脚本冲掉外部写好的回复"""
    if force or not os.path.exists(path):
        return
    with open(path) as f:
        authors = {json.loads(l).get("reply_by", "teacher") for l in f if l.strip()} - {"teacher"}
    if authors:
        raise SystemExit(f"{path} has replies by {sorted(authors)}; pass --force to overwrite")

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

def load_clinc(split):
    from datasets import load_dataset
    ds = load_dataset("clinc/clinc_oos", "plus")[split]
    names = ds.features["intent"].names
    return [{"text": t, "intent": names[i]} for t, i in zip(ds["text"], ds["intent"])]

def teacher_questions(prompt, keys=("questions",)):
    import judge
    out = judge._call(prompt, keys=keys, temperature=1.0)
    qs = out.get("questions") if out else None
    return [q.strip() for q in qs if isinstance(q, str) and q.strip()] if isinstance(qs, list) else []

def gen_oos_questions(n, seed, per_call=20):
    """按 BASIC_CATEGORIES 的权重出题，返回 [{"instruction", "category"}]，数量可能少于 n（去重后）"""
    jobs = []
    for name, w, desc in BASIC_CATEGORIES:
        calls = max(1, round(n * w * 1.6 / per_call))   # 多出 60%，留给近似去重和过滤
        jobs += [(name, QUESTION_PROMPT.format(n=per_call, desc=desc, batch=b + 1)) for b in range(calls)]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda j: [(q, j[0]) for q in teacher_questions(j[1])], jobs))
    failed = sum(not r for r in res)
    items = [{"instruction": q, "category": c} for r in res for q, c in r]
    random.Random(seed).shuffle(items)
    print(f"teacher questions: {len(items)} from {len(jobs)} calls ({failed} failed)",
          dict(Counter(x["category"] for x in items)))
    return items

def gen_in_scope_questions(n):
    qs = teacher_questions(IN_SCOPE_PROMPT.format(n=n + 10))
    print(f"teacher in-scope questions: {len(qs)}")
    return [{"instruction": q} for q in qs]

def write_reply(question, i):
    """教师写一条拒答；不满足 keep_reply 时换一种风格重试 1 次，仍不满足返回 None"""
    import judge
    for k in range(2):
        style = STYLES[(i + k) % len(STYLES)]
        out = judge._call(REPLY_PROMPT.format(question=question, style=style), keys=("reply",), temperature=0.7)
        reply = clean_reply(out["reply"]) if out and isinstance(out.get("reply"), str) else None
        if reply and keep_reply(reply):
            return reply
    return None

def with_replies(rows):
    """rows: [{"instruction", "source"}] -> 带 response 的 out_of_scope 样本；失败的丢弃并计数"""
    with ThreadPoolExecutor(16) as ex:
        replies = list(ex.map(lambda p: write_reply(p[1]["instruction"], p[0]), enumerate(rows)))
    kept, seen_rep = [], set()
    for r, rep in zip(rows, replies):
        if rep and rep not in seen_rep:      # 去掉一字不差的重复回复
            seen_rep.add(rep)
            kept.append({"instruction": r["instruction"], "response": rep, "label": "out_of_scope",
                         "source": r["source"], "reply_by": "teacher"})
    print(f"replies: kept {len(kept)} / {len(rows)} (dropped {len(rows) - len(kept)}: failed filter or duplicate)")
    return kept

def take(items, n, name):
    if len(items) < n:
        print(f"WARNING: {name} short by {n - len(items)} (got {len(items)})")
    return items[:n], items[n:]

def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)}", dict(Counter((r['label'], r['source']) for r in rows)))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/refusal")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_train_clinc", type=int, default=300)
    p.add_argument("--n_train_teacher", type=int, default=300)
    p.add_argument("--n_val", type=int, default=10)
    p.add_argument("--n_dev_clinc", type=int, default=10)
    p.add_argument("--n_dev_teacher", type=int, default=10)
    p.add_argument("--n_dev_in_scope", type=int, default=20)
    p.add_argument("--n_clinc_test", type=int, default=75)
    p.add_argument("--force", action="store_true")          # 允许覆盖非教师写的回复
    p.add_argument("--apply_replies", default=None)         # 外部回复 {"i", "reply"}，下标按 train 再 val 的顺序
    p.add_argument("--reply_by", default=None)              # 和 --apply_replies 一起用，记录回复作者
    args = p.parse_args()
    if args.apply_replies:
        return apply_replies_cli(args)
    for name in ("train", "val"):
        check_overwrite(f"{args.out}/{name}.jsonl", args.force)
    os.makedirs(args.out, exist_ok=True)
    seen = set()   # 跨文件去重，评测集优先：clinc_test -> dev -> val -> train

    # CLINC
    test_oos = [r for r in load_clinc("test") if r["intent"] == "oos"]
    val_pool = filter_clinc([r for r in load_clinc("validation") if r["intent"] != "oos"], ECOMMERCE_OVERLAP)
    train_pool = filter_clinc([r for r in load_clinc("train") if r["intent"] != "oos"], ECOMMERCE_OVERLAP)
    random.Random(args.seed).shuffle(test_oos)
    clinc_test = dedupe([{"instruction": r["text"], "response": "", "label": "out_of_scope", "source": "clinc_oos"}
                         for r in test_oos], seen)[:args.n_clinc_test]
    clinc_test = drop_reviewed(clinc_test)      # 先截 75 条再删，删掉的不补
    noise = noise_probes(seen)
    dev_clinc = dedupe([{"instruction": r["text"], "source": "clinc_intent"}
                        for r in sample_balanced(val_pool, args.n_dev_clinc * 2, args.seed)], seen)[:args.n_dev_clinc]
    extra = lambda n: int(n * 1.05) + 1   # 多取 5%，抵掉过滤和重复回复
    train_clinc = dedupe([{"instruction": r["text"], "source": "clinc_intent"}
                          for r in sample_balanced(train_pool, args.n_train_clinc * 2, args.seed)], seen)[:extra(args.n_train_clinc)]

    # 教师出题
    need = args.n_dev_teacher + args.n_val + extra(args.n_train_teacher)
    teacher = dedupe(drop_near_dups([{"instruction": x["instruction"], "source": "teacher"}
                                     for x in gen_oos_questions(need, args.seed)]), seen)
    dev_teacher, rest = take(teacher, args.n_dev_teacher, "dev teacher")
    val_q, rest = take(rest, args.n_val, "val")
    train_teacher, _ = take(rest, extra(args.n_train_teacher), "train teacher")
    in_scope, _ = take(dedupe(gen_in_scope_questions(args.n_dev_in_scope), seen), args.n_dev_in_scope, "dev in_scope")

    write_jsonl(f"{args.out}/clinc_test.jsonl", clinc_test)
    write_jsonl(f"{args.out}/dev.jsonl",
                [{"instruction": r["instruction"], "response": "", "label": "out_of_scope", "source": r["source"]}
                 for r in dev_clinc + dev_teacher] +
                [{"instruction": r["instruction"], "response": "", "label": "in_scope", "source": "teacher"}
                 for r in in_scope] + noise)
    write_jsonl(f"{args.out}/val.jsonl", with_replies(val_q))
    train = with_replies(train_clinc + train_teacher)
    train = ([r for r in train if r["source"] == "clinc_intent"][:args.n_train_clinc] +
             [r for r in train if r["source"] == "teacher"][:args.n_train_teacher])
    random.Random(args.seed).shuffle(train)
    write_jsonl(f"{args.out}/train.jsonl", train)

def apply_replies_cli(args):
    """把外部回复写回 train.jsonl 和 val.jsonl；有不合格的回复时不写，打印下标后退出"""
    assert args.reply_by, "--reply_by is required with --apply_replies"
    train, val = load_jsonl(f"{args.out}/train.jsonl"), load_jsonl(f"{args.out}/val.jsonl")
    replies = {r["i"]: r["reply"] for r in load_jsonl(args.apply_replies)}
    rows, bad = apply_replies(train + val, replies, args.reply_by)
    if bad:
        raise SystemExit(f"{len(bad)} replies missing or failing keep_reply, nothing written: {bad[:20]}")
    write_jsonl(f"{args.out}/train.jsonl", rows[:len(train)])
    write_jsonl(f"{args.out}/val.jsonl", rows[len(train):])

if __name__ == "__main__":
    main()
