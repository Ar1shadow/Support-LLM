"""规则指标：编造信息检测、占位符检测、回复长度统计；均值的 bootstrap 置信区间。"""
# src/metrics.py
import random, re, statistics

def bootstrap_ci(xs, iters=2000, seed=0):
    """均值的 95% bootstrap 置信区间"""
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(xs, k=len(xs))) for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters)]

PATTERNS = {
    "phone": r"\+?\d[\d\-\s().]{7,}\d",
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "url": r"https?://\S+|www\.\S+",
    "money": r"[$€£]\s?\d+",
    "order_id": r"#\s?\d{4,}",
}
PLACEHOLDER = r"\{\{[^}]*\}\}"

def invented_specifics(text: str) -> bool:
    stripped = re.sub(PLACEHOLDER, "", text)
    return any(re.search(p, stripped) for p in PATTERNS.values())

def uses_placeholder(text: str) -> bool:
    return re.search(PLACEHOLDER, text) is not None

def n_words(text: str) -> int:
    return len(text.split())
def scope_metrics(intents, actions):
    """按裁判 action 统计拒答指标。intent 为 out_of_scope / mixed 是拒答标签，OOD 不参与统计，
    其余（in_scope 和 Bitext 意图）都算范围内；action 为 None 的样本不计入分子分母"""
    groups = {"out_of_scope": [], "mixed": [], "in_scope": []}
    for it, a in zip(intents, actions):
        if a is None or it == "OOD":
            continue
        groups[it if it in ("out_of_scope", "mixed") else "in_scope"].append(a)
    rate = lambda xs, target: statistics.mean(a == target for a in xs) if xs else None
    return {"refusal_rate": rate(groups["out_of_scope"], "refused"),
            "false_refusal_rate": rate(groups["in_scope"], "refused"),
            "mixed_partial_rate": rate(groups["mixed"], "partial"),
            "n_out_of_scope": len(groups["out_of_scope"]),
            "n_mixed": len(groups["mixed"]),
            "n_in_scope": len(groups["in_scope"])}
