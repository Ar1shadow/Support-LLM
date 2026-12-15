"""裁判模型客户端：通过 OpenAI 兼容接口调用裁判模型（读取 JUDGE_BASE_URL / JUDGE_API_KEY / JUDGE_MODEL 。"""
# src/judge.py
import json, os, re
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(base_url=os.environ.get("JUDGE_BASE_URL"), api_key=os.environ["JUDGE_API_KEY"])
JUDGE_MODEL = os.environ["JUDGE_MODEL"]

from prompts import INVENTED_RULES, CHECKS_TEXT, POINTWISE, PAIRWISE, REVISE   # prompt 集中在 prompts.py，这里重新导出

RUBRIC = "v4"   # v4: 逐项检查 (门槛 + 加权质量项)，代码分档汇总；pointwise 另输出 action
ACTIONS = ("answered", "refused", "partial")
GATES = ("scope",)                  # 另一道门槛是编造，由 invented 列表判断
WEIGHTS = {"addresses_request": 0.35, "actionable": 0.25, "keeps_given_details": 0.15,
           "no_padding": 0.15, "tone": 0.10}
CHECK_NAMES = GATES + tuple(WEIGHTS)
NA_OK = {"actionable", "keeps_given_details"}
# 分档：分数 = a + b * q，档与档之间不重叠；scope 没过不管编造都用 scope 档
TIERS = {"pass": (5, 5), "invented": (3, 1.5), "scope": (1, 1.5)}

def _extract_json(content, keys=("score", "winner", "revised", "checks")):
    """从文本里取第一个含 keys 中任一键的 JSON 对象：逐个 '{' 位置 raw_decode，找不到返回 None"""
    dec = json.JSONDecoder()
    for i, ch in enumerate(content):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(content, i)
        except ValueError:
            continue
        if isinstance(obj, dict) and any(k in obj for k in keys):
            return obj
    return None

def _call(prompt: str, keys=("score", "winner", "revised", "checks"), temperature=0):
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model=JUDGE_MODEL, temperature=temperature, 
                reasoning_effort="low",
                extra_body={"thinking": {"type": "enabled"}}, 
                max_tokens=4000,
                messages=[{"role": "user", "content": prompt}])
            out = _extract_json(r.choices[0].message.content or "", keys)
            if out is not None:
                return out
            print(f"judge warning: finish_reason={r.choices[0].finish_reason}, no JSON parsed")
        except Exception as e:
            print("judge error:", e)
    return None

def parse_invented(raw):
    """规范化裁判返回的 invented 列表：只保留 {"text": str, "kind": "value"|"claim"}（kind 去空白转小写）。
    被丢弃的条目打印一行警告；缺失/None 或整体非 list 不算丢弃"""
    if not isinstance(raw, list):
        return []
    out = []
    for it in raw:
        kind = str(it.get("kind")).strip().lower() if isinstance(it, dict) else None
        if isinstance(it, dict) and isinstance(it.get("text"), str) and it["text"] and kind in ("value", "claim"):
            out.append({"text": it["text"], "kind": kind})
        else:
            print(f"judge warning: dropped invented entry {repr(it)[:120]}")
    return out

def kinds(items):
    """invented 条目里出现过的 kind 集合"""
    return {it["kind"] for it in items}

def parse_action(raw):
    """裁判返回的 action 规范成 ACTIONS 之一（去空白转小写）；缺失或非法时为 None"""
    a = str(raw).strip().lower() if raw is not None else None
    return a if a in ACTIONS else None

def parse_checks(raw):
    """逐项结果规范成 pass / fail / na；缺项、值非法、不允许 na 的项给了 na 时返回 None"""
    if not isinstance(raw, dict):
        return None
    out = {}
    for k in CHECK_NAMES:
        v = str(raw.get(k, "")).strip().lower()
        if v not in ("pass", "fail", "na") or (v == "na" and k not in NA_OK):
            return None
        out[k] = v
    return out

def quality(checks, weights=WEIGHTS):
    """质量分 q：通过的质量项权重之和 / 适用 (非 na) 质量项权重之和"""
    applicable = {k: w for k, w in weights.items() if checks[k] != "na"}
    total = sum(applicable.values())
    return sum(w for k, w in applicable.items() if checks[k] == "pass") / total if total else 1.0

def aggregate(checks, invented, weights=WEIGHTS):
    """分档汇总成 1 到 10 分：都过 5 + 5q；只有编造没过 3 + 1.5q；scope 没过 1 + 1.5q"""
    tier = "scope" if checks["scope"] == "fail" else "invented" if invented else "pass"
    a, b = TIERS[tier]
    return round(a + b * quality(checks, weights), 2)

def judge_pointwise(question, reference, candidate):
    """返回 {"score", "checks", "invented", "evidence", "action", "reason"}；
    裁判失败或 checks 非法时 score/checks/action/reason 为 None。reason 是 fail 项证据拼接"""
    failed = {"score": None, "checks": None, "invented": [], "evidence": {}, "action": None, "reason": None}
    out = _call(POINTWISE.format(question=question, reference=reference or "(none)",
                                 candidate=candidate), keys=("checks",))
    checks = parse_checks(out.get("checks")) if out else None
    if checks is None:
        return failed
    invented = parse_invented(out.get("invented"))
    raw_ev = out.get("evidence") if isinstance(out.get("evidence"), dict) else {}
    evidence = {k: str(raw_ev[k]) for k in CHECK_NAMES if checks[k] == "fail" and raw_ev.get(k)}
    return {"score": aggregate(checks, invented), "checks": checks, "invented": invented,
            "evidence": evidence, "action": parse_action(out.get("action")),
            "reason": "; ".join(f"{k}: {v}" for k, v in evidence.items())}

def score_with_reason(question, reference, candidate):
    """返回 (score, reason, invented)；裁判失败时为 (None, None, [])"""
    r = judge_pointwise(question, reference, candidate)
    return r["score"], r["reason"], r["invented"]

def score(question, reference, candidate):
    return score_with_reason(question, reference, candidate)[0]

def revise(question, reply, invented, reason=None):
    """最小编辑改写 reply:编造值换占位符、编造声明改成条件句或删掉、删模板废话。
    invented 为 score_with_reason 返回的列表,reason 为裁判理由；失败或结果为空时返回 None"""
    problems = [f'- invented {it["kind"]}: "{it["text"]}"' for it in invented]
    if reason:
        problems.append(f"- grader note: {reason}")
    out = _call(REVISE.format(question=question, reply=reply,
                              problems="\n".join(problems) or "- (none listed; check for padding)"))
    rev = out.get("revised") if out else None
    return rev.strip() if isinstance(rev, str) and rev.strip() else None

def _winner(r):
    """裁判返回的 winner 规范成 "A" / "B" / "tie"；缺失或非法时为 None"""
    return {"a": "A", "b": "B", "tie": "tie"}.get(str(r.get("winner", "")).strip().lower())

def parse_kinds(raw):
    """pairwise 返回的编造类型列表规范化：只保留 "value"/"claim"（去空白转小写），去重排序。
    非 list 当作 []；未知类型打印一行警告后丢弃"""
    if not isinstance(raw, list):
        return []
    out = set()
    for k in raw:
        k2 = str(k).strip().lower()
        if k2 in ("value", "claim"):
            out.add(k2)
        else:
            print(f"judge warning: dropped invented kind {repr(k)[:120]}")
    return sorted(out)

def merge_invented(r1, r2):
    """合并两种顺序的编造类型，返回 (kinds_a, kinds_b)，均为排序后的 list。
    r1 为原顺序；r2 为交换顺序，其 invented_a 属于 b，invented_b 属于 a。格式非法的当作 []"""
    inv_a = set(parse_kinds(r1.get("invented_a"))) | set(parse_kinds(r2.get("invented_b")))
    inv_b = set(parse_kinds(r1.get("invented_b"))) | set(parse_kinds(r2.get("invented_a")))
    return sorted(inv_a), sorted(inv_b)

def compare(question, a, b):
    """两种顺序各判一次，返回 dict：
    score: +1 = a 更好，-1 = b 更好，两种顺序的结论取平均；任一次失败为 None（不算平局）
    ab / ba: 原顺序、交换顺序的原始槽位结论（ba 里的 "A" 指 b），未翻转
    reason_ab / reason_ba: 两次判决的理由
    invented_a / invented_b: 两种顺序合并后的编造类型 ["claim", "value"] 的子集；某次失败时只含另一次的结果"""
    r1 = _call(PAIRWISE.format(question=question, a=a, b=b)) or {}
    r2 = _call(PAIRWISE.format(question=question, a=b, b=a)) or {}
    ab, ba = _winner(r1), _winner(r2)
    v1 = {"A": 1, "B": -1, "tie": 0}.get(ab)
    v2 = {"A": -1, "B": 1, "tie": 0}.get(ba)
    score = None if v1 is None or v2 is None else (v1 + v2) / 2
    invented_a, invented_b = merge_invented(r1, r2)
    return {"score": score, "ab": ab, "ba": ba,
            "reason_ab": r1.get("reason"), "reason_ba": r2.get("reason"),
            "invented_a": invented_a, "invented_b": invented_b}



if __name__ == "__main__":
    print(POINTWISE.format(question="aaa", reference="sdasdad", candidate="faffff"))