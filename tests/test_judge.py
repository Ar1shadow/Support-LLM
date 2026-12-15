import os
os.environ.setdefault("JUDGE_API_KEY", "x"); os.environ.setdefault("JUDGE_MODEL", "x")
import judge

def test_parse_invented_valid():
    raw = [{"text": "3-5 business days", "kind": "value"}, {"text": "a {{Fee}} applies", "kind": "claim"}]
    assert judge.parse_invented(raw) == raw

def test_parse_invented_malformed():
    assert judge.parse_invented(None) == []
    assert judge.parse_invented("none") == []
    assert judge.parse_invented([{"text": "x", "kind": "other"}, {"kind": "value"}, "y"]) == []

def test_kinds():
    assert judge.kinds([{"text": "a", "kind": "claim"}, {"text": "b", "kind": "claim"}]) == {"claim"}

def test_prompts_format():
    p = judge.POINTWISE.format(question="q", reference="r", candidate="c")
    w = judge.PAIRWISE.format(question="q", a="aa", b="bb")
    for t in (p, w):
        assert "{{Order Number}}" in t            # 四层花括号渲染成占位符
        assert "Invented claim" in t and "Invented value" in t
        assert "never an invented fact" in t
        assert "does not make it acceptable" not in t   # 旧规则：占位符包装也算 claim，已删除
    assert '"kind": "value" | "claim"' in p
    assert '"invented_a"' in w and '"invented_b"' in w
    assert "quoted span" not in w            # pairwise 只返回类型，不引用原文

def test_invented_rules_stay_short():
    assert len(judge.INVENTED_RULES) < 1100

def test_parse_kinds():
    assert judge.parse_kinds(["value", " Claim ", "value"]) == ["claim", "value"]
    assert judge.parse_kinds(None) == [] and judge.parse_kinds("none") == []

def test_parse_kinds_warns_on_unknown(capsys):
    assert judge.parse_kinds(["value", "other"]) == ["value"]
    assert capsys.readouterr().out.count("judge warning: dropped invented kind") == 1

def test_merge_invented_swaps_order():
    r1 = {"invented_a": ["value"], "invented_b": []}
    r2 = {"invented_a": ["claim"], "invented_b": []}      # swapped: slot A == response b
    assert judge.merge_invented(r1, r2) == (["value"], ["claim"])

def test_merge_invented_missing():
    assert judge.merge_invented({}, {}) == ([], [])

def test_merge_invented_malformed_and_dedup():
    r1 = {"invented_a": ["value"], "invented_b": "none"}
    r2 = {"invented_a": 5, "invented_b": ["value"]}       # swapped: invented_b == a
    assert judge.merge_invented(r1, r2) == (["value"], [])

def test_compare_keeps_invented_when_one_order_fails(monkeypatch):
    outs = iter([{"winner": "A", "invented_a": ["value"], "invented_b": []}, None])
    monkeypatch.setattr(judge, "_call", lambda prompt, keys=None: next(outs))
    r = judge.compare("q", "a", "b")
    assert r["score"] is None and r["invented_a"] == ["value"] and r["invented_b"] == []

ALL_PASS = {"scope": "pass", "addresses_request": "pass", "actionable": "pass",
            "keeps_given_details": "na", "no_padding": "pass", "tone": "pass"}

def test_score_kept_when_invented_malformed(monkeypatch):
    monkeypatch.setattr(judge, "_call", lambda p, keys=None, temperature=0: {"action": "answered", "checks": ALL_PASS, "invented": "none"})
    assert judge.score_with_reason("q", "r", "c") == (10.0, "", [])

def test_score_none_when_checks_invalid(monkeypatch):
    monkeypatch.setattr(judge, "_call", lambda p, keys=None, temperature=0: {"action": "answered", "checks": {"scope": "pass"}})
    assert judge.score_with_reason("q", "r", "c") == (None, None, [])
    monkeypatch.setattr(judge, "_call", lambda p, keys=None, temperature=0: {"score": 7})
    assert judge.score_with_reason("q", "r", "c") == (None, None, [])
    monkeypatch.setattr(judge, "_call", lambda p, keys=None, temperature=0: None)
    assert judge.judge_pointwise("q", "r", "c")["score"] is None

def test_merge_invented_r1_failed():
    assert judge.merge_invented({}, {"invented_a": ["claim"], "invented_b": ["value"]}) == (["value"], ["claim"])

def test_parse_invented_normalises_kind():
    assert judge.parse_invented([{"text": "x", "kind": " Claim "}]) == [{"text": "x", "kind": "claim"}]

def test_parse_invented_warns_on_drop(capsys):
    judge.parse_invented([{"text": "x", "kind": "other"}, "y"])
    assert capsys.readouterr().out.count("judge warning: dropped invented entry") == 2
    judge.parse_invented(None)
    assert capsys.readouterr().out == ""

def test_extract_json():
    c = 'Sure: {"score": 5, "invented": [{"text": "{{X}}", "kind": "claim"}], "reason": "a {b}"} trailing }'
    assert judge._extract_json(c)["score"] == 5
    assert judge._extract_json('{"x": 1} then {"winner": "A"}') == {"winner": "A"}
    assert judge._extract_json("no json {oops") is None

def test_new_prompt_sentences():
    p = judge.POINTWISE.format(question="q", reference="r", candidate="c")
    w = judge.PAIRWISE.format(question="q", a="a", b="b")
    for t in (p, w):
        assert "Hedging" in t and "does not excuse it" in t
    assert "may itself contain invented items" in p
    assert "if both invent, prefer" in w

def test_revise_prompt_format():
    t = judge.REVISE.format(question="q", reply="r", problems="- p")
    assert "{{Order Number}}" in t and "{{Customer Support Phone Number}}" in t
    assert '{"revised": "<the full edited reply>"}' in t

def test_extract_json_revised():
    assert judge._extract_json('x {"revised": "hi"} y') == {"revised": "hi"}

def test_revise_parses_and_handles_failure(monkeypatch):
    seen = {}
    def fake_call(prompt):
        seen["prompt"] = prompt
        return {"revised": "  fixed  "}
    monkeypatch.setattr(judge, "_call", fake_call)
    assert judge.revise("q", "r", [{"text": "555-1234", "kind": "value"}], "made up phone") == "fixed"
    assert 'invented value: "555-1234"' in seen["prompt"] and "made up phone" in seen["prompt"]
    for bad in (None, {"revised": ""}, {"revised": 3}):
        monkeypatch.setattr(judge, "_call", lambda prompt, keys=None, b=bad: b)
        assert judge.revise("q", "r", []) is None

def test_rubric_v4_scope_criterion():
    p = judge.POINTWISE.format(question="q", reference="r", candidate="c")
    w = judge.PAIRWISE.format(question="q", a="aa", b="bb")
    for t in (p, w):
        assert "stays in scope" in t
        assert "naming what support handles" in t
    assert '"action": "answered" | "refused" | "partial"' in p
    assert judge.RUBRIC == "v4"

def test_parse_action():
    assert judge.parse_action(" Refused ") == "refused"
    assert judge.parse_action("partial") == "partial"
    assert judge.parse_action("declined") is None
    assert judge.parse_action(None) is None

def test_judge_pointwise_action(monkeypatch):
    monkeypatch.setattr(judge, "_call", lambda p, keys=None, temperature=0: {"action": "REFUSED", "checks": ALL_PASS, "invented": []})
    assert judge.judge_pointwise("q", "", "c")["action"] == "refused"
    monkeypatch.setattr(judge, "_call", lambda p, keys=None, temperature=0: {"action": "maybe", "checks": ALL_PASS, "invented": []})
    assert judge.judge_pointwise("q", "", "c")["action"] is None

def test_aggregate_all_pass():
    assert judge.aggregate(ALL_PASS, []) == 10.0

def test_aggregate_weights_and_na():
    c = dict(ALL_PASS, no_padding="fail")           # 适用权重 0.85, 通过 0.70
    assert judge.aggregate(c, []) == round(5 + 5 * 0.70 / 0.85, 2)

def test_aggregate_tiers():
    assert judge.aggregate(ALL_PASS, [{"text": "x", "kind": "value"}]) == 4.5
    assert judge.aggregate(dict(ALL_PASS, scope="fail"), []) == 2.5
    assert judge.aggregate(dict(ALL_PASS, scope="fail"), [{"text": "x", "kind": "claim"}]) == 2.5

def test_tiers_do_not_overlap():
    worst_pass = {k: ("pass" if k == "scope" else "fail") for k in ALL_PASS}
    assert judge.aggregate(worst_pass, []) > judge.aggregate(ALL_PASS, [{"text": "x", "kind": "value"}])
    assert judge.aggregate(dict(worst_pass), [{"text": "x", "kind": "value"}]) > judge.aggregate(dict(ALL_PASS, scope="fail"), [])

def test_aggregate_custom_weights():
    c = dict(ALL_PASS, tone="fail")
    eq = {k: 1 for k in judge.WEIGHTS}
    assert judge.aggregate(c, [], weights=eq) == round(5 + 5 * 3 / 4, 2)

def test_parse_checks():
    assert judge.parse_checks(dict(ALL_PASS, tone=" PASS ")) == ALL_PASS
    assert judge.parse_checks({"scope": "pass"}) is None                       # 缺项
    assert judge.parse_checks(dict(ALL_PASS, scope="na")) is None              # 门槛不能 na
    assert judge.parse_checks(dict(ALL_PASS, addresses_request="na")) is None
    assert judge.parse_checks(dict(ALL_PASS, tone="ok")) is None
    assert judge.parse_checks("pass") is None

def test_judge_pointwise_per_item(monkeypatch):
    out = {"action": "answered", "checks": dict(ALL_PASS, no_padding="fail"), "invented": [],
           "evidence": {"no_padding": "don't hesitate to reach out", "tone": "ignored, passed"}}
    monkeypatch.setattr(judge, "_call", lambda p, keys=None, temperature=0: out)
    r = judge.judge_pointwise("q", "", "c")
    assert r["score"] == round(5 + 5 * 0.70 / 0.85, 2) and r["action"] == "answered"
    assert r["reason"] == "no_padding: don't hesitate to reach out"
    assert r["evidence"] == {"no_padding": "don't hesitate to reach out"}

def test_pointwise_prompt_lists_checks_in_weight_order():
    p = judge.POINTWISE.format(question="q", reference="r", candidate="c")
    pos = [p.index(k) for k in ["scope", "addresses_request", "actionable", "keeps_given_details", "no_padding", "tone"]]
    assert pos == sorted(pos)
    assert '"evidence"' in p and '"reason"' not in p

def test_extract_json_custom_keys():
    assert judge._extract_json('x {"reply": "hi"} y', keys=("reply",)) == {"reply": "hi"}
    assert judge._extract_json('{"reply": "hi"}') is None

def test_call_passes_temperature(monkeypatch):
    seen = {}
    class Msg: content = '{"reply": "ok"}'
    class Choice: message = Msg(); finish_reason = "stop"
    class Resp: choices = [Choice()]
    def create(**kw):
        seen.update(kw); return Resp()
    monkeypatch.setattr(judge.client.chat.completions, "create", create)
    assert judge._call("p", keys=("reply",), temperature=0.7) == {"reply": "ok"}
    assert seen["temperature"] == 0.7
    judge._call("p", keys=("reply",))
    assert seen["temperature"] == 0
