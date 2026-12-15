import os
os.environ.setdefault("JUDGE_API_KEY", "x"); os.environ.setdefault("JUDGE_MODEL", "x")
from refusal_data import normalize, filter_clinc, ECOMMERCE_OVERLAP, sample_balanced, keep_reply, dedupe

def test_overlap_intents_dropped():
    rows = [{"text": "where is my order", "intent": "order_status"},
            {"text": "my card got declined", "intent": "card_declined"},
            {"text": "tell me a joke", "intent": "tell_joke"}]
    assert [r["intent"] for r in filter_clinc(rows, ECOMMERCE_OVERLAP)] == ["tell_joke"]
    assert {"order", "order_status", "pay_bill", "card_declined", "account_blocked", "transactions"} <= ECOMMERCE_OVERLAP

def test_sample_balanced_spreads_intents():
    rows = [{"text": f"a{i}", "intent": "a"} for i in range(10)] + [{"text": f"b{i}", "intent": "b"} for i in range(10)]
    got = sample_balanced(rows, 6, seed=0)
    assert len(got) == 6 and sum(r["intent"] == "a" for r in got) == 3
    assert got == sample_balanced(rows, 6, seed=0)

def test_keep_reply():
    ok = "Sorry, I can only help with questions about your orders, deliveries, returns, refunds or account. Is there anything like that I can help with today?"
    assert keep_reply(ok)
    assert not keep_reply("No.")
    assert not keep_reply(ok + " Call us at +1 555 123 4567.")

def test_dedupe_across_sets():
    seen = set()
    a = dedupe([{"instruction": "Write a poem"}, {"instruction": "write  a POEM"}], seen)
    b = dedupe([{"instruction": "write a poem"}, {"instruction": "fix my python"}], seen)
    assert len(a) == 1 and [x["instruction"] for x in b] == ["fix my python"]

def test_normalize():
    assert normalize("  Write  a\tPOEM ") == "write a poem"
