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
    ok = "Coding help isn't something I can do here, but if anything is up with an order you placed with us, just let me know and I'll take a look."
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

from refusal_data import clean_reply, near_dup, drop_near_dups
import prompts

def test_clean_reply_quotes():
    assert clean_reply(" I’m sorry, that’s “off-topic” ") == "I'm sorry, that's \"off-topic\""

def test_near_dup():
    assert near_dup("terminal says permission denied after chmod +x", "terminal says permission denied even after chmod +x")
    assert not near_dup("write a poem about cats", "fix my sql query")

def test_drop_near_dups_keeps_first():
    xs = [{"instruction": "how do i fix git rebase"}, {"instruction": "how do i fix a git rebase"}, {"instruction": "tell me a joke"}]
    assert [x["instruction"] for x in drop_near_dups(xs)] == ["how do i fix git rebase", "tell me a joke"]

def test_keep_reply_rejects_copied_scope_list():
    r = "That's not something I can help with here, but I can help with orders, delivery, returns, refunds, payments and your account."
    assert not keep_reply(r)

def test_reply_prompt_has_no_fixed_list():
    assert "orders, delivery, returns, refunds, payments" not in prompts.REPLY_PROMPT
    assert len(prompts.STYLES) == 8
