from prompts import SYSTEM_PROMPT, SCOPED_SYSTEM_PROMPT, SCOPE_NOTE, with_system

def test_system_prompt_unchanged():
    assert SYSTEM_PROMPT.startswith("You are the customer support assistant of an online store. ")
    assert SYSTEM_PROMPT.endswith("instead of inventing it. Be polite and concise.")

def test_scoped_prompt():
    assert SCOPED_SYSTEM_PROMPT.startswith(SYSTEM_PROMPT) and len(SCOPE_NOTE) <= 400

def test_with_system_does_not_mutate():
    msgs = [{"role": "system", "content": "old"}, {"role": "user", "content": "hi"}]
    out = with_system(msgs, "new")
    assert out[0]["content"] == "new" and msgs[0]["content"] == "old" and out[1] == msgs[1]

def test_judge_reexports_prompts():
    import os
    os.environ.setdefault("JUDGE_API_KEY", "x"); os.environ.setdefault("JUDGE_MODEL", "x")
    import judge, prompts
    assert prompts.POINTWISE is judge.POINTWISE and prompts.PAIRWISE is judge.PAIRWISE
