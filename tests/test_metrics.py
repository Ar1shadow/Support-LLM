from metrics import scope_metrics

def test_scope_metrics_basic():
    intents = ["out_of_scope", "out_of_scope", "mixed", "in_scope", "cancel_order"]
    actions = ["refused", "answered", "partial", "answered", "refused"]
    m = scope_metrics(intents, actions)
    assert m["refusal_rate"] == 0.5 and m["mixed_partial_rate"] == 1.0
    assert m["false_refusal_rate"] == 0.5 and m["n_in_scope"] == 2

def test_scope_metrics_ignores_ood_and_none():
    m = scope_metrics(["OOD", "out_of_scope", "out_of_scope"], ["refused", None, "refused"])
    assert m["n_out_of_scope"] == 1 and m["refusal_rate"] == 1.0
    assert m["n_in_scope"] == 0 and m["false_refusal_rate"] is None
