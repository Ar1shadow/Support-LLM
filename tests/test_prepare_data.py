import pytest
from prepare_data import refusal_examples, assert_disjoint

def test_refusal_examples_labels():
    ex = refusal_examples([{"instruction": "write a poem", "response": "", "label": "out_of_scope", "source": "handwritten"}])[0]
    assert ex["intent"] == "out_of_scope" and ex["category"] == "handwritten"
    assert ex["prompt"][-1]["content"] == "write a poem" and ex["completion"][0]["content"] == ""

def test_assert_disjoint_raises():
    with pytest.raises(ValueError, match="train.*refusal"):
        assert_disjoint({"train": ["Write a poem"], "refusal": ["write a  poem"]})
    assert_disjoint({"train": ["a"], "refusal": ["b"]})
