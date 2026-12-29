"""Unit tests for math answer extraction and normalization."""

from jepa_distill.data import answers_match, extract_numerical_answer, format_prompt, subsample_examples


def test_extract_gsm8k_hash_format():
    text = "First 12 + 8 = 20.\nThen 20 * 3 = 60.\n#### 60"
    assert extract_numerical_answer(text) == "60"


def test_extract_commas_currency_and_decimals():
    assert extract_numerical_answer("Total cost is #### $1,250.00") == "1250"
    assert extract_numerical_answer("Therefore \\boxed{3.50}") == "3.5"
    assert extract_numerical_answer("The answer is 42.") == "42"
    assert extract_numerical_answer("So she has 19 apples left.") == "19"


def test_answers_match_numeric_tolerance():
    assert answers_match("42.0", "42")
    assert answers_match("1,000", "1000")
    assert answers_match("3/4", "0.75")
    assert not answers_match("41", "42")
    assert not answers_match(None, "42")


def test_subsample_examples_deterministic():
    items = list(range(100))
    s1 = subsample_examples(items, 0.25, seed=7)
    s2 = subsample_examples(items, 0.25, seed=7)
    assert len(s1) == 25
    assert s1 == s2


def test_format_prompt_uses_qwen3_chatml():
    p = format_prompt("What is 2 + 2?")
    assert p.startswith("<|im_start|>user\n")
    assert "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" in p
    assert "What is 2 + 2?" in p
