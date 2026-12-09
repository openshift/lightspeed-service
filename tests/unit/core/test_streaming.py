"""Tests for processing streamed model output."""

from ols.core.streaming import normalize_stream_content, skip_special_chunk


def test_skip_special_chunk_granite_tool_call_sequence():
    """Test skip_special_chunk filters granite tool-call preamble tokens."""
    granite_model = "granite-3.1-8b"
    expected = ["", "<", "tool", "_", "call", ">"]
    for counter, text in enumerate(expected):
        assert skip_special_chunk(
            text, counter, granite_model, final_round=False
        ), f"Expected chunk {counter} ('{text}') to be skipped for granite"

    assert not skip_special_chunk("hello", 0, granite_model, final_round=False)
    assert not skip_special_chunk("<", 0, granite_model, final_round=False)
    assert not skip_special_chunk("", 0, granite_model, final_round=True)


def test_skip_special_chunk_non_granite_never_skips():
    """Test skip_special_chunk always returns False for non-granite models."""
    assert not skip_special_chunk("", 0, "gpt-4o", final_round=False)
    assert not skip_special_chunk("<", 1, "gpt-4o", final_round=False)


def test_normalize_list_content_preserves_text_and_reasoning_order():
    """Only nonempty text and reasoning summaries are returned in block order."""
    content = [
        {"type": "text", "text": "hello"},
        {"type": "reasoning", "summary": [{"text": "step 1"}, {"text": "step 2"}]},
        "not-a-dict",
        {"type": "unknown"},
        {"type": "text", "text": ""},
        {"type": "reasoning", "summary": [{"text": ""}, "not-a-dict-part"]},
        {"type": "text", "text": "world"},
    ]
    assert normalize_stream_content(
        content, chunk_counter=10, model_name="gpt-4o", final_round=False
    ) == [
        ("text", "hello"),
        ("reasoning", "step 1"),
        ("reasoning", "step 2"),
        ("text", "world"),
    ]
