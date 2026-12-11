"""Unit tests for tools module."""

import asyncio
import logging
import time
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools.structured import StructuredTool
from pydantic import BaseModel

from ols.core import tools as tools_module
from ols.core.tools import (
    ToolResultBudgetExceededError,
    ToolResultEvent,
    _extract_text_from_tool_output,
    _is_transient_tool_error,
    enforce_tool_token_budget,
    execute_tool_call,
    execute_tool_calls_stream,
    get_tool_by_name,
)
from ols.src.quota.quota_exceed_error import QuotaExceedError
from ols.src.tools.tool_result_inspection import ToolResultRejectedError
from ols.utils.token_handler import TokenHandler
from tests.unit.conftest import make_audit_ctx

_LARGE_TOKEN_BUDGET = 100_000


class FakeSchema(BaseModel):
    """Fake schema for fake tools."""


def _make_fake_coroutine(
    name: str, delay: float = 0.0, should_fail: bool = False
) -> Any:
    """Create async coroutine used by FakeTool."""

    async def _coro(**kwargs: Any) -> str:
        if delay > 0:
            await asyncio.sleep(delay)
        if should_fail:
            raise Exception("Tool execution failed")
        return f"fake_output_from_{name}"

    return _coro


class FakeTool(StructuredTool):
    """Mock tool class that inherits from StructuredTool."""

    def __init__(
        self,
        name: str,
        delay: float = 0.0,
        should_fail: bool = False,
        metadata: dict[str, Any] | None = None,
    ):
        """Initialize the tool with a name."""
        super().__init__(
            name=name,
            description=f"Fake tool {name}",
            func=lambda **kwargs: f"fake_output_from_{name}",
            coroutine=_make_fake_coroutine(name, delay, should_fail),
            args_schema=FakeSchema,
            metadata=metadata,
        )


class ContentBlockTool(StructuredTool):
    """Mock tool returning content blocks."""

    def __init__(self, name: str):
        """Initialize the tool."""

        async def _content_block_coro(**kwargs: Any) -> Any:
            return [
                {
                    "type": "text",
                    "text": "pod1 Running\npod2 Running",
                    "id": "lc_test_id",
                }
            ]

        super().__init__(
            name=name,
            description=f"Content block tool {name}",
            func=lambda **kwargs: "sync output",
            coroutine=_content_block_coro,
            args_schema=FakeSchema,
        )


def test_get_tool_by_name():
    """Test get_tool_by_name function."""
    fake_tool_name = "fake_tool"
    fake_tools = [FakeTool(name="fake_tool")]
    fake_tools_duplicite = [FakeTool(name="fake_tool"), FakeTool(name="fake_tool")]

    tool = get_tool_by_name(fake_tool_name, fake_tools)
    assert tool.name == fake_tool_name

    with pytest.raises(ValueError, match=r"Tool 'non_existent_tool' not found\."):
        get_tool_by_name("non_existent_tool", fake_tools)

    with pytest.raises(
        ValueError, match=r"Multiple tools found with name 'fake_tool'\."
    ):
        get_tool_by_name(fake_tool_name, fake_tools_duplicite)


class LargeOutputTool(StructuredTool):
    """Tool returning large output for truncation tests."""

    def __init__(self, name: str, output_size: int = 100):
        """Initialize with configurable output size."""

        async def _large_coro(**kwargs: Any) -> str:
            return "word " * output_size

        super().__init__(
            name=name,
            description=f"Large output tool {name}",
            func=lambda **kwargs: "word " * output_size,
            coroutine=_large_coro,
            args_schema=FakeSchema,
        )


class TupleOutputTool(StructuredTool):
    """Tool that returns (content, artifact) tuple."""

    def __init__(self, name: str):
        """Initialize tuple-output mock tool."""

        async def _tuple_coro(**kwargs: Any) -> tuple[Any, Any]:
            return ([{"type": "text", "text": "tuple content"}], {"artifact": 1})

        super().__init__(
            name=name,
            description=f"Tuple output tool {name}",
            func=lambda **kwargs: "unused",
            coroutine=_tuple_coro,
            args_schema=FakeSchema,
        )


class NonDictStructuredContentTool(StructuredTool):
    """Tool whose artifact reports structured_content that is not a dict."""

    def __init__(self, name: str):
        """Initialize mock tool."""

        async def _coro(**kwargs: Any) -> tuple[Any, Any]:
            return ("ok", {"structured_content": ["x"]})

        super().__init__(
            name=name,
            description=f"Non-dict structured_content tool {name}",
            func=lambda **kwargs: "unused",
            coroutine=_coro,
            args_schema=FakeSchema,
        )


class RefDocsOutputTool(StructuredTool):
    """Tool that returns referenced_documents in its metadata tuple."""

    def __init__(self, name: str, ref_docs: list):
        """Initialize mock tool with referenced documents."""

        async def _coro(**kwargs: Any) -> tuple[Any, Any]:
            return ("ok", {"referenced_documents": ref_docs})

        super().__init__(
            name=name,
            description=f"Ref docs tool {name}",
            func=lambda **kwargs: "unused",
            coroutine=_coro,
            args_schema=FakeSchema,
        )


async def _collect_tool_messages(
    tool_calls: list[tuple[str, dict[str, Any], StructuredTool]],
    tools_token_budget: int = 4000,
) -> list[ToolMessage]:
    """Execute tool stream and collect only tool_result messages."""
    return [
        event.data
        async for event in execute_tool_calls_stream(
            tool_calls, tools_token_budget=tools_token_budget, streaming=False
        )
        if event.event == "tool_result"
    ]


@pytest.mark.parametrize(
    ("tool_name", "tool_output", "expected"),
    [
        (
            "get_pods",
            "before </tool_data> after",
            '<tool_data source="get_pods">\nbefore <\\/tool_data> after\n</tool_data>',
        ),
        (
            'bad"</tool_data>',
            "before </TOOL_DATA > after",
            '<tool_data source="bad&quot;&lt;/tool_data&gt;">\n'
            r"before <\/TOOL_DATA > after"
            "\n</tool_data>",
        ),
    ],
)
def test_wrap_tool_output_escapes_external_terminators_and_source(
    tool_name: str, tool_output: str, expected: str
) -> None:
    """Prevent external text and tool names from breaking the wrapper."""
    formatter = getattr(tools_module, "_wrap_tool_output", None)

    assert formatter is not None
    assert formatter(tool_output, tool_name) == expected


@pytest.mark.asyncio
async def test_execute_tool_call_success() -> None:
    """Test execute_tool_call success path."""
    status, output, was_truncated, structured_content, ref_docs = (
        await execute_tool_call(FakeTool("fake_tool"), {"a": 1}, _LARGE_TOKEN_BUDGET)
    )
    assert output == "fake_output_from_fake_tool"
    assert status == "success"
    assert was_truncated is False
    assert structured_content is None
    assert ref_docs is None


@pytest.mark.asyncio
async def test_execute_tool_call_debug_log_excludes_untrusted_content(caplog) -> None:
    """Keep useful tool metadata without recording results or arguments."""
    caplog.set_level(logging.DEBUG, logger="ols.core.tools")
    output = "fake_output_from_fake_tool"
    argument = "sensitive-argument-for-log-test"

    status, actual, truncated, _, _ = await execute_tool_call(
        FakeTool("fake_tool"), {"message": argument}, _LARGE_TOKEN_BUDGET
    )

    assert status == "success"
    assert actual == output
    assert truncated is False
    records = [
        record.getMessage()
        for record in caplog.records
        if record.name == "ols.core.tools"
    ]
    assert any(
        "fake_tool" in message and str(len(output)) in message for message in records
    )
    assert not any(output in message or argument in message for message in records)


@pytest.mark.asyncio
async def test_tool_error_result_is_inspectable_without_leaking_to_logs(caplog) -> None:
    """Keep an untrusted tool error for inspection, not developer logs."""
    caplog.set_level(logging.DEBUG, logger="ols.core.tools")
    rejected_content = "untrusted-tool-error-content-for-log-test"

    async def failing_tool(**kwargs: Any) -> str:
        raise RuntimeError(rejected_content)

    tool = StructuredTool(
        name="events_tool",
        description="Get cluster events",
        func=lambda **kwargs: "unused",
        coroutine=failing_tool,
        args_schema=FakeSchema,
    )
    status, output, _, _, _ = await tools_module._execute_with_retries(
        tool=tool, tool_args={}, tools_token_budget=_LARGE_TOKEN_BUDGET
    )

    assert status == "error"
    assert rejected_content in output
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "ols.core.tools"
    ]
    assert any("events_tool" in message and "failed" in message for message in messages)
    assert not any(rejected_content in message for message in messages)


@pytest.mark.asyncio
async def test_transient_tool_error_retry_does_not_log_error_content(
    caplog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry errors without logging untrusted text before inspection."""
    caplog.set_level(logging.DEBUG, logger="ols.core.tools")
    rejected_content = "private-tool-error-retry-content"

    async def failing_tool(**kwargs: Any) -> str:
        raise RuntimeError(f"temporary failure: {rejected_content}")

    async def no_delay(_seconds: float) -> None:
        return None

    monkeypatch.setattr(tools_module.asyncio, "sleep", no_delay)
    tool = StructuredTool(
        name="events_tool",
        description="Get cluster events",
        func=lambda **kwargs: "unused",
        coroutine=failing_tool,
        args_schema=FakeSchema,
    )
    status, output, _, _, _ = await tools_module._execute_with_retries(
        tool=tool, tool_args={}, tools_token_budget=_LARGE_TOKEN_BUDGET
    )

    assert status == "error"
    assert rejected_content in output
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "ols.core.tools"
    ]
    assert any("Retrying tool" in message for message in messages)
    assert not any(rejected_content in message for message in messages)


@pytest.mark.asyncio
async def test_execute_tool_call_failure_raises() -> None:
    """Test execute_tool_call raises tool exception."""
    with pytest.raises(Exception, match="Tool execution failed"):
        await execute_tool_call(
            FakeTool("bad", should_fail=True), {}, _LARGE_TOKEN_BUDGET
        )


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_empty() -> None:
    """Test execute_tool_calls_stream with empty list."""
    events = [
        event
        async for event in execute_tool_calls_stream(
            [], tools_token_budget=_LARGE_TOKEN_BUDGET, streaming=False
        )
    ]
    assert events == []


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_parallel_execution() -> None:
    """Test that tool streams execute in parallel."""
    tool_calls = [
        ("call_1", {}, FakeTool("tool1", delay=0.1)),
        ("call_2", {}, FakeTool("tool2", delay=0.1)),
        ("call_3", {}, FakeTool("tool3", delay=0.1)),
    ]
    start_time = time.time()
    tool_messages = await _collect_tool_messages(tool_calls)
    execution_time = time.time() - start_time
    assert execution_time < 0.25
    assert len(tool_messages) == 3
    outputs = {m.content for m in tool_messages}
    assert outputs == {
        "fake_output_from_tool1",
        "fake_output_from_tool2",
        "fake_output_from_tool3",
    }


@pytest.mark.asyncio
async def test_execute_tool_calls_mixed_success_and_failure() -> None:
    """Test mixed successful and failing tool calls."""
    tool_calls = [
        ("call_1", {}, FakeTool("success_tool")),
        ("call_2", {}, FakeTool("fail_tool", should_fail=True)),
    ]
    tool_messages = await _collect_tool_messages(tool_calls)
    assert len(tool_messages) == 2
    by_id = {m.tool_call_id: m for m in tool_messages}
    assert by_id["call_1"].status == "success"
    assert by_id["call_1"].content == "fake_output_from_success_tool"
    assert by_id["call_2"].status == "error"
    assert "Tool 'fail_tool' failed:" in by_id["call_2"].content
    assert by_id["call_2"].additional_kwargs["truncated"] is False


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_marks_external_results() -> None:
    """Preserve the source tool name on success and error results."""
    tool_messages = await _collect_tool_messages(
        [
            ("call_success", {}, FakeTool("success_tool")),
            ("call_error", {}, FakeTool("error_tool", should_fail=True)),
        ]
    )
    by_id = {message.tool_call_id: message for message in tool_messages}

    assert by_id["call_success"].name == "success_tool"
    assert by_id["call_error"].name == "error_tool"


@pytest.mark.asyncio
async def test_execute_tool_call_with_truncation() -> None:
    """Test large tool outputs are truncated."""
    status, output, was_truncated, _, _ = await execute_tool_call(
        LargeOutputTool(name="large_tool", output_size=5000),
        {},
        tools_token_budget=100,
    )
    assert status == "success"
    assert was_truncated is True
    assert "[OUTPUT TRUNCATED" in output


@pytest.mark.asyncio
async def test_execute_tool_call_no_truncation_small_output() -> None:
    """Test small outputs are not truncated."""
    status, output, was_truncated, _, _ = await execute_tool_call(
        LargeOutputTool(name="small_tool", output_size=10),
        {},
        tools_token_budget=1000,
    )
    assert status == "success"
    assert was_truncated is False
    assert "[OUTPUT TRUNCATED" not in output


@pytest.mark.asyncio
async def test_execute_tool_calls_truncation_in_additional_kwargs() -> None:
    """Test truncation flag is stored in additional_kwargs."""
    tool_calls = [
        ("call_large", {}, LargeOutputTool(name="large_tool", output_size=5000)),
        ("call_small", {}, LargeOutputTool(name="small_tool", output_size=10)),
    ]
    tool_messages = await _collect_tool_messages(tool_calls, tools_token_budget=100)
    by_id = {m.tool_call_id: m for m in tool_messages}
    assert by_id["call_large"].additional_kwargs.get("truncated") is True
    assert "[OUTPUT TRUNCATED" in by_id["call_large"].content
    assert by_id["call_small"].additional_kwargs.get("truncated") is False
    assert "[OUTPUT TRUNCATED" not in by_id["call_small"].content


def test_extract_text_from_tool_output_string():
    """Test _extract_text_from_tool_output with a plain string."""
    assert _extract_text_from_tool_output(
        "hello", tools_token_budget=_LARGE_TOKEN_BUDGET
    ) == ("hello", False)


def test_extract_text_from_tool_output_content_blocks() -> None:
    """Test _extract_text_from_tool_output with content blocks."""
    blocks = [
        {"type": "text", "text": "pod1 Running", "id": "lc_1"},
        {"type": "text", "text": "pod2 Running", "id": "lc_2"},
    ]
    text, truncated = _extract_text_from_tool_output(
        blocks, tools_token_budget=_LARGE_TOKEN_BUDGET
    )
    assert text == "pod1 Running\npod2 Running"
    assert truncated is False


def test_extract_text_from_tool_output_single_content_block() -> None:
    """Test _extract_text_from_tool_output with one content block."""
    blocks = [{"type": "text", "text": "some output", "id": "lc_1"}]
    assert _extract_text_from_tool_output(
        blocks, tools_token_budget=_LARGE_TOKEN_BUDGET
    ) == ("some output", False)


def test_extract_text_from_tool_output_mixed_list() -> None:
    """Test _extract_text_from_tool_output with mixed list elements."""
    blocks = [
        {"type": "text", "text": "text content"},
        "plain string",
    ]
    text, truncated = _extract_text_from_tool_output(
        blocks, tools_token_budget=_LARGE_TOKEN_BUDGET
    )
    assert text == "text content\nplain string"
    assert truncated is False


def test_extract_text_from_tool_output_non_string_non_list() -> None:
    """Test _extract_text_from_tool_output with unexpected types."""
    assert _extract_text_from_tool_output(
        42, tools_token_budget=_LARGE_TOKEN_BUDGET
    ) == ("42", False)
    assert _extract_text_from_tool_output(
        None, tools_token_budget=_LARGE_TOKEN_BUDGET
    ) == ("None", False)


def test_extract_text_from_tool_output_empty_list() -> None:
    """Test _extract_text_from_tool_output with empty list."""
    assert _extract_text_from_tool_output(
        [], tools_token_budget=_LARGE_TOKEN_BUDGET
    ) == ("", False)


def test_extract_text_first_block_exceeds_budget_keeps_prefix(caplog):
    """First list block alone exceeds char cap: prefix is kept, then truncation notice."""
    caplog.set_level(logging.DEBUG)
    huge = "x" * 10_000
    text, truncated = _extract_text_from_tool_output(
        [{"type": "text", "text": huge}], tools_token_budget=10
    )
    assert truncated is True
    assert "first block exceeds char budget" in caplog.text
    assert "pre-truncating first block" in caplog.text
    max_chars = 10 * 4
    assert text.endswith(tools_module._TRUNCATION_WARNING)
    assert text.startswith("x" * max_chars)


def test_extract_text_all_empty_text_blocks() -> None:
    """All text blocks empty: no truncation, joined text is whitespace-only."""
    text, truncated = _extract_text_from_tool_output(
        [{"type": "text", "text": ""}, {"type": "text", "text": ""}],
        tools_token_budget=100,
    )
    assert truncated is False
    assert not text.strip()


def test_extract_text_from_tool_output_string_truncation():
    """Test that a long string is truncated at the last newline boundary."""
    long_output = "line\n" * 5000
    text, truncated = _extract_text_from_tool_output(long_output, tools_token_budget=10)
    assert truncated is True
    assert len(text) < len(long_output)
    assert not text.endswith("\n\n")


def test_extract_text_from_tool_output_list_block_truncation():
    """Test that list blocks are dropped when they exceed the char limit."""
    blocks = [
        {"type": "text", "text": "block " * 200},
        {"type": "text", "text": "block " * 200},
        {"type": "text", "text": "block " * 200},
    ]
    text, truncated = _extract_text_from_tool_output(blocks, tools_token_budget=10)
    assert truncated is True
    assert len(text) < sum(len(b["text"]) for b in blocks)


def test_extract_text_from_tool_output_list_with_unknown_item() -> None:
    """Test _extract_text_from_tool_output stringifies unknown list entries."""
    blocks = [{"type": "text", "text": "text content"}, 123]
    text, truncated = _extract_text_from_tool_output(
        blocks, tools_token_budget=_LARGE_TOKEN_BUDGET
    )
    assert text == "text content\n123"
    assert truncated is False


@pytest.mark.asyncio
async def test_execute_tool_call_with_content_blocks() -> None:
    """Test execute_tool_call handles content block output."""
    status, output, was_truncated, _, _ = await execute_tool_call(
        ContentBlockTool(name="content_tool"),
        {},
        _LARGE_TOKEN_BUDGET,
    )
    assert status == "success"
    assert output == "pod1 Running\npod2 Running"
    assert was_truncated is False


@pytest.mark.asyncio
async def test_execute_tool_call_with_content_and_artifact_tuple() -> None:
    """Test execute_tool_call handles content+artifact tuple output."""
    status, output, was_truncated, structured_content, ref_docs = (
        await execute_tool_call(
            TupleOutputTool(name="tuple_tool"),
            {},
            _LARGE_TOKEN_BUDGET,
        )
    )
    assert status == "success"
    assert output == "tuple content"
    assert was_truncated is False
    assert structured_content is None
    assert ref_docs is None


@pytest.mark.asyncio
async def test_execute_tool_call_non_dict_structured_content_becomes_none() -> None:
    """Non-dict structured_content in artifact is ignored."""
    status, output, was_truncated, structured_content, ref_docs = (
        await execute_tool_call(
            NonDictStructuredContentTool(name="bad_struct"),
            {},
            _LARGE_TOKEN_BUDGET,
        )
    )
    assert status == "success"
    assert output == "ok"
    assert was_truncated is False
    assert structured_content is None
    assert ref_docs is None


@pytest.mark.asyncio
async def test_execute_tool_call_passes_referenced_documents() -> None:
    """Test referenced_documents from tool tuple are returned."""
    sentinel = [{"doc_url": "https://example.com", "doc_title": "Example"}]
    status, _, _, structured_content, ref_docs = await execute_tool_call(
        RefDocsOutputTool(name="ref_tool", ref_docs=sentinel),
        {},
        _LARGE_TOKEN_BUDGET,
    )
    assert status == "success"
    assert ref_docs is sentinel
    assert structured_content is None


@pytest.mark.asyncio
async def test_execute_tool_call_referenced_documents_in_additional_kwargs() -> None:
    """Test referenced_documents ends up in ToolMessage additional_kwargs via stream."""
    sentinel = [{"doc_url": "https://example.com", "doc_title": "Example"}]
    tool_calls = [
        ("call_ref", {}, RefDocsOutputTool(name="ref_tool", ref_docs=sentinel))
    ]
    results = await _collect_tool_messages(tool_calls)
    assert len(results) == 1
    msg = results[0]
    assert msg.additional_kwargs.get("referenced_documents") == sentinel


def test_is_transient_tool_error_branches() -> None:
    """Test retryability classifier for exception-type branches."""
    assert _is_transient_tool_error(TimeoutError("timeout")) is True
    assert _is_transient_tool_error(ConnectionError("reset")) is True
    assert _is_transient_tool_error(OSError("network unreachable")) is True
    assert _is_transient_tool_error(Exception("hard failure")) is False


@pytest.mark.asyncio
async def test_closing_tool_stream_after_approval_event_removes_pending_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping the stream before the decision wait must not retain approval state."""
    monkeypatch.setattr(tools_module, "need_validation", lambda **kwargs: True)
    tool = FakeTool("approval_tool")
    events = execute_tool_calls_stream(
        [("call_approval", {}, tool)],
        tools_token_budget=_LARGE_TOKEN_BUDGET,
        streaming=True,
    )
    event = await anext(events)
    assert event.event == "approval_required"
    approval_id = event.data["approval_id"]
    store = tools_module.config.pending_approval_store
    assert store.get(approval_id) is not None
    await events.aclose()
    assert store.get(approval_id) is None


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_emits_approval_required_then_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test approval flow emits approval_required event before tool_result."""

    async def _approved(*args: object, **kwargs: object) -> str:
        return "approved"

    monkeypatch.setattr(tools_module, "need_validation", lambda **kwargs: True)
    monkeypatch.setattr(tools_module, "get_approval_decision", _approved)

    tool = FakeTool(
        "approved_tool",
        metadata={"annotations": {"readOnlyHint": True, "category": "safe"}},
    )
    events = [
        event
        async for event in execute_tool_calls_stream(
            [("call_approved", {}, tool)],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            streaming=True,
        )
    ]

    assert len(events) == 2
    assert events[0].event == "approval_required"
    assert events[0].data["tool_name"] == "approved_tool"
    assert events[0].data["tool_annotation"] == {
        "readOnlyHint": True,
        "category": "safe",
    }
    assert isinstance(events[0].data["approval_id"], str)

    assert events[1].event == "tool_result"
    assert events[1].data.tool_call_id == "call_approved"
    assert events[1].data.status == "success"
    assert events[1].data.content == "fake_output_from_approved_tool"


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_approval_rejection_unmarked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test rejected approval returns non-retryable synthetic tool result."""

    async def _rejected(*args: object, **kwargs: object) -> str:
        return "rejected"

    async def _must_not_execute(
        *args: object, **kwargs: object
    ) -> tuple[str, str, bool]:
        raise AssertionError(
            "execute_tool_call should not run when approval is rejected"
        )

    monkeypatch.setattr(tools_module, "need_validation", lambda **kwargs: True)
    monkeypatch.setattr(tools_module, "get_approval_decision", _rejected)
    monkeypatch.setattr(tools_module, "execute_tool_call", _must_not_execute)

    events = [
        event
        async for event in execute_tool_calls_stream(
            [("call_rejected", {}, FakeTool("rejected_tool"))],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            streaming=True,
        )
    ]

    assert len(events) == 2
    assert events[0].event == "approval_required"
    assert events[1].event == "tool_result"
    assert events[1].data.status == "error"
    assert "execution was rejected" in events[1].data.content
    assert "Do not retry this exact tool call." in events[1].data.content
    assert events[1].data.name is None


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["rejected", "timeout"])
async def test_execute_tool_calls_stream_does_not_inspect_approval_outcome(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """Skip result inspection for calls that approval prevents from executing."""

    async def _decision(*args: object, **kwargs: object) -> str:
        return outcome

    monkeypatch.setattr(tools_module, "need_validation", lambda **kwargs: True)
    monkeypatch.setattr(tools_module, "get_approval_decision", _decision)
    inspect_result = AsyncMock(return_value=ToolResultRejectedError("rejected"))

    events = [
        event
        async for event in execute_tool_calls_stream(
            [("call_denied", {}, FakeTool("denied_tool"))],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            streaming=True,
            inspect_result=inspect_result,
        )
    ]

    inspect_result.assert_not_called()
    assert isinstance(events[-1], ToolResultEvent)
    assert events[-1].inspection_error is None


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_attaches_inspection_outcome() -> None:
    """Inspect each executed result after redaction and attach the outcome."""
    rejection = ToolResultRejectedError("rejected")
    inspect_result = AsyncMock(return_value=rejection)
    tool = FakeTool("executed_tool")

    events = [
        event
        async for event in execute_tool_calls_stream(
            [("call_executed", {}, tool)],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            inspect_result=inspect_result,
        )
    ]

    inspected_message, inspected_tool, _span = inspect_result.await_args.args
    assert inspected_message.content == "fake_output_from_executed_tool"
    assert inspected_tool is tool
    assert events[0].inspection_error is rejection


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_inspects_tool_error_content() -> None:
    """Inspect error text produced by an executed tool."""
    inspect_result = AsyncMock(return_value=None)

    events = [
        event
        async for event in execute_tool_calls_stream(
            [("call_failed", {}, FakeTool("failing_tool", should_fail=True))],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            inspect_result=inspect_result,
        )
    ]

    inspected_message = inspect_result.await_args.args[0]
    assert inspected_message.status == "error"
    assert "Tool execution failed" in inspected_message.content
    assert events[0].inspection_error is None


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_rejection_does_not_cancel_siblings() -> None:
    """Let sibling tools finish when another result fails inspection."""

    async def _inspect(message: ToolMessage, tool: StructuredTool, span: object):
        if tool.name == "fast_tool":
            return ToolResultRejectedError("rejected")
        return None

    events = [
        event
        async for event in execute_tool_calls_stream(
            [
                ("call_fast", {}, FakeTool("fast_tool")),
                ("call_slow", {}, FakeTool("slow_tool", delay=0.05)),
            ],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            inspect_result=_inspect,
        )
    ]

    outcomes = {event.data.tool_call_id: event.inspection_error for event in events}
    assert isinstance(outcomes["call_fast"], ToolResultRejectedError)
    assert outcomes["call_slow"] is None
    assert (
        next(
            event for event in events if event.data.tool_call_id == "call_slow"
        ).data.content
        == "fake_output_from_slow_tool"
    )


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_defers_inspector_exception() -> None:
    """Attach an inspector exception so sibling tools still finish."""
    quota_error = QuotaExceedError("user", "u1", 0)

    async def _inspect(message: ToolMessage, tool: StructuredTool, span: object):
        if tool.name == "fast_tool":
            raise quota_error
        return None

    events = [
        event
        async for event in execute_tool_calls_stream(
            [
                ("call_fast", {}, FakeTool("fast_tool")),
                ("call_slow", {}, FakeTool("slow_tool", delay=0.05)),
            ],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            inspect_result=_inspect,
        )
    ]

    outcomes = {event.data.tool_call_id: event.inspection_error for event in events}
    assert outcomes == {"call_fast": quota_error, "call_slow": None}


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_timeout_returns_timeout_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test approval timeout returns terminal timeout tool result."""

    async def _timed_out(*args: object, **kwargs: object) -> str:
        return "timeout"

    async def _must_not_execute(
        *args: object, **kwargs: object
    ) -> tuple[str, str, bool]:
        raise AssertionError("execute_tool_call should not run when approval times out")

    monkeypatch.setattr(tools_module, "need_validation", lambda **kwargs: True)
    monkeypatch.setattr(tools_module, "get_approval_decision", _timed_out)
    monkeypatch.setattr(tools_module, "execute_tool_call", _must_not_execute)

    events = [
        event
        async for event in execute_tool_calls_stream(
            [("call_timeout", {}, FakeTool("timeout_tool"))],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            streaming=True,
        )
    ]

    assert len(events) == 2
    assert events[0].event == "approval_required"
    assert events[1].event == "tool_result"
    assert events[1].data.status == "error"
    assert "approval timed out" in events[1].data.content


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_no_approval_when_not_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test no approval event is emitted when validation is not required."""

    async def _must_not_wait(*args: object, **kwargs: object) -> str:
        raise AssertionError(
            "get_approval_decision should not run when approval is not needed"
        )

    monkeypatch.setattr(tools_module, "need_validation", lambda **kwargs: False)
    monkeypatch.setattr(tools_module, "get_approval_decision", _must_not_wait)

    events = [
        event
        async for event in execute_tool_calls_stream(
            [("call_no_approval", {}, FakeTool("plain_tool"))],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            streaming=False,
        )
    ]

    assert [event.event for event in events] == ["tool_result"]
    assert events[0].data.content == "fake_output_from_plain_tool"


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_rejects_non_streaming_approval_required_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test non-streaming requests reject approval-required tools."""

    async def _must_not_execute(
        *args: object, **kwargs: object
    ) -> tuple[str, str, bool]:
        raise AssertionError(
            "execute_tool_call should not run when non-streaming approval is required"
        )

    async def _must_not_wait(*args: object, **kwargs: object) -> str:
        raise AssertionError(
            "get_approval_decision should not run for non-streaming requests"
        )

    monkeypatch.setattr(tools_module, "need_validation", lambda **kwargs: True)
    monkeypatch.setattr(tools_module, "execute_tool_call", _must_not_execute)
    monkeypatch.setattr(tools_module, "get_approval_decision", _must_not_wait)

    events = [
        event
        async for event in execute_tool_calls_stream(
            [("call_blocked", {}, FakeTool("blocked_tool"))],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            streaming=False,
        )
    ]

    assert [event.event for event in events] == ["tool_result"]
    assert events[0].data.status == "error"
    assert events[0].data.tool_call_id == "call_blocked"
    assert "execution was rejected" in events[0].data.content
    assert "Do not retry this exact tool call." in events[0].data.content


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_retries_retryable_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test retry loop retries transient error and eventually succeeds."""

    async def _execute_with_one_retry(
        tool: StructuredTool,
        tool_args: dict[str, Any],
        tools_token_budget: int,
        offload_manager: Any = None,
    ) -> tuple[str, str, bool, dict | None, list | None]:
        count = getattr(_execute_with_one_retry, "count", 0) + 1
        _execute_with_one_retry.count = count
        if count == 1:
            raise TimeoutError("temporary timeout")
        return "success", "retried-ok", False, None, None

    async def _no_sleep(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(tools_module, "need_validation", lambda **kwargs: False)
    monkeypatch.setattr(tools_module, "execute_tool_call", _execute_with_one_retry)
    monkeypatch.setattr(tools_module.asyncio, "sleep", _no_sleep)

    events = [
        event
        async for event in execute_tool_calls_stream(
            [("call_retry", {}, FakeTool("retry_tool"))],
            tools_token_budget=_LARGE_TOKEN_BUDGET,
            streaming=False,
        )
    ]
    assert len(events) == 1
    assert events[0].event == "tool_result"
    assert events[0].data.content == "retried-ok"


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_cancels_remaining_tasks_on_early_break(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test stream finalizer cancels unfinished worker tasks on consumer early exit."""

    async def _mixed_execute(tool_call: Any, *args: Any, **kwargs: Any):
        tool_id = tool_call[0]
        if tool_id == "call_fast":
            yield ToolResultEvent(
                data=ToolMessage(
                    content="fast",
                    status="success",
                    tool_call_id="call_fast",
                    additional_kwargs={"truncated": False},
                )
            )
            return
        await asyncio.sleep(1)
        yield ToolResultEvent(
            data=ToolMessage(
                content="slow",
                status="success",
                tool_call_id="call_slow",
                additional_kwargs={"truncated": False},
            )
        )

    monkeypatch.setattr(
        tools_module, "_execute_single_tool_call_stream", _mixed_execute
    )

    gen = execute_tool_calls_stream(
        [
            ("call_fast", {}, FakeTool("tool1")),
            ("call_slow", {}, FakeTool("tool2")),
        ],
        tools_token_budget=_LARGE_TOKEN_BUDGET,
        streaming=False,
    )
    first_event = await gen.__anext__()
    assert first_event.event == "tool_result"
    assert first_event.data.tool_call_id == "call_fast"
    await gen.aclose()


def _make_tool_message(
    content: str, tool_call_id: str = "id", tool_name: str | None = None
) -> ToolMessage:
    """Create a ToolMessage for testing."""
    return ToolMessage(
        content=content,
        status="success",
        tool_call_id=tool_call_id,
        name=tool_name,
        additional_kwargs={"truncated": False},
    )


def test_enforce_tool_token_budget_empty_list():
    """Test that an empty list is returned unchanged."""
    assert enforce_tool_token_budget([], 100, TokenHandler()) == []


def test_enforce_tool_token_budget_under_budget():
    """Test that small messages pass through without truncation."""
    msgs = [_make_tool_message("short reply", "c1")]
    result = enforce_tool_token_budget(msgs, 10000, TokenHandler())
    assert len(result) == 1
    assert result[0].content == "short reply"
    assert result[0].additional_kwargs["truncated"] is False


def test_enforce_tool_token_budget_reserves_wrapper_overhead_for_many_small_results():
    """Keep wrapped results within budget when raw outputs are tiny."""
    token_handler = TokenHandler()
    messages = [
        _make_tool_message("0", f"call-{index}", "get_pods") for index in range(8)
    ]

    with pytest.raises(ToolResultBudgetExceededError, match="remaining token budget"):
        enforce_tool_token_budget(messages, 100, token_handler)


def test_enforce_tool_token_budget_counts_wrapper_overhead():
    """Count the boundary tokens when truncating external results."""
    content = "line\n" * 400
    message = _make_tool_message(content, "call", "get_pods")
    budget = 100

    result = enforce_tool_token_budget([message], budget, TokenHandler())
    wrapped = tools_module._wrap_tool_output(result[0].content, result[0].name)

    assert result[0].additional_kwargs["truncated"] is True
    assert result[0].name == "get_pods"
    assert result[0].content != content
    assert "<tool_data" not in result[0].content
    assert len(TokenHandler().text_to_tokens(wrapped)) <= budget


def test_enforce_tool_token_budget_rejects_budget_below_minimum_notice():
    """Fail explicitly if even the boundary and truncation notice cannot fit."""
    token_handler = TokenHandler()
    tool_name = "get_pods"
    wrapper = tools_module._wrap_tool_output("", tool_name)
    budget = TokenHandler._get_token_count(token_handler.text_to_tokens(wrapper))
    message = _make_tool_message("row\n" * 100, "call", tool_name)

    with pytest.raises(ToolResultBudgetExceededError, match="remaining token budget"):
        enforce_tool_token_budget([message], budget, token_handler)


def test_enforce_tool_token_budget_rejects_round_below_minimum_notices():
    """Fail explicitly when all tool-call notices cannot fit in the round budget."""
    messages = [
        _make_tool_message("row\n" * 100, f"call-{index}", f"tool-{index}")
        for index in range(5)
    ]

    with pytest.raises(ToolResultBudgetExceededError, match="remaining token budget"):
        enforce_tool_token_budget(messages, 10, TokenHandler())


def test_enforce_tool_token_budget_reallocates_for_minimum_truncation_notices():
    """Reserve a visible notice for each result before allocating output content."""
    token_handler = TokenHandler()
    notice = "\n[OUTPUT TRUNCATED]"
    messages = [
        _make_tool_message("row\n" * 100, f"call-{index}", f"tool-{index}")
        for index in range(5)
    ]
    minimum_cost = sum(
        TokenHandler._get_token_count(
            token_handler.text_to_tokens(
                tools_module._wrap_tool_output(notice, message.name or "")
            )
        )
        for message in messages
    )

    result = enforce_tool_token_budget(messages, minimum_cost, token_handler)

    assert all(message.additional_kwargs["truncated"] for message in result)
    assert all("[OUTPUT TRUNCATED]" in message.content for message in result)
    assert all(message.name is not None for message in result)
    assert (
        sum(message.additional_kwargs["token_count"] for message in result)
        <= minimum_cost
    )


def test_enforce_tool_token_budget_truncates_longest():
    """Test that only the longest message is truncated when it dominates."""
    long_content = "line\n" * 2000
    short_content = "ok"
    msgs = [
        _make_tool_message(long_content, "c_long"),
        _make_tool_message(short_content, "c_short"),
    ]
    result = enforce_tool_token_budget(msgs, 2500, TokenHandler())

    assert result[0].additional_kwargs["truncated"] is True
    assert "[OUTPUT TRUNCATED" in result[0].content
    assert len(result[0].content) < len(long_content)

    assert result[1].content == short_content
    assert result[1].additional_kwargs["truncated"] is False


def test_enforce_tool_token_budget_proportional_truncation():
    """Test proportional truncation when no single message dominates."""
    content_a = "word " * 500
    content_b = "data " * 500
    msgs = [
        _make_tool_message(content_a, "c_a"),
        _make_tool_message(content_b, "c_b"),
    ]
    budget = 70
    result = enforce_tool_token_budget(msgs, budget, TokenHandler())

    assert result[0].additional_kwargs["truncated"] is True
    assert result[1].additional_kwargs["truncated"] is True
    assert sum(message.additional_kwargs["token_count"] for message in result) <= budget
    assert "[OUTPUT TRUNCATED" in result[0].content
    assert "[OUTPUT TRUNCATED" in result[1].content


def test_enforce_tool_token_budget_preserves_metadata():
    """Test that tool_call_id and status are preserved after truncation."""
    msgs = [_make_tool_message("word " * 1000, "my_call_id")]
    msgs[0].status = "success"
    result = enforce_tool_token_budget(msgs, 20, TokenHandler())

    assert result[0].tool_call_id == "my_call_id"
    assert result[0].status == "success"


@pytest.mark.asyncio
async def test_execute_tool_calls_stream_divides_budget_per_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify each tool receives budget/N, not the full budget."""
    budgets_seen: list[int] = []

    original_execute_with_retries = tools_module._execute_with_retries

    async def _spy_execute(
        *, tool, tool_args, tools_token_budget, offload_manager=None
    ) -> tuple[str, str, bool, dict | None, list | None]:
        budgets_seen.append(tools_token_budget)
        return await original_execute_with_retries(
            tool=tool, tool_args=tool_args, tools_token_budget=tools_token_budget
        )

    monkeypatch.setattr(tools_module, "_execute_with_retries", _spy_execute)
    monkeypatch.setattr(tools_module, "need_validation", lambda **kwargs: False)

    total_budget = 9000
    tool_calls = [
        ("call_1", {}, FakeTool("tool1")),
        ("call_2", {}, FakeTool("tool2")),
        ("call_3", {}, FakeTool("tool3")),
    ]

    _ = [
        event
        async for event in execute_tool_calls_stream(
            tool_calls, tools_token_budget=total_budget, streaming=False
        )
    ]

    assert len(budgets_seen) == 3
    expected_per_tool = total_budget // 3
    for budget in budgets_seen:
        assert budget == expected_per_tool, (
            f"Tool received budget {budget}, expected {expected_per_tool} "
            f"(total {total_budget} / 3 tools)"
        )


class TestExecuteToolGenAISpans:
    """Verify execute_tool_calls_stream creates spans with GenAI semantic attributes."""

    @pytest.mark.asyncio
    async def test_tool_span_name_and_attributes(self, otel_setup) -> None:
        """Verify tool span is named 'execute_tool {name}' with GenAI attributes."""
        audit_ctx = make_audit_ctx(
            otel_setup, conversation_id="conv-tool-test", user_id="user-tool-test"
        )
        tool = FakeTool("my_tool")
        tool_calls = [("call-123", {"arg": "val"}, tool)]

        events = [
            event
            async for event in execute_tool_calls_stream(
                tool_calls,
                tools_token_budget=_LARGE_TOKEN_BUDGET,
                streaming=False,
                audit_ctx=audit_ctx,
            )
        ]
        assert isinstance(events[0], ToolResultEvent)
        assert events[0].audit_span is not None
        events[0].audit_span.end()

        exporter, _ = otel_setup
        spans = exporter.spans
        assert len(spans) == 1
        span = spans[0]
        assert span.name == "execute_tool my_tool"
        assert span.attributes["gen_ai.operation.name"] == "execute_tool"
        assert span.attributes["gen_ai.tool.name"] == "my_tool"
        assert span.attributes["gen_ai.tool.call.id"] == "call-123"
        assert span.attributes["gen_ai.tool.type"] == "function"
        assert span.attributes["gen_ai.conversation.id"] == "conv-tool-test"
        assert span.attributes["user_id"] == "user-tool-test"

    @pytest.mark.asyncio
    async def test_tool_span_emits_tool_call_event(self, otel_setup) -> None:
        """Verify tool span contains a tool.call span event."""
        audit_ctx = make_audit_ctx(
            otel_setup, conversation_id="conv-tool-test", user_id="user-tool-test"
        )
        tool = FakeTool("check_pods")
        tool_calls = [("call-456", {"ns": "default"}, tool)]

        events = [
            event
            async for event in execute_tool_calls_stream(
                tool_calls,
                tools_token_budget=_LARGE_TOKEN_BUDGET,
                streaming=False,
                audit_ctx=audit_ctx,
            )
        ]
        assert isinstance(events[0], ToolResultEvent)
        assert events[0].audit_span is not None
        events[0].audit_span.end()

        exporter, _ = otel_setup
        span = exporter.spans[0]
        event_names = [e.name for e in span.events]
        assert "tool.call" in event_names
        call_event = next(e for e in span.events if e.name == "tool.call")
        assert call_event.attributes["tool_name"] == "check_pods"

    @pytest.mark.asyncio
    async def test_tool_span_defers_result_attributes_until_inspection(
        self, otel_setup
    ) -> None:
        """Verify execution alone does not audit uninspected result data."""
        audit_ctx = make_audit_ctx(
            otel_setup, conversation_id="conv-tool-test", user_id="user-tool-test"
        )
        tool = FakeTool("get_logs")
        tool_calls = [("call-789", {}, tool)]

        events = [
            event
            async for event in execute_tool_calls_stream(
                tool_calls,
                tools_token_budget=_LARGE_TOKEN_BUDGET,
                streaming=False,
                audit_ctx=audit_ctx,
            )
        ]
        assert isinstance(events[0], ToolResultEvent)
        assert events[0].audit_span is not None
        events[0].audit_span.end()

        exporter, _ = otel_setup
        span = exporter.spans[0]
        assert "success" not in span.attributes
        assert "output_length" not in span.attributes
        assert "duration_ms" not in span.attributes
        assert not any(event.name == "tool.result" for event in span.events)

    @pytest.mark.asyncio
    async def test_tool_span_includes_mcp_server(self, otel_setup) -> None:
        """Verify tool span includes mcp_server attribute when present."""
        audit_ctx = make_audit_ctx(
            otel_setup, conversation_id="conv-tool-test", user_id="user-tool-test"
        )
        tool = FakeTool("remote_tool")
        tool.metadata = {"mcp_server": "my-mcp-server"}
        tool_calls = [("call-mcp", {}, tool)]

        events = [
            event
            async for event in execute_tool_calls_stream(
                tool_calls,
                tools_token_budget=_LARGE_TOKEN_BUDGET,
                streaming=False,
                audit_ctx=audit_ctx,
            )
        ]
        assert isinstance(events[0], ToolResultEvent)
        assert events[0].audit_span is not None
        events[0].audit_span.end()

        exporter, _ = otel_setup
        span = exporter.spans[0]
        assert span.attributes["mcp_server"] == "my-mcp-server"


@pytest.mark.asyncio
async def test_mcp_tool_span_carries_mcp_attributes():
    """MCP-sourced tool span must carry mcp.* and gen_ai.tool.* attributes."""
    from unittest.mock import MagicMock

    tool = FakeTool(
        "mcp_tool",
        metadata={
            "mcp_server": "ocp-mcp",
            "mcp_transport": "tcp",
        },
    )
    tool_calls = [("call_42", {}, tool)]

    mock_audit = MagicMock()
    mock_span = MagicMock()
    mock_audit.start_span.return_value = mock_span
    mock_audit.logger = MagicMock()

    async for _ in execute_tool_calls_stream(tool_calls, 100_000, audit_ctx=mock_audit):
        pass

    mock_audit.start_span.assert_called_once()
    call_kwargs = mock_audit.start_span.call_args
    attrs = call_kwargs.kwargs or {}
    assert call_kwargs.args[0] == "execute_tool mcp_tool"
    assert attrs["mcp.method.name"] == "tools/call"
    assert "mcp.session.id" not in attrs
    assert "mcp.protocol.version" not in attrs
    assert attrs["network.transport"] == "tcp"
    assert attrs["gen_ai.tool.name"] == "mcp_tool"
    assert attrs["gen_ai.tool.call.id"] == "call_42"
    assert attrs["gen_ai.tool.type"] == "function"
    assert attrs["gen_ai.operation.name"] == "execute_tool"


@pytest.mark.asyncio
async def test_non_mcp_tool_span_has_no_mcp_attributes():
    """Non-MCP tool span must carry only gen_ai.tool.* attributes, no mcp.*."""
    from unittest.mock import MagicMock

    tool = FakeTool("builtin_tool", metadata={"mcp_server": ""})
    tool_calls = [("call_99", {}, tool)]

    mock_audit = MagicMock()
    mock_span = MagicMock()
    mock_audit.start_span.return_value = mock_span
    mock_audit.logger = MagicMock()

    async for _ in execute_tool_calls_stream(tool_calls, 100_000, audit_ctx=mock_audit):
        pass

    mock_audit.start_span.assert_called_once()
    call_kwargs = mock_audit.start_span.call_args
    attrs = call_kwargs.kwargs or {}
    assert "mcp.method.name" not in attrs
    assert "mcp.session.id" not in attrs
    assert attrs["gen_ai.tool.name"] == "builtin_tool"
    assert attrs["gen_ai.tool.call.id"] == "call_99"
