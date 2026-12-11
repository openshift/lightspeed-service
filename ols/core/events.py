"""Events emitted by OLS execution before transport serialization."""

from dataclasses import field
from enum import StrEnum
from typing import Any

from pydantic.dataclasses import dataclass


class StreamChunkType(StrEnum):
    """Supported streamed chunk types for query responses."""

    TEXT = "text"
    TOOL_CALL = "tool_call"
    APPROVAL_REQUIRED = "approval_required"
    TOOL_RESULT = "tool_result"
    SKILL_SELECTED = "skill_selected"
    HISTORY_COMPRESSION_START = "history_compression_start"
    HISTORY_COMPRESSION_END = "history_compression_end"
    END = "end"
    REASONING = "reasoning"


@dataclass
class StreamedChunk:
    """Represents a chunk of streamed data from the LLM.

    Attributes:
        type: The type of chunk (text, tool_call, tool_result, history events, or end)
        text: The text content of the chunk (for text chunks)
        data: Additional data associated with the chunk (for non-text chunks)
    """

    type: StreamChunkType
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)
