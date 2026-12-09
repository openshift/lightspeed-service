"""Helpers for processing streamed model output."""

import logging
from typing import Literal

from langchain_core.messages.ai import AIMessageChunk

from ols import constants


def skip_special_chunk(
    chunk_text: str,
    chunk_counter: int,
    model_name: str,
    final_round: bool,
) -> bool:
    """Handle special chunk."""
    # Handle granite tool call identifier chunks.
    # This is a workaround as until these chunks are recieved, it is
    # difficult to associate these with tool call (with langchain).
    # We can implement more sophisticated solution but may not be worth doing.
    if constants.ModelFamily.GRANITE in model_name and not final_round:
        return (
            (chunk_counter == 0 and chunk_text == "")
            or (chunk_counter == 1 and chunk_text == "<")
            or (chunk_counter == 2 and chunk_text == "tool")
            or (chunk_counter == 3 and chunk_text == "_")
            or (chunk_counter == 4 and chunk_text == "call")
            or (chunk_counter == 5 and chunk_text == ">")
        )
    return False


def tool_calls_from_tool_calls_chunks(
    tool_calls_chunks: list[AIMessageChunk],
) -> list[dict[str, object]]:
    """Extract complete tool calls from a series of tool call chunks.

    The LLM streams tool calls in partial chunks that need to be combined to form
    complete tool call objects.

    Args:
        tool_calls_chunks: List of AIMessageChunk objects containing partial tool calls

    Returns:
        List of complete tool call dictionaries
    """
    # there is a langchain magic to put these messages together to create
    # a final list of tool calls with full args - concat messages.
    response = AIMessageChunk(content="")
    for chunk in tool_calls_chunks:
        response += chunk  # type: ignore [assignment]
    return response.tool_calls


def normalize_stream_content(
    content: object, *, chunk_counter: int, model_name: str, final_round: bool
) -> list[tuple[Literal["text", "reasoning"], str]]:
    """Normalize provider content without constructing service stream chunks."""
    logger = logging.getLogger(__name__)
    result: list[tuple[Literal["text", "reasoning"], str]] = []
    if isinstance(content, str):
        if content and not skip_special_chunk(
            content, chunk_counter, model_name, final_round
        ):
            result.append(("text", content))
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            match block.get("type"):
                case "text":
                    text = block.get("text", "")
                    if text and not skip_special_chunk(
                        text, chunk_counter, model_name, final_round
                    ):
                        result.append(("text", text))
                case "reasoning":
                    result.extend(_reasoning_parts(block.get("summary", [])))
                case _:
                    logger.debug(
                        "Ignoring content block with unknown type: %s",
                        block.get("type"),
                    )
    else:
        logger.debug(
            "Ignoring chunk with unexpected content type: %s", type(content).__name__
        )
    return result


def _reasoning_parts(summary: list[object]) -> list[tuple[Literal["reasoning"], str]]:
    return [
        ("reasoning", text)
        for part in summary
        if isinstance(part, dict) and (text := part.get("text", ""))
    ]
