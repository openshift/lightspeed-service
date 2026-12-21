"""Persist replacement conversation history returned by Base."""

import logging
import time

from langchain_core.messages import AIMessage, HumanMessage

from ols import config
from ols.app.models.models import CacheEntry

logger = logging.getLogger(__name__)


def _rewrite_cache(
    user_id: str,
    conversation_id: str,
    skip_user_id_check: bool,
    entries: list[CacheEntry],
    context: str,
) -> list[CacheEntry]:
    """Replace conversation cache and return next history state.

    Args:
        user_id: User ID for cache operations.
        conversation_id: Conversation ID for cache operations.
        skip_user_id_check: Whether to bypass user ID validation.
        entries: Full list of entries to persist as replacement history.
        context: Human-readable context label for error logs.

    Returns:
        Persisted entries on success, or an empty list on cache update failure.
    """
    rewrite_start = time.perf_counter()
    try:
        # Replace in two phases: clear previous history first...
        config.conversation_cache.delete(user_id, conversation_id, skip_user_id_check)
        # ...then append the replacement history in order.
        for entry in entries:
            config.conversation_cache.insert_or_append(
                user_id,
                conversation_id,
                entry,
                skip_user_id_check,
            )
        return entries
    except Exception as e:
        logger.error("Failed to update cache with %s: %s", context, e)
        # Signal failure to the caller; the caller decides the fallback policy.
        return []
    finally:
        rewrite_duration_ms = (time.perf_counter() - rewrite_start) * 1000
        logger.info(
            "Cache rewrite (%s) finished in %.2f ms for %d entries",
            context,
            rewrite_duration_ms,
            len(entries),
        )


def persist_compacted_history(
    *,
    user_id: str,
    conversation_id: str,
    skip_user_id_check: bool,
    history: list[tuple[str, str]],
) -> None:
    """Replace the cached prior turns with the history actually used by Base."""
    _rewrite_cache(
        user_id=user_id,
        conversation_id=conversation_id,
        skip_user_id_check=skip_user_id_check,
        entries=[
            CacheEntry(
                query=HumanMessage(content=query), response=AIMessage(content=response)
            )
            for query, response in history
        ],
        context="Base-compacted history",
    )
