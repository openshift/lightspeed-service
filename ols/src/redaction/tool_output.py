"""Sanitize bounded tool outputs and their structured projections."""

import logging
from collections import Counter
from dataclasses import fields, is_dataclass, replace
from typing import Any

from pydantic import BaseModel

from ols.src.redaction.engine import CompiledRuleSet, Redactor

logger = logging.getLogger(__name__)


class _MetadataRedactor:
    """Sanitize supported metadata values within a shared character/node budget."""

    def __init__(self, rules: CompiledRuleSet, budget: int) -> None:
        self.rules = rules
        self.remaining = budget
        self.counts: Counter[str] = Counter()

    def _charge(self, amount: int) -> None:
        self.remaining -= amount
        if self.remaining < 0:
            raise ValueError("tool metadata exceeds redaction budget")

    def _string(self, value: str) -> str:
        self._charge(len(value))
        result = Redactor.redact(value, self.rules)
        self.counts.update(result.counts)
        return result.text

    def _mapping(self, value: dict) -> dict:
        sanitized = {}
        for key, child in value.items():
            safe_key = self.visit(key)
            if safe_key in sanitized:
                raise ValueError("redaction produced duplicate mapping keys")
            sanitized[safe_key] = self.visit(child)
        return sanitized

    def visit(self, value: Any) -> Any:
        """Return a sanitized copy, rejecting unsupported or oversized values."""
        self._charge(1)
        sanitized: Any
        if value is None or isinstance(value, (bool, int, float)):
            sanitized = value
        elif isinstance(value, str):
            sanitized = self._string(value)
        elif isinstance(value, dict):
            sanitized = self._mapping(value)
        elif isinstance(value, list):
            sanitized = [self.visit(child) for child in value]
        elif isinstance(value, tuple):
            sanitized = tuple(self.visit(child) for child in value)
        elif isinstance(value, BaseModel):
            sanitized = self._mapping(value.model_dump())
        elif is_dataclass(value) and not isinstance(value, type):
            sanitized = replace(
                value,
                **{
                    field.name: self.visit(getattr(value, field.name))
                    for field in fields(value)
                },
            )
        else:
            raise ValueError("unsupported tool metadata type")
        return sanitized


def _redact_metadata(visitor: _MetadataRedactor, value: Any, label: str) -> Any:
    """Return sanitized metadata, or None when it cannot be sanitized or bounded."""
    if value is None:
        return None
    counts_before = Counter(visitor.counts)
    remaining_before = visitor.remaining
    try:
        return visitor.visit(value)
    except Exception:
        visitor.counts = counts_before
        visitor.remaining = remaining_before
        logger.warning(
            "Omitting tool-result %s after redaction failure", label, exc_info=True
        )
        return None


def redact_tool_output(
    content: str,
    structured_content: dict | None,
    referenced_documents: list | None,
    rules: CompiledRuleSet,
    max_metadata_chars: int,
) -> tuple[str, dict | None, list | None, dict[str, Any]]:
    """Redact bounded output and metadata, summing engine replacement counts.

    Content redaction failures propagate so callers can fail closed. Metadata is
    optional: values that cannot be sanitized or fit the budget are omitted.
    """
    result = Redactor.redact(content, rules)
    visitor = _MetadataRedactor(rules, max_metadata_chars)
    structured = _redact_metadata(visitor, structured_content, "structured_content")
    references = _redact_metadata(visitor, referenced_documents, "referenced_documents")
    counts = Counter(result.counts) + visitor.counts
    metadata: dict[str, Any] = {}
    if counts:
        metadata = {
            "redacted": True,
            "redacted_count": sum(counts.values()),
            "redaction_counts": dict(counts),
        }
    return result.text, structured, references, metadata
