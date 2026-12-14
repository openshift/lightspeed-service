"""Abstract class that is parent for all quota limiter implementations."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ols.src.quota.token_usage_history import TokenUsageHistory


class QuotaLimiter(ABC):
    """Abstract class that is parent for all quota limiter implementations."""

    @abstractmethod
    def available_quota(self, subject_id: str) -> int:
        """Retrieve available quota for given user."""

    @abstractmethod
    def revoke_quota(self) -> None:
        """Revoke quota for given user."""

    @abstractmethod
    def increase_quota(self) -> None:
        """Increase quota for given user."""

    @abstractmethod
    def ensure_available_quota(self, subject_id: str = "") -> None:
        """Ensure that there's avaiable quota left."""

    @abstractmethod
    def consume_tokens(
        self, input_tokens: int, output_tokens: int, subject_id: str = ""
    ) -> None:
        """Consume tokens by given user."""


def consume_tokens(
    quota_limiters: Optional[list[QuotaLimiter]],
    token_usage_history: Optional["TokenUsageHistory"],
    user_id: str,
    input_tokens: int,
    output_tokens: int,
    provider: str,
    model: str,
) -> None:
    """Consume tokens from cluster and/or user quotas."""
    # check if token usage history is configured
    if token_usage_history is not None:
        token_usage_history.consume_tokens(
            user_id, provider, model, input_tokens, output_tokens
        )

    # check if any quota limiter is configured
    if quota_limiters is not None:
        for quota_limiter in quota_limiters:
            quota_limiter.consume_tokens(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                subject_id=user_id,
            )
