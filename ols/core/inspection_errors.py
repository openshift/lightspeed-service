"""Shared tool-result inspection failures."""


class ToolResultInspectionError(Exception):
    """Classifier failed after all allowed attempts."""


class ToolResultRejectedError(ToolResultInspectionError):
    """Classifier identified a malicious tool-result chunk."""

    def __init__(self, message: str, category: str | None = None) -> None:
        """Store the controlled malicious category without result content."""
        super().__init__(message)
        self.category = category
