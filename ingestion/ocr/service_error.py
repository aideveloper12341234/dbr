"""Managed OCR service and result-contract failure."""

class OCRServiceError(RuntimeError):
    """A service or result-contract failure, not an unreadable image."""
