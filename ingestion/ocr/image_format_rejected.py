"""Per-image decoding and unsupported-format classification."""

class ImageFormatRejected(ValueError):
    """A specific image cannot be decoded or is explicitly rejected by the parser."""
