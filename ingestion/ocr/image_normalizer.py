"""Bounded raster decoding and PNG normalization."""
from __future__ import annotations

import math
import warnings
from io import BytesIO

from ingestion.ocr.image_format_rejected import ImageFormatRejected


class ImageNormalizer:
    @staticmethod
    def normalize(blob: bytes) -> bytes:
        """Validate raster bytes and encode a bounded, white-backed RGB PNG."""
        from PIL import Image, ImageOps, UnidentifiedImageError

        if not blob:
            raise ImageFormatRejected("empty image bytes")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(blob)) as image:
                    if image.format in {"WMF", "EMF", "EPS", "PDF"}:
                        raise ImageFormatRejected("vector image requires a supported renderer")
                    w, h = image.size
                    if min(w, h) <= 0 or w * h > 50_000_000:
                        raise ImageFormatRejected("image dimensions outside decode limit")
                    if getattr(image, "n_frames", 1) != 1:
                        raise ImageFormatRejected("multi-frame image requires manual review")
                    image.load()
                    image = ImageOps.exif_transpose(image)
                    scale = min(1, 8192 / max(image.size), math.sqrt(16_000_000 / (image.width * image.height)))
                    if scale < 1:
                        image.thumbnail(
                            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                            Image.Resampling.LANCZOS,
                        )
                    rgba = image.convert("RGBA")
                    rgb = Image.new("RGB", rgba.size, "white")
                    rgb.paste(rgba, mask=rgba.getchannel("A"))
                    out = BytesIO()
                    rgb.save(out, "PNG")
                    return out.getvalue()
        except ImageFormatRejected:
            raise
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
                Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ImageFormatRejected(f"invalid or unsupported image: {type(exc).__name__}") from exc
