"""Check the JPEG quality estimator against files saved by Pillow (libjpeg) at known qualities."""
import io

import numpy as np
from PIL import Image

from src.data.jpeg_quality import estimate_quality


def test_recovers_pillow_quality():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
    for q in [10, 30, 50, 75, 90, 95, 96, 100]:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        est, err = estimate_quality(Image.open(io.BytesIO(buf.getvalue())).quantization)
        assert est == q and err == 0, (q, est, err)


def test_png_has_no_quality():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "PNG")
    assert estimate_quality(getattr(Image.open(io.BytesIO(buf.getvalue())), "quantization", None)) == (None, None)
