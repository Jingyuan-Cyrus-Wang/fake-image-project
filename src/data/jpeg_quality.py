"""Estimate the JPEG quality factor (1-100) of a file from its quantization tables.

Written from scratch for the EDA. Idea: libjpeg (IJG) builds its tables by scaling the
standard tables from Annex K of the JPEG spec with a quality-dependent factor:
    scale = 5000 / q        if q < 50
    scale = 200 - 2 q       otherwise
    table = clip(floor((T_std * scale + 50) / 100), 1, 255)
We rebuild the luminance + chrominance tables for every q in 1..100 and return the q whose
tables are closest (sum of absolute differences) to the file's tables. Encoders that do not use
scaled IJG tables (e.g. some cameras, Photoshop) get the closest IJG-equivalent quality; the
returned `error` tells how good the match is (0 = exact IJG table).
"""
import numpy as np

# Standard tables (JPEG spec Annex K.1 / K.2), natural row-major order, as returned by Pillow.
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.int64)
STD_CHROMA = np.array([
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99], dtype=np.int64)


def ijg_table(std: np.ndarray, q: int) -> np.ndarray:
    scale = 5000 // q if q < 50 else 200 - 2 * q
    return np.clip((std * scale + 50) // 100, 1, 255)


# Pre-compute tables for q = 1..100 once.
_QS = np.arange(1, 101)
_LUMA = np.stack([ijg_table(STD_LUMA, q) for q in _QS])
_CHROMA = np.stack([ijg_table(STD_CHROMA, q) for q in _QS])


def estimate_quality(quantization: dict):
    """quantization: Pillow's `Image.quantization` dict {table_id: 64 values}.

    Returns (quality, error). error = mean absolute difference per coefficient to the best IJG table.
    Returns (None, None) if there are no tables (not a JPEG).
    """
    if not quantization:
        return None, None
    luma = np.asarray(quantization[0], dtype=np.int64)
    err = np.abs(_LUMA - luma).sum(axis=1)
    n = 64
    if 1 in quantization:  # grayscale JPEGs have only one table
        chroma = np.asarray(quantization[1], dtype=np.int64)
        err = err + np.abs(_CHROMA - chroma).sum(axis=1)
        n = 128
    best = int(np.argmin(err))
    return int(_QS[best]), float(err[best] / n)
