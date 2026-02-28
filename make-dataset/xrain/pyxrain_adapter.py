"""PyXRAIN decoding adapter.

Provides a helper to decode a single gzip-ed member inside a tar using the
third-party PyXRAIN composite class (16-bit + block compression aware).

If PyXRAIN is unavailable (not in PYTHONPATH / container), functions return None.
"""
from __future__ import annotations
import gzip, tempfile, os
from pathlib import Path
from typing import Optional

try:  # pragma: no cover - runtime environment dependent
    from PyXRAIN import composite  # type: ignore
except Exception:  # pragma: no cover
    composite = None  # type: ignore


def decode_raw_bytes(raw: bytes) -> Optional["composite"]:  # type: ignore
    """Decode already decompressed XRAIN frame bytes via PyXRAIN.

    Writes a temporary file because PyXRAIN expects a file path.
    Returns composite instance or None on failure / missing library.
    """
    if composite is None:
        return None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.bin') as tf:
            tf.write(raw)
            tmp_path = tf.name
        rad = composite(tmp_path, False)
        return rad
    except Exception:
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def decode_gz_bytes(gz_bytes: bytes) -> Optional[tuple]:
    """Decode a gzip-compressed frame.

    Returns (rain_array_float32, meta_dict) or None.
    meta_dict currently includes: {'obs_time': str | None}
    """
    try:
        raw = gzip.decompress(gz_bytes)
    except Exception:
        return None
    comp_obj = decode_raw_bytes(raw)
    if comp_obj is None:
        return None
    try:
        rain = comp_obj.comp  # float array mm/h (NaN included)
    except Exception:
        return None
    meta = {}
    try:
        meta['obs_time'] = comp_obj.header.get('obs_time')  # type: ignore[attr-defined]
    except Exception:
        meta['obs_time'] = None
    return rain, meta
