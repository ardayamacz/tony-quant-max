"""Publish a complete document or leave the previous snapshot intact."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_json(path, data, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, (dict,list)):
        raise TypeError("Expected an object or list")
    tmp = NamedTemporaryFile("w", dir=path.parent, prefix="."+path.name+".", delete=False,
                             encoding="utf-8")
    try:
        with tmp:
            json.dump(data, tmp, ensure_ascii=False, allow_nan=False, indent=None if compact else 2,
                      separators=(",",":") if compact else None)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
