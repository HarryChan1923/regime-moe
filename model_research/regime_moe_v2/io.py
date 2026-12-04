from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path: str | Path, block_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: str | Path, hash_content: bool = True) -> dict:
    p = Path(path).resolve()
    st = p.stat()
    return {
        "path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
        "sha256": sha256_file(p) if hash_content else None,
    }


def write_json(path: str | Path, obj: object) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def require_artifacts(root: str | Path, names: tuple[str, ...]) -> None:
    missing = [n for n in names if not (Path(root) / n).exists()]
    if missing:
        raise FileNotFoundError(f"required prior-stage artifacts are missing: {missing}")
