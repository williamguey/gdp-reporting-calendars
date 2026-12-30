"""Small download helper used by every acquisition script.

Each file goes to its own folder under raw/ and is logged (URL, UTC time,
bytes, SHA-256) in raw/manifest.jsonl.  Only public HTTPS GET requests are made
and the client identifies itself generically.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "raw"
MANIFEST = RAW / "manifest.jsonl"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-data-client/1.0)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def log(entry: dict) -> None:
    RAW.mkdir(exist_ok=True)
    with open(MANIFEST, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def fetch(url: str, folder: str, name: str, note: str = "", tries: int = 4,
          timeout: int = 120, headers: dict | None = None, force: bool = False,
          params: dict | None = None, quiet: bool = False) -> Path:
    """Download url to raw/<folder>/<name>; skip when already present."""
    dest_dir = RAW / folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size > 0 and not force:
        if not quiet:
            print(f"have {dest.relative_to(ROOT)} ({dest.stat().st_size:,} bytes)")
        return dest
    hdr = dict(HEADERS)
    if headers:
        hdr.update(headers)
    last = None
    for k in range(tries):
        try:
            with requests.get(url, headers=hdr, stream=True, timeout=timeout,
                              params=params) as r:
                if r.status_code != 200:
                    last = f"HTTP {r.status_code}"
                    if r.status_code in (400, 401, 403, 404, 410):
                        break
                    time.sleep(2 * (k + 1))
                    continue
                tmp = dest.with_suffix(dest.suffix + ".part")
                n = 0
                with open(tmp, "wb") as f:
                    for block in r.iter_content(1 << 18):
                        f.write(block)
                        n += len(block)
                tmp.replace(dest)
                entry = {
                    "url": url if "X-Amz-" in r.url else r.url,          # keep the permanent link, not a signed redirect
                    "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                    "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "bytes": n, "sha256": sha256(dest),
                    "last_modified": r.headers.get("Last-Modified", ""),
                    "content_type": r.headers.get("Content-Type", ""), "note": note,
                }
                log(entry)
                if not quiet:
                    print(f"ok   {entry['file']} ({n:,} bytes)")
                return dest
        except requests.RequestException as e:  # network trouble: back off
            last = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"failed {url}: {last}")


def get_json(url: str, folder: str, name: str, **kw):
    p = fetch(url, folder, name, **kw)
    return json.loads(p.read_text(encoding="utf-8-sig"))
