"""Read single members of a remote ZIP file with HTTP range requests.

Large public archives (WDI bulk files, Zenodo packages) contain a few small
members that matter here.  This avoids downloading the rest.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import struct
import time
import zipfile
import zlib

import requests

from fetchlib import HEADERS, RAW, ROOT, log


class HttpRange(io.RawIOBase):
    """Minimal seekable reader over an HTTPS URL that supports ranges."""

    def __init__(self, url: str, block: int = 1 << 18):
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.url, self.block, self.pos, self.cache = url, block, 0, {}
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        if r.status_code != 206:
            raise RuntimeError(f"no range support: {url}")
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.last_modified = r.headers.get("Last-Modified", "")

    def get(self, a: int, b: int) -> bytes:
        for k in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == b - a:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(1.5 * (k + 1))
        raise RuntimeError(f"range {a}-{b} failed: {self.url}")

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        out = bytearray()
        while self.pos < end:
            i = self.pos // self.block
            if i not in self.cache:
                self.cache[i] = self.get(i * self.block, min(self.size, (i + 1) * self.block))
            blk = self.cache[i]
            o = self.pos - i * self.block
            take = blk[o:o + (end - self.pos)]
            out += take
            self.pos += len(take)
        return bytes(out)


def list_members(url: str):
    f = HttpRange(url)
    z = zipfile.ZipFile(f)
    return f, z


def extract(url: str, member: str, folder: str, name: str, note: str = "",
            handle=None, chunk: int = 8 << 20):
    """Fetch one member, verify its CRC and store it under raw/<folder>/<name>."""
    dest = RAW / folder / name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"have {dest.relative_to(ROOT)} ({dest.stat().st_size:,} bytes)")
        return dest
    f, z = handle or list_members(url)
    info = z.getinfo(member)
    head = f.get(info.header_offset, info.header_offset + 30)
    nlen, xlen = struct.unpack("<HH", head[26:30])
    a = info.header_offset + 30 + nlen + xlen
    b = a + info.compress_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    d = zlib.decompressobj(-15) if info.compress_type == 8 else None
    if info.compress_type not in (0, 8):
        raise RuntimeError(f"compression {info.compress_type} unsupported")
    h, crc, n = hashlib.sha256(), 0, 0
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as out:
        while a < b:
            c = min(b, a + chunk)
            raw = f.get(a, c)
            a = c
            data = d.decompress(raw) if d else raw
            out.write(data); h.update(data); crc = zlib.crc32(data, crc); n += len(data)
        if d:
            data = d.flush()
            out.write(data); h.update(data); crc = zlib.crc32(data, crc); n += len(data)
    if crc != info.CRC:
        raise RuntimeError(f"CRC mismatch for {member}")
    tmp.replace(dest)
    log({"url": url, "member": member, "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
         "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "bytes": n, "sha256": h.hexdigest(), "last_modified": f.last_modified,
         "content_type": "zip member", "note": note})
    print(f"ok   {dest.relative_to(ROOT)} ({n:,} bytes)")
    return dest
