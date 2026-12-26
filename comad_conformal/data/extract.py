"""Extract only the HR data.json / metadata.json files from the 37 GB CoMaD zip.

The zip is mostly per-episode videos. Instead of downloading it, we open it through a
seekable HTTP file object: Python's zipfile reads the central directory at the end of the
archive and then each member, and every read becomes an HTTP Range request. Only the
selected members (a few MB in total) are transferred.

Usage:  python -m data.extract --out /content/interact/data/comad_data [--threads 8]
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import threading
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.constants import COMAD_ZIP_URL, TASKS  # noqa: E402

WANTED_FILES = ("data.json", "metadata.json")
_UA = {"User-Agent": "python"}


class HttpFile(io.RawIOBase):
    """Read-only, seekable file over HTTP using Range requests."""

    def __init__(self, url: str) -> None:
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", **_UA})
        r = urllib.request.urlopen(req)
        self.url = r.geturl()  # follow the box.com redirect once, then reuse the final URL
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b) -> int:  # type: ignore[override]
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}", **_UA})
        data = urllib.request.urlopen(req).read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip(url: str = COMAD_ZIP_URL) -> zipfile.ZipFile:
    """Open the remote zip; a 1 MB buffer keeps the number of requests small."""
    return zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=1 << 20))


def is_wanted(name: str, tasks: tuple[str, ...] | list[str] = TASKS) -> bool:
    """Member path is '<split>/<task>/HR/<episode>/<file>'; keep HR data/metadata of our tasks."""
    p = name.split("/")
    return len(p) >= 5 and p[1] in tasks and p[2] == "HR" and p[4] in WANTED_FILES


def extract(out_dir: str, tasks: list[str] | tuple[str, ...] = TASKS, threads: int = 8, retries: int = 4,
            url: str = COMAD_ZIP_URL, skip_existing: bool = True) -> int:
    """Extract the wanted members into out_dir (keeps the zip's relative paths). Returns count."""
    z = open_zip(url)
    todo = [i for i in z.infolist() if is_wanted(i.filename, tasks)]
    if skip_existing:
        todo = [i for i in todo if not os.path.exists(os.path.join(out_dir, i.filename))]
    print("to extract", len(todo), flush=True)
    loc = threading.local()  # one zip handle per thread (zipfile is not thread safe)

    def _one(info: zipfile.ZipInfo) -> int:
        err = None
        for _ in range(retries):
            try:
                if not hasattr(loc, "z"):
                    loc.z = open_zip(url)
                loc.z.extract(info, out_dir)
                return 1
            except Exception as e:  # network hiccup: reopen and retry
                err = e
                loc.z = open_zip(url)
        print("fail", info.filename, err, flush=True)
        return 0

    with ThreadPoolExecutor(threads) as ex:
        n = sum(ex.map(_one, todo))
    print("extracted", n, flush=True)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    a = ap.parse_args()
    extract(a.out, a.tasks, a.threads)


if __name__ == "__main__":
    main()
