"""List or extract selected members of a large remote zip using HTTP range requests.

Lets a slow link fetch a few sequences from a multi-GB benchmark archive.
Usage: python -m tools.remote_zip URL list [PREFIX]
       python -m tools.remote_zip URL extract PREFIX OUTDIR
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos+offset, 2: self.size+offset}[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos+len(buffer))-1
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    url, action = sys.argv[1], sys.argv[2]
    prefix = sys.argv[3] if len(sys.argv) > 3 else ""
    archive = zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=4 << 20))
    members = [m for m in archive.infolist() if m.filename.startswith(prefix)]
    if action == "list":
        for m in members:
            print(m.file_size, m.compress_size, m.filename)
        return
    out = Path(sys.argv[4])
    for m in members:
        if not m.is_dir():
            archive.extract(m, out)
    print("extracted", len(members), "members,", sum(m.compress_size for m in members), "bytes compressed")


if __name__ == "__main__":
    main()
