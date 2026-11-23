"""只取 LANDFIRE 全国产品 zip（约 2 GB）里的属性表：用 HTTP Range 按需读取 zip 目录与指定成员，不下载整个文件。
用法：python fetch_landfire_attr.py <产品名，如 LF2016_FRI_CONUS> <输出目录>"""
import io
import os
import sys
import zipfile
import requests

BASE = "https://landfire.gov/data-downloads/CONUS_LF2016/{}.zip"


class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(requests.head(url, timeout=60).headers["content-length"])
        self.s = requests.Session()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=300)
        b = r.content
        self.pos += len(b)
        return b

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def main():
    name, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(BASE.format(name)), buffer_size=1 << 16))
    infos = z.infolist()
    for i in infos:
        print(f"{i.file_size:>14,d}  {i.filename}")
    want = [i for i in infos if i.filename.lower().endswith((".csv", ".vat.dbf", ".dbf", ".xml", ".txt")) and i.file_size < 50_000_000]
    for i in want:
        dst = os.path.join(out, os.path.basename(i.filename))
        with z.open(i) as src, open(dst, "wb") as f:
            f.write(src.read())
        print("extracted", dst)


if __name__ == "__main__":
    main()
