import requests
import io
import fastparquet
from fastparquet import core, thrift_structures
import sys

sys.stdout.reconfigure(encoding='utf-8')

session = requests.Session()
url = 'https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/main/train/hintrain.parquet'
r = session.head(url, allow_redirects=True)
total_size = int(r.headers.get('Content-Length', 0))
real_url = r.url

class RangeFile(io.RawIOBase):
    def __init__(self, session, url, file_size, block_size=1024*1024):
        self.session = session
        self.url = url
        self.file_size = file_size
        self.block_size = block_size
        self.pos = 0
        self.cache = {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: self.pos = offset
        elif whence == io.SEEK_CUR: self.pos += offset
        elif whence == io.SEEK_END: self.pos = self.file_size + offset
        return self.pos

    def _fetch_block(self, b_idx):
        if b_idx not in self.cache:
            start = b_idx * self.block_size
            end = min(start + self.block_size - 1, self.file_size - 1)
            resp = self.session.get(self.url, headers={'Range': f'bytes={start}-{end}'})
            self.cache[b_idx] = resp.content
        return self.cache[b_idx]

    def readinto(self, b):
        size = len(b)
        if self.pos >= self.file_size or size == 0:
            return 0
        bytes_read = 0
        while bytes_read < size and self.pos < self.file_size:
            b_idx = self.pos // self.block_size
            offset = self.pos % self.block_size
            block = self._fetch_block(b_idx)
            available = len(block) - offset
            to_copy = min(available, size - bytes_read)
            b[bytes_read:bytes_read+to_copy] = block[offset:offset+to_copy]
            bytes_read += to_copy
            self.pos += to_copy
        return bytes_read

rf = RangeFile(session, real_url, total_size)
pf = fastparquet.ParquetFile(rf)
rg = pf.row_groups[0]

cols = {}
for c in rg.columns:
    name = '.'.join(c.meta_data.path_in_schema)
    rf.seek(c.meta_data.data_page_offset)
    header = thrift_structures.read_thrift(rf, thrift_structures.parquet_thrift.PageHeader)
    data = core.read_data_page(rf, pf.schema, header, c.meta_data)
    cols[name] = data
    print(f"Col: {name} -> type: {type(data)}, shape/len: {len(data) if hasattr(data, '__len__') else 'N/A'}")

print("\n--- SAMPLE ROW 0 ---")
for k, v in cols.items():
    if hasattr(v, '__getitem__'):
        print(f"{k}: {v[0] if len(v) > 0 else 'EMPTY'}")
