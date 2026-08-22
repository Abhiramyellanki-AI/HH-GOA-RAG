import os
import json
import re
import time
import requests
import io
import numpy as np
import faiss
import fastparquet
from fastparquet import core, encoding, thrift_structures
from fastparquet.cencoding import ThriftObject
from sentence_transformers import SentenceTransformer

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

INDEX_PATH = os.path.join(DATA_DIR, "index.faiss")
METADATA_PATH = os.path.join(DATA_DIR, "metadata.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

session = requests.Session()
url = 'https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/main/train/hintrain.parquet'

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

def sentence_chunking(text: str, max_chars: int = 250) -> list[str]:
    if len(text) <= max_chars: return [text]
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, curr, curr_len = [], [], 0
    for s in sentences:
        if not s.strip(): continue
        if curr_len + len(s) > max_chars and curr:
            chunks.append(" ".join(curr))
            curr = [s]
            curr_len = len(s)
        else:
            curr.append(s)
            curr_len += len(s) + 1
    if curr: chunks.append(" ".join(curr))
    return chunks or [text]

def sliding_chunking(text: str, window_words: int = 40, overlap_words: int = 10) -> list[str]:
    words = text.split()
    if len(words) <= window_words: return [text]
    chunks = []
    step = max(1, window_words - overlap_words)
    for i in range(0, len(words), step):
        cw = words[i:i + window_words]
        if cw: chunks.append(" ".join(cw))
    return chunks or [text]

def semantic_chunking(text: str, group_size: int = 2) -> list[str]:
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if len(sentences) <= group_size: return [text]
    chunks = []
    for i in range(0, len(sentences), group_size):
        chunks.append(" ".join(sentences[i:i + group_size]))
    return chunks or [text]

def fast_build_index(max_records=100):
    print(f"Fast fetching {max_records} records from MSMARCO-XI range file...", flush=True)
    r = session.head(url, allow_redirects=True)
    total_size = int(r.headers.get('Content-Length', 0))
    rf = RangeFile(session, r.url, total_size)
    pf = fastparquet.ParquetFile(rf)
    rg = pf.row_groups[0]

    def decode_col(col_parts, min_vals=1500):
        c = [col for col in rg.columns if col.meta_data.path_in_schema == col_parts][0]
        cmd = c.meta_data
        rf.seek(min(cmd.dictionary_page_offset or cmd.data_page_offset, cmd.data_page_offset))
        raw_bytes = rf.read(min(cmd.total_compressed_size, 12 * 1024 * 1024))
        buf = encoding.NumpyIO(raw_bytes)
        dic, all_rep, all_val = None, [], []
        while len(all_val) < min_vals and buf.tell() < len(raw_bytes):
            try:
                ph = ThriftObject.from_buffer(buf, 'PageHeader')
                if ph.type == thrift_structures.parquet_thrift.PageType.DICTIONARY_PAGE:
                    dic = core.read_dictionary_page(buf, pf.schema, ph, cmd, utf=True)
                elif ph.type == thrift_structures.parquet_thrift.PageType.DATA_PAGE:
                    defi, rep, val = core.read_data_page(buf, pf.schema, ph, cmd, skip_nulls=False)
                    if val is not None:
                        all_val.extend([dic[v] if dic and 0 <= v < len(dic) else v for v in val])
                    if rep is not None: all_rep.extend(rep)
                else: break
            except Exception: break
        return all_rep, all_val

    def group_nested(rep, val, limit):
        rows, curr = [], []
        for r_lvl, v in zip(rep, val):
            if r_lvl == 0:
                if curr:
                    rows.append(curr)
                    if len(rows) >= limit: return rows
                curr = [v]
            else: curr.append(v)
        if curr and len(rows) < limit: rows.append(curr)
        return rows

    _, q_ids = decode_col(['query_id'], 500)
    _, s_langs = decode_col(['source_lang'], 500)
    _, eng_queries = decode_col(['Eng_Query'], 500)
    _, queries = decode_col(['query'], 500)

    e_rep, e_val = decode_col(['passages', 'English_passages', 'list', 'element'], 3000)
    t_rep, t_val = decode_col(['passages', 'Translated_passages', 'list', 'element'], 3000)

    eng_rows = group_nested(e_rep, e_val, max_records)
    trans_rows = group_nested(t_rep, t_val, max_records)

    def clean_str(x): return x.decode('utf-8', errors='replace') if isinstance(x, bytes) else str(x)

    all_chunks = []
    c_count = 0
    sample_n = min(max_records, len(q_ids), len(eng_rows), len(trans_rows))

    for i in range(sample_n):
        q_id = int(q_ids[i])
        doc_id = f"doc_{q_id}"
        lang = clean_str(s_langs[i])
        eng_p = [clean_str(p) for p in eng_rows[i]]
        trans_p = [clean_str(p) for p in trans_rows[i]]

        passages = [(p, "en") for p in eng_p if len(p.strip()) > 10] + [(p, lang) for p in trans_p if len(p.strip()) > 10]
        
        for text, p_lang in passages:
            for strat, fn in [("sentence", sentence_chunking), ("sliding", sliding_chunking), ("semantic", semantic_chunking)]:
                for chunk_text in fn(text):
                    c_count += 1
                    all_chunks.append({
                        "chunk_id": f"chk_{c_count}",
                        "doc_id": doc_id,
                        "query_id": q_id,
                        "strategy": strat,
                        "text": chunk_text,
                        "language": p_lang
                    })

    print(f"Extracted {len(all_chunks)} chunks across sentence, sliding, and semantic strategies.", flush=True)

    print("Encoding chunks with sentence-transformers...", flush=True)
    embedder = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in all_chunks]
    embeddings = embedder.encode(texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True)

    embeddings = np.array(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"SUCCESS: Saved FAISS index ({index.ntotal} vectors) & metadata.json!", flush=True)

if __name__ == "__main__":
    fast_build_index(100)
