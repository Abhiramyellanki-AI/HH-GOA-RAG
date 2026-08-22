import requests
import io
import sys
import fastparquet
from fastparquet import core, encoding, thrift_structures
from fastparquet.cencoding import ThriftObject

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

def decode_column(col_name_parts, min_values_needed=1500):
    c = [col for col in rg.columns if col.meta_data.path_in_schema == col_name_parts][0]
    cmd = c.meta_data
    start_off = min(cmd.dictionary_page_offset or cmd.data_page_offset, cmd.data_page_offset)
    rf.seek(start_off)
    raw_bytes = rf.read(min(cmd.total_compressed_size, 12 * 1024 * 1024))
    buf = encoding.NumpyIO(raw_bytes)
    
    dic = None
    all_rep = []
    all_val = []
    
    while len(all_val) < min_values_needed and buf.tell() < len(raw_bytes):
        try:
            ph = ThriftObject.from_buffer(buf, 'PageHeader')
            if ph.type == thrift_structures.parquet_thrift.PageType.DICTIONARY_PAGE:
                dic = core.read_dictionary_page(buf, pf.schema, ph, cmd, utf=True)
            elif ph.type == thrift_structures.parquet_thrift.PageType.DATA_PAGE:
                defi, rep, val = core.read_data_page(buf, pf.schema, ph, cmd, skip_nulls=False)
                if val is not None:
                    if dic is not None:
                        decoded_val = [dic[v] if 0 <= v < len(dic) else v for v in val]
                    else:
                        decoded_val = val
                    all_val.extend(decoded_val)
                if rep is not None:
                    all_rep.extend(rep)
            else:
                break
        except Exception as e:
            break
            
    return all_rep, all_val

def group_nested(rep, val, max_rows=100):
    rows = []
    curr = []
    for r_lvl, v in zip(rep, val):
        if r_lvl == 0:
            if curr:
                rows.append(curr)
                if len(rows) >= max_rows:
                    return rows
            curr = [v]
        else:
            curr.append(v)
    if curr and len(rows) < max_rows:
        rows.append(curr)
    return rows

print("Extracting streaming MSMARCO-XI dataset records...", flush=True)

_, query_ids = decode_column(['query_id'], 200)
_, source_langs = decode_column(['source_lang'], 200)
_, target_langs = decode_column(['target_lang'], 200)
_, query_types = decode_column(['query_type'], 200)
_, queries = decode_column(['query'], 200)
_, eng_queries = decode_column(['Eng_Query'], 200)
_, answers = decode_column(['Answer'], 200)
_, eng_answers = decode_column(['Eng_Answer'], 200)

eng_p_rep, eng_p_val = decode_column(['passages', 'English_passages', 'list', 'element'], 3000)
trans_p_rep, trans_p_val = decode_column(['passages', 'Translated_passages', 'list', 'element'], 3000)
sel_p_rep, sel_p_val = decode_column(['passages', 'is_selected', 'list', 'element'], 3000)

eng_passages_rows = group_nested(eng_p_rep, eng_p_val, 100)
trans_passages_rows = group_nested(trans_p_rep, trans_p_val, 100)
is_selected_rows = group_nested(sel_p_rep, sel_p_val, 100)

sample_size = min(100, len(query_ids), len(eng_passages_rows), len(trans_passages_rows), len(is_selected_rows))

def clean_str(x):
    if isinstance(x, bytes):
        return x.decode('utf-8', errors='replace')
    return str(x)

records = []
for i in range(sample_size):
    rec = {
        "query_id": int(query_ids[i]),
        "source_lang": clean_str(source_langs[i]),
        "target_lang": clean_str(target_langs[i]),
        "query_type": clean_str(query_types[i]),
        "query": clean_str(queries[i]),
        "Eng_Query": clean_str(eng_queries[i]),
        "Answer": clean_str(answers[i]),
        "Eng_Answer": clean_str(eng_answers[i]),
        "English_passages": [clean_str(p) for p in eng_passages_rows[i]],
        "Translated_passages": [clean_str(p) for p in trans_passages_rows[i]],
        "is_selected": [int(x) for x in is_selected_rows[i]]
    }
    records.append(rec)

print(f"Successfully processed {len(records)} records!\n", flush=True)

# -------------------------------------------------------------
# Print 3 Representative Records
# -------------------------------------------------------------
for rep_i, rec_idx in enumerate([0, 1, 2], 1):
    rec = records[rec_idx]
    print("=" * 80)
    print(f"REPRESENTATIVE RECORD #{rep_i} (Sample Record Index: {rec_idx})")
    print("=" * 80)
    print(f"1. query_id: {rec['query_id']}")
    print(f"2. source_lang: {rec['source_lang']}")
    print(f"3. target_lang: {rec['target_lang']}")
    print(f"4. query_type: {rec['query_type']}")
    print(f"5. query: {rec['query']}")
    print(f"6. Eng_Query: {rec['Eng_Query']}")
    print(f"7. Answer: {rec['Answer']}")
    print(f"8. Eng_Answer: {rec['Eng_Answer']}")
    print(f"9. number of English passages: {len(rec['English_passages'])}")
    print(f"10. number of translated passages: {len(rec['Translated_passages'])}")
    
    print("11. the first 3 English passages:")
    for p_i, p_txt in enumerate(rec['English_passages'][:3]):
        sel = rec['is_selected'][p_i] if p_i < len(rec['is_selected']) else 'N/A'
        print(f"    [English Passage {p_i}] (is_selected={sel}):\n    {p_txt}\n")
        
    print("12. the first 3 translated passages:")
    for p_i, p_txt in enumerate(rec['Translated_passages'][:3]):
        sel = rec['is_selected'][p_i] if p_i < len(rec['is_selected']) else 'N/A'
        print(f"    [Translated Passage {p_i}] (is_selected={sel}):\n    {p_txt}\n")
        
    print(f"13. the complete `is_selected` list: {rec['is_selected']}")
    print("\n")

# -------------------------------------------------------------
# Aggregate Statistics
# -------------------------------------------------------------
eng_counts = [len(r['English_passages']) for r in records]
trans_counts = [len(r['Translated_passages']) for r in records]
selected_counts = [sum(r['is_selected']) for r in records]
matching_indices = all(len(r['English_passages']) == len(r['Translated_passages']) == len(r['is_selected']) for r in records)

multi_selected_count = sum(1 for s in selected_counts if s > 1)
single_selected_count = sum(1 for s in selected_counts if s == 1)
zero_selected_count = sum(1 for s in selected_counts if s == 0)

all_eng_flat = [p for r in records for p in r['English_passages']]
all_trans_flat = [p for r in records for p in r['Translated_passages']]

total_eng = len(all_eng_flat)
unique_eng = len(set(all_eng_flat))
total_trans = len(all_trans_flat)
unique_trans = len(set(all_trans_flat))

print("=" * 80)
print("AGGREGATE STATISTICS OVER 100 RECORDS")
print("=" * 80)
print(f"Total sampled queries: {len(records)}")
print(f"Average number of passages per query: {sum(eng_counts)/len(eng_counts):.2f}")
print(f"Minimum number of passages per query: {min(eng_counts)}")
print(f"Maximum number of passages per query: {max(eng_counts)}")
print(f"Total passages sampled across {len(records)} queries: {total_eng}")
print(f"Unique English passages: {unique_eng} (Duplicates: {total_eng - unique_eng})")
print(f"Unique Translated passages: {unique_trans} (Duplicates: {total_trans - unique_trans})")
print(f"Matching 1:1 indices between English_passages, Translated_passages, and is_selected: {matching_indices}")
print(f"Average selected passages per query: {sum(selected_counts)/len(selected_counts):.2f}")
print(f"Minimum selected passages in a query: {min(selected_counts)}")
print(f"Maximum selected passages in a query: {max(selected_counts)}")
print(f"Queries with 0 selected passages: {zero_selected_count}")
print(f"Queries with exactly 1 selected passage: {single_selected_count}")
print(f"Queries with multiple (>1) selected passages: {multi_selected_count}")
print("=" * 80)
