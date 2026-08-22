import duckdb
import time
import sys

sys.stdout.reconfigure(encoding='utf-8')

t0 = time.time()
con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
url = "https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/main/train/hintrain.parquet"
print(f"Connecting and querying {url} via DuckDB httpfs...", flush=True)

query_sql = f"""
SELECT query_id, source_lang, target_lang, query_type, query, Eng_Query, Answer, Eng_Answer, passages 
FROM read_parquet('{url}') 
LIMIT 100
"""

df = con.execute(query_sql).df()
print(f"Successfully fetched {len(df)} records in {time.time() - t0:.2f} seconds!", flush=True)

sample0 = df.iloc[0]
print("query_id:", sample0["query_id"])
print("source_lang:", sample0["source_lang"])
print("target_lang:", sample0["target_lang"])
print("query:", sample0["query"])
print("Eng_Query:", sample0["Eng_Query"])
print("passages type:", type(sample0["passages"]))
print("passages content keys:", sample0["passages"].keys() if isinstance(sample0["passages"], dict) else "not dict")
