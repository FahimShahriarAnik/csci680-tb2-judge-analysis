"""Audit yoonholee TB2 scrape: meta + cheap step features. Usage: python -I audit.py <parquet_dir> <out_dir>"""
import sys, os, json, re, glob
import pyarrow.parquet as pq, pandas as pd, numpy as np
src, out = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(src, "*.parquet"))):
    pf = pq.ParquetFile(f)
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg).to_pandas()
        st = t.pop("steps")
        t["steps_len"] = st.fillna("").str.len()
        def nsteps(s):
            if not s: return np.nan
            try:
                v = json.loads(s)
                return len(v) if isinstance(v, list) else np.nan
            except Exception:
                return -1
        t["n_steps"] = st.map(nsteps)
        rows.append(t)
df = pd.concat(rows, ignore_index=True)
df.to_parquet(os.path.join(out, "tb_runs.parquet"))
print(df.shape); print(df.dtypes)
