"""Sensitivity input: drop runs with no trajectory (terminus-2 retried API errors, the other jobs did not).
Usage: python -I drop_no_trace.py <tb2_matched.parquet> <endings.parquet> <out.parquet>"""
import sys, pandas as pd
d = pd.read_parquet(sys.argv[1]).merge(pd.read_parquet(sys.argv[2])[["trial_name", "ending"]], on="trial_name")
d = d[d.ending != "no_trace"].drop(columns="ending")
d.to_parquet(sys.argv[3]); print(len(d))
