"""Build the matched TB2 analysis table from the per-run table and task metadata.

Usage: python -I build.py <tb_runs.parquet> <task_meta.parquet> <out.parquet>

Block A: 9 models x {terminus-2, mini-swe-agent, openhands} (TB team reference runs).
Block B: the 8 of those models that also ran under their vendor's own CLI
         (claude-code, codex, gemini-cli), labelled harness "native".
"""
import sys, os
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core_norm import norm_model

MODELS = ["claude-haiku-4-5", "claude-opus-4-1", "claude-sonnet-4-5", "gemini-2.5-flash", "gemini-2.5-pro",
          "gpt-5", "gpt-5-mini", "gpt-5-nano", "grok-4-0709"]
GENERIC = ["terminus-2", "mini-swe-agent", "openhands"]
NATIVE = {"claude": "claude-code", "gemini": "gemini-cli", "gpt": "codex"}

runs = pd.read_parquet(sys.argv[1])
tm = pd.read_parquet(sys.argv[2])
runs["model_n"] = runs.model.map(norm_model)
runs = runs[runs.model_n.isin(MODELS)].copy()
runs["vendor"] = runs.model_n.str.split("-").str[0]
runs["native_agent"] = runs.vendor.map(NATIVE)
keep = runs.agent.isin(GENERIC) | (runs.agent == runs.native_agent)
df = runs[keep].copy()
df["harness"] = np.where(df.agent.isin(GENERIC), df.agent, "native")
df = df.rename(columns={"model_n": "m", "task_name": "task"})
df["pass_"] = df.reward.astype(int)
df["tokens"] = (df.input_tokens + df.output_tokens).where(df.input_tokens > 0)
df["out_tokens"] = df.output_tokens.where(df.input_tokens > 0)
# cost_cents <= 0 means missing; grok-4 has negative values (broken accounting)
df["cost_usd"] = (df.cost_cents / 100).where(df.cost_cents > 0)
df.loc[df.m == "grok-4-0709", "cost_usd"] = np.nan
df["has_steps"] = df.n_steps.notna()
df = df.merge(tm, left_on="task", right_on="task_name", how="left").drop(columns=["task_name"])
df["block_a"] = df.harness.isin(GENERIC)
df["block_b"] = df.m != "grok-4-0709"
cols = ["task", "m", "vendor", "agent", "harness", "pass_", "duration_seconds", "tokens", "out_tokens", "input_tokens",
        "cost_usd", "has_steps", "n_steps", "trial_name", "block_a", "block_b", "difficulty", "category",
        "expert_min", "junior_min", "agent_timeout"]
df[cols].to_parquet(sys.argv[3])
print(df.groupby(["m", "harness"]).size().unstack().to_string())
print("rows", len(df), "block A", df.block_a.sum(), "block B", (df.block_b).sum())
