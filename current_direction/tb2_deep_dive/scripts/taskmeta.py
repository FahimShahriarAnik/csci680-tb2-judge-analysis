"""Parse TB2 task.toml files. Usage: python -I taskmeta.py <repo_dir> <out_parquet>"""
import sys, os, tomllib, pandas as pd
rows = []
for d in sorted(os.listdir(sys.argv[1])):
    p = os.path.join(sys.argv[1], d, "task.toml")
    if not os.path.isfile(p): continue
    t = tomllib.load(open(p, "rb")); m = t.get("metadata", {})
    rows.append(dict(task_name=d, difficulty=m.get("difficulty"), category=m.get("category"), tags=",".join(m.get("tags", [])),
        expert_min=m.get("expert_time_estimate_min"), junior_min=m.get("junior_time_estimate_min"),
        agent_timeout=t.get("agent", {}).get("timeout_sec"), verifier_timeout=t.get("verifier", {}).get("timeout_sec"),
        cpus=t.get("environment", {}).get("cpus"), mem=t.get("environment", {}).get("memory_mb"), internet=t.get("environment", {}).get("allow_internet")))
df = pd.DataFrame(rows); df.to_parquet(sys.argv[2]); print(df.describe(include="all").T.to_string())
print(df.category.value_counts().to_string()); print(df.difficulty.value_counts().to_string())
