"""Collect the results into the two files the web page reads.

Only predictions and scores go to the page, never NASA's sensor readings.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
RESULTS, WEB = ROOT / "results", ROOT / "docs"

table = pd.read_csv(RESULTS / "FD001_predictions.csv")
engines = [
    {"id": int(i), **{k: g[k].round().astype(int).tolist() for k in ("predicted", "low", "high")}}
    for i, g in table.groupby("engine")
]
lines = ",\n".join(json.dumps(e, separators=(",", ":")) for e in engines)
(WEB / "engines.json").write_text(f"[\n{lines}\n]\n")

summary = {
    "subsets": [json.loads(p.read_text()) for p in sorted(RESULTS.glob("FD00?.json"))],
    "maintenance": json.loads((RESULTS / "maintenance_FD001.json").read_text()),
    "test_points": pd.read_csv(RESULTS / "FD001_test.csv").to_dict("records"),
}
(WEB / "summary.json").write_text(json.dumps(summary, separators=(",", ":")) + "\n")
print({p.name: p.stat().st_size for p in WEB.glob("*.json")})
