"""Compare three overhaul policies on the FD001 training engines.

    python maintenance_study.py     # needs results/FD001_predictions.csv from train.py

Uses predictions from models that never saw the engine in question. Each policy's
setting is tuned on four fifths of the engines and scored on the remaining fifth.
Writes results/maintenance_FD001.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from engine_life.maintenance import (
    NOTICE, alarm_policy, best_setting, cost_per_flight, fixed_policy)

RESULTS = Path(__file__).parent / "results"
FAILURE_COSTS = (2, 5, 10, 20)


def held_out(policy, engines, folds, options, failure_cost):
    used, failed, chosen = [], [], []
    for k in np.unique(folds):
        tune = [e for e, f in zip(engines, folds) if f != k]
        score = [e for e, f in zip(engines, folds) if f == k]
        setting = best_setting(policy, tune, options, failure_cost)
        u, x = policy(score, setting)
        used.append(u), failed.append(x), chosen.append(int(setting))
    used, failed = np.concatenate(used), np.concatenate(failed)
    return {
        "settings_per_fold": chosen,
        "mean_flights_per_overhaul": float(used.mean()),
        "failures": int(failed.sum()),
        "cost_per_1000_flights": 1000 * cost_per_flight(used, failed, failure_cost),
    }


def main():
    table = pd.read_csv(RESULTS / "FD001_predictions.csv")
    groups = [g for _, g in table.groupby("engine")]
    predictions = [g["predicted"].to_numpy() for g in groups]
    lives = np.array([len(g) for g in groups])
    folds = np.array([g["fold"].iloc[0] for g in groups])

    study = {"engines": len(lives), "notice_flights": NOTICE, "planned_cost": 1, "by_failure_cost": {}}
    for cost in FAILURE_COSTS:
        study["by_failure_cost"][cost] = {
            "run_to_failure": {
                "mean_flights_per_overhaul": float(lives.mean()),
                "failures": len(lives),
                "cost_per_1000_flights": 1000 * cost / float(lives.mean()),
            },
            "fixed_age": held_out(fixed_policy, lives, folds, range(50, lives.max() + 1), cost),
            "model_alarm": held_out(alarm_policy, predictions, folds, range(5, 100), cost),
        }
    (RESULTS / "maintenance_FD001.json").write_text(json.dumps(study, indent=2) + "\n")
    print(json.dumps(study["by_failure_cost"][5], indent=2))


if __name__ == "__main__":
    main()
