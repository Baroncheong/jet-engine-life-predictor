"""What the predictions are worth: when should each engine come in for overhaul?

Costs are relative, not real money: a planned overhaul costs 1, and an engine
that fails before it can be brought in costs `failure_cost`. Dividing by the
flights obtained gives a cost per flight that can be compared between policies.
"""
import numpy as np

NOTICE = 10  # flights needed to arrange an overhaul once the alarm goes off


def alarm_policy(engines, threshold, notice=NOTICE):
    """Raise the alarm when predicted life first drops to `threshold`; the engine
    comes in `notice` flights later. Returns (flights used, failed) per engine.

    engines: list of predicted-life arrays, one per engine, ending at failure.
    """
    used, failed = [], []
    for predicted in engines:
        life = len(predicted)
        hits = np.flatnonzero(predicted <= threshold)
        removed = hits[0] + 1 + notice if len(hits) else life
        failed.append(removed >= life)
        used.append(min(removed, life))
    return np.array(used), np.array(failed)


def fixed_policy(lives, interval):
    """Overhaul every engine at the same age, whatever its condition."""
    lives = np.asarray(lives)
    return np.minimum(lives, interval), lives <= interval


def cost_per_flight(used, failed, failure_cost):
    return float((1 + (failure_cost - 1) * failed.mean()) / used.mean())


def best_setting(policy, engines, options, failure_cost):
    costs = [cost_per_flight(*policy(engines, o), failure_cost) for o in options]
    return options[int(np.argmin(costs))]
