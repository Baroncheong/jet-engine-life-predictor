"""Train, compare and score the models for one or more subsets.

    python train.py                 # all four subsets
    python train.py --subset FD001  # one subset

Models are compared by cross-validation on the training engines. Only the winner
(and the simplest linear model, for reference) is then scored on NASA's test engines.
Writes results/<subset>.json and results/<subset>_predictions.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from engine_life import evaluate as ev
from engine_life.data import RUL_CAP, SUBSETS, load_test, load_train
from engine_life.models import candidates, quantile_model

ROOT = Path(__file__).parent
REFERENCE = "Linear, one flight"
LOW, HIGH = 0.1, 0.9


def test_scores(model, train, test):
    """NASA's rule: one prediction per test engine, at its last recorded flight."""
    fitted = model.fit(train, ev.target(train))
    predicted = pd.Series(ev.predict(fitted, test), index=test.index)
    last = test.groupby("engine")["cycle"].idxmax()
    true, guess = test.loc[last, "rul"], predicted[last]
    capped = true.clip(upper=RUL_CAP)
    near = true <= 50
    return {
        "engines": len(last),
        "rmse_capped": ev.rmse(capped, guess),
        "rmse_uncapped": ev.rmse(true, guess),
        "nasa_score_capped": ev.nasa_score(capped, guess),
        "nasa_score_uncapped": ev.nasa_score(true, guess),
        "engines_within_50_of_failure": int(near.sum()),
        "rmse_within_50_of_failure": ev.rmse(true[near], guess[near]),
    }, pd.DataFrame({"engine": test.loc[last, "engine"], "true": true, "predicted": guess})


def run(subset, data_dir):
    train, test = load_train(data_dir, subset), load_test(data_dir, subset)
    models, folds = candidates(), ev.engine_folds(train)

    cv, oof = {}, {}
    for name, model in models.items():
        oof[name] = ev.out_of_fold(model, train, folds)
        cv[name] = ev.rmse(ev.target(train), oof[name])
        print(f"{subset}  {name:32s} CV RMSE {cv[name]:6.2f}", flush=True)
    winner = min(cv, key=cv.get)

    leaky = ev.leaky_rmse(models[winner], train)

    low = ev.out_of_fold(quantile_model(LOW), train, folds)
    high = ev.out_of_fold(quantile_model(HIGH), train, folds)
    truth = ev.target(train).to_numpy()
    raw_inside = (truth >= low) & (truth <= high)
    low, high = ev.widen_out_of_fold(truth, low, high, folds, HIGH - LOW)
    inside = (truth >= low) & (truth <= high)
    wearing = train["rul"].to_numpy() < RUL_CAP

    scores, by_engine = test_scores(models[winner], train, test)
    reference, _ = test_scores(models[REFERENCE], train, test)
    result = {
        "subset": subset,
        "train_engines": int(train["engine"].nunique()),
        "test_engines": int(test["engine"].nunique()),
        "cv_rmse": cv,
        "chosen_model": winner,
        "test_chosen": scores,
        "test_reference": {"model": REFERENCE, **reference},
        "leaky_split_rmse": leaky,
        "range_80_coverage_before_widening": float(raw_inside.mean()),
        "range_80_coverage": float(inside.mean()),
        "range_80_coverage_last_125": float(inside[wearing].mean()),
    }
    out = ROOT / "results"
    (out / f"{subset}.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame({
        "engine": train["engine"], "cycle": train["cycle"], "true": train["rul"],
        "predicted": oof[winner].round(1), "low": low.round(1), "high": high.round(1),
        "fold": np.select([np.isin(np.arange(len(train)), t) for _, t in folds], range(ev.FOLDS)),
    }).to_csv(out / f"{subset}_predictions.csv", index=False)
    by_engine.round(1).to_csv(out / f"{subset}_test.csv", index=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--subset", choices=SUBSETS, action="append")
    parser.add_argument("--data", default=ROOT / "data", type=Path)
    args = parser.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    for name in args.subset or SUBSETS:
        run(name, args.data)
