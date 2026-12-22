"""Scoring, and the train/test splits that keep the scores honest."""
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

from .data import RUL_CAP

FOLDS = 5


def rmse(true, predicted):
    return float(np.sqrt(np.mean((np.asarray(predicted) - np.asarray(true)) ** 2)))


def nasa_score(true, predicted):
    """NASA's PHM08 score. Lower is better, and predicting too long costs more,
    because an engine that fails early is worse than one serviced early."""
    late = np.asarray(predicted, float) - np.asarray(true, float)
    return float(np.sum(np.where(late < 0, np.exp(-late / 13), np.exp(late / 10)) - 1))


def engine_folds(df):
    """Whole engines go to one side or the other, never both."""
    return list(GroupKFold(FOLDS, shuffle=True, random_state=0).split(df, groups=df["engine"]))


def target(df):
    return df["rul"].clip(upper=RUL_CAP)


def out_of_fold(model, df, folds):
    """Predict every row with a model that was not trained on it.

    Features are built inside each side separately, using the full history of
    each engine that the side contains.
    """
    predicted = np.empty(len(df))
    for train, test in folds:
        fitted = clone(model).fit(df.iloc[train], target(df).iloc[train])
        predicted[test] = predict(fitted, df.iloc[test])
    return predicted


def predict(fitted, df):
    return np.clip(fitted.predict(df), 0, RUL_CAP)


def leaky_rmse(model, df):
    """The common mistake, measured: build the features, then shuffle all the rows,
    so neighbouring flights of one engine land in both training and test."""
    features = model[:-1].fit_transform(df)
    folds = KFold(FOLDS, shuffle=True, random_state=0)
    guess = cross_val_predict(clone(model[-1]), features, target(df), cv=folds)
    return rmse(target(df), np.clip(guess, 0, RUL_CAP))


def range_margin(true, low, high, coverage):
    """How far to widen a predicted range so it really covers `coverage` of cases
    (conformalised quantile regression)."""
    miss = np.maximum(low - true, true - high)
    return float(np.quantile(miss, coverage))


def widen_out_of_fold(true, low, high, folds, coverage):
    """Widen each fold's range using only the misses seen on the other folds."""
    low, high = low.copy(), high.copy()
    raw_low, raw_high = low.copy(), high.copy()
    for others, fold in folds:
        margin = range_margin(true[others], raw_low[others], raw_high[others], coverage)
        low[fold] -= margin
        high[fold] += margin
    return np.clip(low, 0, RUL_CAP), np.clip(high, 0, RUL_CAP)
