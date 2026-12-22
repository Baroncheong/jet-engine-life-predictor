"""Turn raw sensor readings into features a model can learn from.

Everything here looks backwards only: the features at cycle 80 use cycles 1-80,
as they would on a real engine.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .data import SENSORS


def flight_condition(df):
    """The data has six flight conditions; setting1 (altitude, kft) separates them."""
    return df["setting1"].round().abs().astype(int)


class SensorScaler(BaseEstimator, TransformerMixin):
    """Express each sensor as distance from normal *for that flight condition*.

    Without this, the jump from sea level to 42,000 ft hides the slow drift
    caused by wear. Sensors that never move are dropped.
    """

    def fit(self, df, y=None):
        groups = df.groupby(flight_condition(df))[SENSORS]
        self.mean_, self.std_ = groups.mean(), groups.std()
        # Dead sensors have zero spread, give or take floating point error.
        moves = (self.std_ > 1e-6 * self.mean_.abs().clip(lower=1)).all()
        self.sensors_ = [s for s in SENSORS if moves[s]]
        return self

    def transform(self, df):
        condition = flight_condition(df)
        unseen = set(condition) - set(self.mean_.index)
        if unseen:
            raise ValueError(f"Flight condition not in training data: {unseen}")
        mean = self.mean_.loc[condition, self.sensors_].to_numpy()
        std = self.std_.loc[condition, self.sensors_].to_numpy()
        return pd.DataFrame(
            (df[self.sensors_].to_numpy() - mean) / std,
            index=df.index, columns=self.sensors_,
        )


class SnapshotFeatures(BaseEstimator, TransformerMixin):
    """Simplest option: only the readings from the current flight."""

    def fit(self, df, y=None):
        self.scaler_ = SensorScaler().fit(df)
        return self

    def transform(self, df):
        return self.scaler_.transform(df)


class HistoryFeatures(BaseEstimator, TransformerMixin):
    """Engine age, plus the recent level and drift of every sensor."""

    def __init__(self, short=5, long=30):
        self.short = short
        self.long = long

    def fit(self, df, y=None):
        self.scaler_ = SensorScaler().fit(df)
        return self

    def transform(self, df):
        z = self.scaler_.transform(df)
        by_engine = z.groupby(df["engine"])

        def rolling_mean(window):
            return by_engine.rolling(window, min_periods=1).mean().droplevel(0).loc[z.index]

        level, background = rolling_mean(self.short), rolling_mean(self.long)
        return pd.concat(
            [
                df["cycle"].rename("age"),
                level.add_suffix("_level"),
                background.add_suffix("_background"),
                (level - background).add_suffix("_drift"),
            ],
            axis=1,
        )
