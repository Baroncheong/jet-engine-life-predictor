"""The candidate models, from a deliberately dumb baseline upwards."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from .features import HistoryFeatures, SnapshotFeatures

SEED = 0


def boosting(**kwargs):
    return HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.04, max_leaf_nodes=15,
        min_samples_leaf=60, l2_regularization=1.0, max_features=0.5,
        early_stopping=False, random_state=SEED, **kwargs,
    )


def candidates():
    return {
        "Always guess the average": make_pipeline(SnapshotFeatures(), DummyRegressor()),
        "Linear, one flight": make_pipeline(SnapshotFeatures(), Ridge()),
        "Linear, with history": make_pipeline(HistoryFeatures(), Ridge()),
        "Random forest, with history": make_pipeline(
            HistoryFeatures(),
            RandomForestRegressor(100, min_samples_leaf=10, max_features=0.33, max_samples=0.3,
                                  n_jobs=-1, random_state=SEED)),
        "Gradient boosting, with history": make_pipeline(HistoryFeatures(), boosting()),
    }


def quantile_model(q):
    """Predicts a value the true life should fall below a fraction q of the time."""
    return make_pipeline(HistoryFeatures(), boosting(loss="quantile", quantile=q))
