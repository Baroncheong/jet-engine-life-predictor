"""Run with `pytest`. Uses small made-up engines, so NASA's data is not needed."""
import numpy as np
import pandas as pd
import pytest

from engine_life import evaluate as ev
from engine_life.data import COLUMNS, SENSORS, load_test, load_train
from engine_life.features import HistoryFeatures, SensorScaler
from engine_life.maintenance import alarm_policy, cost_per_flight, fixed_policy
from engine_life.models import candidates


@pytest.fixture
def fleet():
    """Ten engines, two flight conditions, one sensor (s2) that drifts with wear."""
    rng, rows = np.random.default_rng(0), []
    for engine in range(1, 11):
        life = int(rng.integers(60, 90))
        for cycle in range(1, life + 1):
            altitude = 42 if cycle % 2 else 0
            sensors = 500 - 5 * altitude + rng.normal(0, 1, 21)
            sensors[1] += 10 * np.exp(-(life - cycle) / 20)
            sensors[0] = 14.62  # a dead sensor
            rows.append([engine, cycle, altitude + rng.normal(0, 0.003), 0, 100, *sensors])
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["rul"] = df.groupby("engine")["cycle"].transform("max") - df["cycle"]
    return df


def test_scaler_removes_flight_condition_and_dead_sensors(fleet):
    z = SensorScaler().fit(fleet).transform(fleet)
    assert "s1" not in z and "s2" in z
    high = fleet["setting1"] > 20
    assert abs(z.loc[high, "s3"].mean() - z.loc[~high, "s3"].mean()) < 1e-6


def test_scaler_refuses_unknown_flight_condition(fleet):
    scaler = SensorScaler().fit(fleet)
    with pytest.raises(ValueError, match="Flight condition"):
        scaler.transform(fleet.assign(setting1=10.0))


def test_features_never_look_ahead(fleet):
    builder = HistoryFeatures().fit(fleet)
    full = builder.transform(fleet)
    so_far = fleet[fleet["cycle"] <= 40]
    pd.testing.assert_frame_equal(builder.transform(so_far), full.loc[so_far.index])


def test_features_do_not_mix_engines(fleet):
    builder = HistoryFeatures().fit(fleet)
    alone = fleet[fleet["engine"] == 7]
    pd.testing.assert_frame_equal(
        builder.transform(alone), builder.transform(fleet).loc[alone.index])


def test_no_engine_is_on_both_sides_of_a_split(fleet):
    for train, test in ev.engine_folds(fleet):
        assert not set(fleet["engine"].iloc[train]) & set(fleet["engine"].iloc[test])


def test_model_beats_guessing_the_average(fleet):
    models, folds = candidates(), ev.engine_folds(fleet)
    error = {n: ev.rmse(ev.target(fleet), ev.out_of_fold(models[n], fleet, folds))
             for n in ("Always guess the average", "Linear, with history")}
    assert error["Linear, with history"] < 0.5 * error["Always guess the average"]


def test_nasa_score_by_hand():
    assert ev.nasa_score([50, 50], [50, 50]) == 0
    assert ev.nasa_score([50], [60]) == pytest.approx(np.e - 1)   # 10 late
    assert ev.nasa_score([50], [37]) == pytest.approx(np.e - 1)   # 13 early


def test_alarm_policy_by_hand():
    engine = np.arange(99, -1, -1)  # a perfect prediction for a 100-flight engine
    used, failed = alarm_policy([engine], threshold=20, notice=10)
    assert (used[0], failed[0]) == (90, False)  # alarm at flight 80, in at flight 90
    used, failed = alarm_policy([engine], threshold=5, notice=10)
    assert (used[0], failed[0]) == (100, True)  # not enough warning


def test_costs_by_hand():
    used, failed = fixed_policy([100, 200], interval=150)
    assert used.tolist() == [100, 150] and failed.tolist() == [True, False]
    # One planned (1) and one failure (5) over 250 flights.
    assert cost_per_flight(used, failed, 5) == pytest.approx(6 / 250)


def test_loading_attaches_the_right_answers(tmp_path):
    def write(name, cycles):
        rows = [[1, c, 0, 0, 100, *range(len(SENSORS))] for c in cycles]
        pd.DataFrame(rows).to_csv(tmp_path / name, sep=" ", header=False, index=False)

    write("train_FD001.txt", [1, 2, 3])
    write("test_FD001.txt", [1, 2])
    (tmp_path / "RUL_FD001.txt").write_text("7\n")
    assert load_train(tmp_path, "FD001")["rul"].tolist() == [2, 1, 0]
    assert load_test(tmp_path, "FD001")["rul"].tolist() == [8, 7]
