"""Load the C-MAPSS text files and attach the answer (remaining useful life)."""
from pathlib import Path

import numpy as np
import pandas as pd

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SETTINGS = ["setting1", "setting2", "setting3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["engine", "cycle", *SETTINGS, *SENSORS]

# A healthy engine shows no wear, so its sensors cannot say whether it has 180
# or 280 cycles left. The target is therefore held at 125 until wear can show.
RUL_CAP = 125


def read_table(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def load_train(data_dir, subset):
    """Engines run until they fail, so the last cycle of each has 0 cycles left."""
    df = read_table(Path(data_dir) / f"train_{subset}.txt")
    df["rul"] = df.groupby("engine")["cycle"].transform("max") - df["cycle"]
    return df


def load_test(data_dir, subset):
    """Engines are cut off before failure; NASA gives the true life left at the cut."""
    df = read_table(Path(data_dir) / f"test_{subset}.txt")
    left = pd.read_csv(Path(data_dir) / f"RUL_{subset}.txt", header=None)[0]
    left.index = np.arange(1, len(left) + 1)
    if set(left.index) != set(df["engine"]):
        raise ValueError(f"{subset}: test engines and RUL file do not match")
    last = df.groupby("engine")["cycle"].transform("max")
    df["rul"] = last - df["cycle"] + df["engine"].map(left)
    return df
