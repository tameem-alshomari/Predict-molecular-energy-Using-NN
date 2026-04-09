import pandas as pd
import numpy as np

FEATURES = ["mu", "alpha", "homo", "lumo", "zpve"]
TARGET = "u0"

def load_data():
    df = pd.read_csv("data/qm9.csv")
    df = df.select_dtypes(include=[np.number]).dropna()

    if TARGET not in df.columns:
        raise ValueError(f"{TARGET} not found in dataset!")

    X = df[FEATURES].values.astype(np.float32)
    y = df[TARGET].values.astype(np.float32)

    return X, y