import pandas as pd
import numpy as np

CAT_COLS = ["merchant","category","gender"]
FEAT_COLS = ["merchant","category","amt","distance","hour","day","month","gender"]

def fit_maps(train):
    return {c: {v:i for i,v in enumerate(sorted(train[c].astype(str).unique()))}
            for c in CAT_COLS}

def transform(frame, maps):
    x = frame[FEAT_COLS].copy()
    if x.empty or x.isna().any().any():
        raise ValueError("Supply complete transaction rows.")
    for c in CAT_COLS:
        x[c] = x[c].astype(str).map(maps[c]).fillna(-1).astype('int32')
    for c in set(FEAT_COLS)-set(CAT_COLS):
        x[c] = pd.to_numeric(x[c], errors='raise')
        if not np.isfinite(x[c]).all() or (x[c]<0).any():
            raise ValueError(f"Invalid {c}")
    for c, low, high in [('hour',0,23),('day',1,31),('month',1,12)]:
        if not (x[c].between(low,high) & (x[c]%1==0)).all():
            raise ValueError(f"Invalid {c}")
    return x
