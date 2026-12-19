import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error

NUMERIC = [
    "TH_K", "TC_K", "pressure_MPa", "rpm",
    "k_mean_W_mK", "cp_mean_J_kgK", "rho_mean_kg_m3"
]
CATEGORICAL = ["engine_type", "working_gas", "regenerator_type"]
TARGET = "efficiency_pct"
REQUIRED = NUMERIC + CATEGORICAL + [TARGET, "source"]

def train_and_predict(data, current):
    missing = [c for c in REQUIRED if c not in data.columns]
    if missing:
        return {"ok": False, "message": "CSV에 필요한 열이 없습니다: " + ", ".join(missing)}

    df = data[REQUIRED].copy()
    for col in NUMERIC + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED)
    df = df[(df[TARGET] >= 0) & (df[TARGET] <= 100)]
    if len(df) < 10:
        return {"ok": False, "message": f"유효한 실험 데이터가 {len(df)}행입니다. 최소 10행이 필요합니다."}
    if df["source"].nunique() < 3:
        return {"ok": False, "message": "서로 다른 논문·실험 출처가 최소 3개 필요합니다. 같은 논문의 행을 무작위로 나누면 검증 성능이 과대평가될 수 있습니다."}

    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    groups = df["source"].astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    if len(set(groups.iloc[train_idx])) < 2 or len(test_idx) < 2:
        return {"ok": False, "message": "출처별 분할 검증을 구성하기에 데이터가 부족합니다."}

    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), CATEGORICAL)
    ])
    model = Pipeline([
        ("prep", preprocess),
        ("rf", RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2))
    ])
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    pred_test = model.predict(X.iloc[test_idx])
    mae = float(mean_absolute_error(y.iloc[test_idx], pred_test))

    required_current = NUMERIC + CATEGORICAL
    if any(current.get(k) is None or (isinstance(current.get(k), float) and np.isnan(current.get(k))) for k in NUMERIC):
        return {"ok": False, "message": "예측하려면 부품 재료 물성값(열전도율·비열·밀도)을 조사하고 승인해야 합니다."}
    row = pd.DataFrame([{k: current[k] for k in required_current}])
    prediction = float(model.predict(row)[0])
    note = (
        f"검증은 논문 출처(source)를 기준으로 분리했습니다. MAE는 분리된 검증 자료에서의 평균 절대 오차이며, "
        f"자료 수와 논문 구성에 따라 크게 달라질 수 있습니다. 현재 모델은 등록된 부품 물성의 단순 평균을 사용합니다."
    )
    return {"ok": True, "prediction": float(np.clip(prediction, 0, 100)), "mae": mae, "note": note}
