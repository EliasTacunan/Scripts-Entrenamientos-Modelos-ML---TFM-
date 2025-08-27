import os
import numpy as np
import pandas as pd
import pickle
import time
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# 📌 Parámetros
CSV_FILE   = r"D:\MASTER MUTSRC 2024-2025\TFM\Data - CSV\V2\dataset_cluster_kpi_5G_sample.csv"
TARGET     = "throughput_7"
CELL_COL   = "CELL_ID"
KPIS       = ["connected_users"]
INPUT_LEN  = 48     # 12 horas * 4 (15min)
PRED_LEN   = 12     # 3 horas * 4 (15min)
FEATURES_CYCLE = ["hour_sin", "hour_cos", "wday_sin", "wday_cos", "th7_ma", "th7_std"]
FEATURES_ALL = KPIS + FEATURES_CYCLE

# 📥 Carga y ordenado
df = pd.read_csv(CSV_FILE, parse_dates=["eventdate"])
df.sort_values("eventdate", inplace=True)
df.dropna(subset=KPIS + [CELL_COL], inplace=True)

# 🧠 Features cíclicas
df["hour_sin"] = np.sin(2 * np.pi * df["eventdate"].dt.hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["eventdate"].dt.hour / 24)
df["wday_sin"] = np.sin(2 * np.pi * df["eventdate"].dt.dayofweek / 7)
df["wday_cos"] = np.cos(2 * np.pi * df["eventdate"].dt.dayofweek / 7)

# 📈 Rolling stats
df.set_index("eventdate", inplace=True)
df["th7_ma"]  = df.groupby(CELL_COL)[TARGET].transform(lambda x: x.rolling(INPUT_LEN).mean())
df["th7_std"] = df.groupby(CELL_COL)[TARGET].transform(lambda x: x.rolling(INPUT_LEN).std())
df.dropna(subset=FEATURES_ALL + [CELL_COL], inplace=True)
df.reset_index(inplace=True)

# 🔠 Codificación y escalado
le = LabelEncoder()
df["cell_enc"] = le.fit_transform(df[CELL_COL])
scaler = MinMaxScaler()
df[FEATURES_ALL] = scaler.fit_transform(df[FEATURES_ALL])

# 💾 Guardar encoder y scaler
with open("scaler_XGB_15min_V01.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("label_encoder_XGB_15min_V01.pkl", "wb") as f:
    pickle.dump(le, f)

# 🧪 Generar X, Y
X, Y = [], []
for cell_id, group in df.groupby("cell_enc"):
    group = group.reset_index(drop=True)
    for i in range(len(group) - INPUT_LEN - PRED_LEN + 1):
        seq = group.iloc[i:i+INPUT_LEN]
        target = group.iloc[i+INPUT_LEN:i+INPUT_LEN+PRED_LEN][TARGET].values

        feat = []
        for kpi in KPIS:
            values = seq[kpi].values
            feat += [np.mean(values), np.std(values), values[-1]]

        feat += seq.iloc[-1][FEATURES_CYCLE].tolist()
        feat += [cell_id]
        X.append(feat)
        Y.append(target)

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.float32)

# ✂️ División train/test igual que en LSTM
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
Y_train, Y_test = Y[:split], Y[split:]

# 🧠 Entrenamiento del modelo multisalida
start_time = time.time()
model = MultiOutputRegressor(
    XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, verbosity=0)
)
model.fit(X_train, Y_train)

end_time = time.time()
print(f"⏱️ Tiempo de entrenamiento: {end_time - start_time:.2f} segundos")

# 💾 Guardar modelo
with open("XGB_model_multisalida_15min_3h_V01.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Modelo XGBoost multisalida entrenado y guardado.")
print(f"✔️ X_test shape: {X_test.shape}")
print(f"✔️ Y_test shape: {Y_test.shape}")
