import time
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, RepeatVector, Concatenate, LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import json

# 1️⃣ PARÁMETROS GENERALES
CSV_FILE   = r"D:\MASTER MUTSRC 2024-2025\TFM\Data - CSV\V2\Particiones CSV\dataset_peak_hours.csv"
TARGET     = "connected_users"        # Ahora predecimos usuarios conectados
CELL_COL   = "CELL_ID"
KPIS       = ["throughput_7"]         # Como entrada usamos throughput_7
INPUT_LEN  = 48      # 12h * 4 (4 muestras cada 15')
PRED_LEN   = 12      # 3h * 4 (4 muestras cada 15')
BATCH_SIZE = 64
EPOCHS     = 20

# 2️⃣ CARGA Y PREPROCESADO
df = pd.read_csv(
    CSV_FILE,
    parse_dates=["eventdate"],
    infer_datetime_format=True
)
df.sort_values("eventdate", inplace=True)
df.reset_index(drop=True, inplace=True)
df.dropna(subset=KPIS + [CELL_COL, TARGET], inplace=True)

# ——— Filtrado de outliers: eliminar filas donde 'connected_users' supere mean + 3*std de toda la serie ———
cu_mean = df[TARGET].mean()
cu_std  = df[TARGET].std()
threshold = cu_mean + 3 * cu_std
df = df[df[TARGET] <= threshold]
# —————————————————————————————————————————————————————————————————————————————————————————————

# Variables cíclicas
df["hour_sin"] = np.sin(2 * np.pi * df["eventdate"].dt.hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["eventdate"].dt.hour / 24)
df["wday_sin"] = np.sin(2 * np.pi * df["eventdate"].dt.dayofweek / 7)
df["wday_cos"] = np.cos(2 * np.pi * df["eventdate"].dt.dayofweek / 7)

# Estadísticas rolling por célula sobre el target: connected_users
df.set_index("eventdate", inplace=True)
gr = df.groupby(CELL_COL)
df["cu_ma"]  = gr[TARGET].transform(lambda x: x.rolling(INPUT_LEN).mean())
df["cu_std"] = gr[TARGET].transform(lambda x: x.rolling(INPUT_LEN).std())

# Definimos las características combinando KPI de entrada y stats del target
FEATURES = KPIS + ["hour_sin", "hour_cos", "wday_sin", "wday_cos", "cu_ma", "cu_std"]
df.dropna(subset=FEATURES + [CELL_COL], inplace=True)

# 3️⃣ ENCODE CELL_ID (después de limpieza final)
le = LabelEncoder()
df["cell_enc"] = le.fit_transform(df[CELL_COL])
n_cells = df["cell_enc"].nunique()

# 4️⃣ NORMALIZACIÓN
scaler = MinMaxScaler()
df[FEATURES] = scaler.fit_transform(df[FEATURES])
with open("scaler_connected_users_Horas_Pico_REV02_15min.pkl", "wb") as f:
    pickle.dump(scaler, f)

# 5️⃣ GENERACIÓN DE SECUENCIAS
X_feat, X_cell, Y = [], [], []
df = df.reset_index()

for cell, idxs in df.groupby("cell_enc").groups.items():
    arr = df.loc[idxs, FEATURES].values
    cu_data = df.loc[idxs, TARGET].values  # Objetivo connected_users
    for i in range(len(arr) - INPUT_LEN - PRED_LEN + 1):
        X_feat.append(arr[i : i + INPUT_LEN])
        X_cell.append(cell)
        Y.append(cu_data[i + INPUT_LEN : i + INPUT_LEN + PRED_LEN])

X_feat = np.array(X_feat, dtype=np.float32)
X_cell = np.array(X_cell, dtype=np.int32).reshape(-1, 1)
Y      = np.array(Y, dtype=np.float32)

print("✔️ Tamaño de X_feat:", X_feat.shape)
print("✔️ Tamaño de Y     :", Y.shape)

if X_feat.shape[0] == 0:
    raise ValueError("❌ No se generaron secuencias. Revisa INPUT_LEN y/o PRED_LEN.")

# 6️⃣ SPLIT EN TRAIN/TEST
split = int(0.8 * len(X_feat))
Xf_train, Xf_test = X_feat[:split], X_feat[split:]
Xc_train, Xc_test = X_cell[:split], X_cell[split:]
Y_train, Y_test   = Y[:split],      Y[split:]

# 7️⃣ DEFINICIÓN DEL MODELO
feat_in = Input(shape=(INPUT_LEN, Xf_train.shape[2]), name="feat_in")
cell_in = Input(shape=(1,), name="cell_in")
emb     = Embedding(input_dim=n_cells, output_dim=8)(cell_in)
emb     = tf.squeeze(emb, axis=1)
emb_rep = RepeatVector(INPUT_LEN)(emb)
x       = Concatenate()([feat_in, emb_rep])
x       = LSTM(64, activation="tanh")(x)
out     = Dense(PRED_LEN, name="out")(x)

model = Model([feat_in, cell_in], out)
model.compile(optimizer="adam", loss="mse")
model.summary()

# 8️⃣ ENTRENAMIENTO Y GUARDADO
es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
start = time.time()
history = model.fit(
    [Xf_train, Xc_train], Y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[es],
    verbose=1
)
train_time = time.time() - start

# Guardar modelo
model.save("modelo_LSTM_connected_users_Horas_Pico_15min_REV02_3h.h5")
print(f"✅ Modelo guardado correctamente. Tiempo de entrenamiento: {train_time:.2f} s")

# Guardar el LabelEncoder
with open("label_encoder_connected_users_Horas_Pico_REV02_15min.pkl", "wb") as f:
    pickle.dump(le, f)
print("✅ LabelEncoder guardado como 'label_encoder_Horas_Pico_REV02_15min.pkl'")

# Guardar los metadatos del modelo
metadata = {
    "INPUT_LEN": INPUT_LEN,
    "PRED_LEN": PRED_LEN,
    "GRANULARIDAD_MINUTOS": 15,
    "FEATURES": FEATURES,
    "TARGET": TARGET
}
with open("metadata_LSTM_15min_3h_Horas_Pico_REV02_connected_users.json", "w") as f:
    json.dump(metadata, f, indent=4)
print("✅ Metadatos guardados como 'metadata_LSTM_15min_3h_Horas_Pico_REV02_connected_users.json'")
