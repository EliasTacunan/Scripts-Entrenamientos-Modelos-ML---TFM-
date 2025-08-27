import os
import json
import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Métrica SMAPE
def smape(y_true, y_pred, eps=1e-6):
    denom = (np.abs(y_true) + np.abs(y_pred)) + eps
    return np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100

# ——— PARÁMETROS ———
# Ruta al dataset
dataset_path = r"D:\MASTER MUTSRC 2024-2025\TFM\Data - CSV\V2\dataset_cluster_kpi_5G_sample.csv"
# Carpeta donde están los artefactos para connected_users
model_dir     = r"C:\Users\Elias Tacunan\OneDrive - UPV\5G - TFM\TFM\Python\Entrenamientos\LSTM_CONNECTED_USERS"
granularities = [15, 30, 60]       # en minutos
horizon_min   = 120                 # horizonte de predicción: 120 min                  # horizonte de predicción: 60 min
top_k_cells   = 20
TARGET        = "connected_users"

# ——— CARGA Y PREPARACIÓN DE DATOS ———
# Lectura y ordenación
df = pd.read_csv(dataset_path, parse_dates=["eventdate"])
df.sort_values("eventdate", inplace=True)
# Selección de celdas más representativas
top_cells = df.groupby("CELL_ID")[TARGET].mean().nlargest(top_k_cells).index
df = df[df["CELL_ID"].isin(top_cells)].copy()

# Filtrado de outliers: eliminamos valores > 3 sigma por celda
stats = df.groupby("CELL_ID")[TARGET].agg(["mean", "std"]).rename(columns={"mean":"mu", "std":"sigma"})
df = df.join(stats, on="CELL_ID")
df = df[np.abs(df[TARGET] - df["mu"]) <= 3 * df["sigma"]].drop(columns=["mu", "sigma"])

# Cortamos el 20% final para test
cutoff_date = df["eventdate"].quantile(0.8)
# Variables cíclicas
df["hour_sin"] = np.sin(2 * np.pi * df["eventdate"].dt.hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["eventdate"].dt.hour / 24)
df["wday_sin"] = np.sin(2 * np.pi * df["eventdate"].dt.dayofweek / 7)
df["wday_cos"] = np.cos(2 * np.pi * df["eventdate"].dt.dayofweek / 7)

# Almacenamiento de métricas y predicciones
enum_metrics = []
pred_dict = {}
real_ser = None

for gran in granularities:
    # Rutas de modelo y artefactos
    mdl_p  = os.path.join(model_dir, f"modelo_LSTM_connected_users_{gran}min_3h.h5")
    meta_p = os.path.join(model_dir, f"metadata_LSTM_{gran}min_3h_connected_users.json")
    scl_p  = os.path.join(model_dir, f"scaler_connected_users_{gran}min.pkl")
    le_p   = os.path.join(model_dir, f"label_encoder_connected_users_{gran}min.pkl")

    # Carga de metadatos, scaler y encoder
    with open(meta_p, "r") as f:
        meta = json.load(f)
    INPUT_LEN, PRED_LEN = meta["INPUT_LEN"], meta["PRED_LEN"]
    FEATURES, tgt_name  = meta["FEATURES"], meta["TARGET"]
    scaler = pickle.load(open(scl_p, "rb"))
    le     = pickle.load(open(le_p, "rb"))

    # Filtrado por granularidad y creación del subconjunto
    df_g = df[df["eventdate"].dt.minute % gran == 0].copy().set_index("eventdate")
    grp = df_g.groupby("CELL_ID")
    
    # Cálculo de features de rolling según metadata
    ma_feat = [f for f in FEATURES if f.endswith("_ma")][0]
    std_feat = [f for f in FEATURES if f.endswith("_std")][0]
    df_g[ma_feat]  = grp[tgt_name].transform(lambda x: x.rolling(INPUT_LEN).mean())
    df_g[std_feat] = grp[tgt_name].transform(lambda x: x.rolling(INPUT_LEN).std())

    # Eliminamos filas con NaN
    df_g.dropna(subset=FEATURES + [tgt_name], inplace=True)
    df_g.reset_index(inplace=True)

    # Codificación y normalización
    df_g["cell_enc"] = le.transform(df_g["CELL_ID"])
    df_g[FEATURES]     = scaler.transform(df_g[FEATURES])

    # Construcción de secuencias
    Xf, Xc, Y, dates = [], [], [], []
    for cell, idxs in df_g.groupby("cell_enc").groups.items():
        arr_f = df_g.loc[idxs, FEATURES].values
        arr_y = df_g.loc[idxs, tgt_name].values
        arr_d = df_g.loc[idxs, "eventdate"].values
        for i in range(len(arr_f) - INPUT_LEN - PRED_LEN + 1):
            Xf.append(arr_f[i : i + INPUT_LEN])
            Xc.append(cell)
            Y.append(arr_y[i + INPUT_LEN : i + INPUT_LEN + PRED_LEN])
            dates.append(arr_d[i + INPUT_LEN])

    Xf = np.array(Xf, dtype=np.float32)
    Xc = np.array(Xc, dtype=np.int32).reshape(-1, 1)
    Y  = np.array(Y, dtype=np.float32)
    dates = np.array(dates)

    # División test
    mask = dates >= np.datetime64(cutoff_date)
    Xf_t, Xc_t = Xf[mask], Xc[mask]
    Y_t, dates_t = Y[mask], dates[mask]

    # Inferencia
    model = load_model(mdl_p)
    Yp = model.predict([Xf_t, Xc_t], batch_size=128, verbose=0)

    if horizon_min % gran != 0:
        print(f"— salto granularidad {gran} min (no divide {horizon_min})")
        continue
    step = horizon_min // gran - 1

    y_true = Y_t[:, step]
    y_hat  = Yp[:, step]

    # Cálculo de métricas con unidades
    mae_val   = mean_absolute_error(y_true, y_hat)
    rmse_val  = np.sqrt(mean_squared_error(y_true, y_hat))
    smape_val = smape(y_true, y_hat)
    enum_metrics.append({
        "granularidad_min": gran,
        "MAE (usuarios)": mae_val,
        "RMSE (usuarios)": rmse_val,
        "SMAPE (%)": smape_val
    })

    # Almacenamos predicciones y real
    idx = pd.to_datetime(dates_t)
    pred_dict[f"Model_Granula_{gran}min"] = pd.Series(y_hat, index=idx)
    if real_ser is None:
        real_ser = pd.Series(y_true, index=idx)

# ——— EXPORTAR MÉTRICAS A EXCEL ———
col_horizon = f"{horizon_min} minutos"
rows = []
for d in enum_metrics:
    gran = d["granularidad_min"]
    for metr, val in [("MAE (usuarios)", d["MAE (usuarios)" ]),
                      ("RMSE (usuarios)", d["RMSE (usuarios)" ]),
                      ("SMAPE (%)", d["SMAPE (%)"]) ]:
        rows.append({
            "Modelo": "LSTM_connected_users",
            "Granularidad (min)": gran,
            "Métrica": metr,
            col_horizon: val
        })

df_out = pd.DataFrame(rows)
output_file = os.path.join(model_dir, f"metrics_connected_users_{horizon_min}min.xlsx")
df_out.to_excel(output_file, index=False)
print(f"✅ Métricas exportadas en: {output_file}")

# ——— AGRUPAR POR TIMESTAMP ———
pred_agg = {k: v.groupby(v.index).mean() for k, v in pred_dict.items()}
real_agg = real_ser.groupby(real_ser.index).mean()
pred_df = pd.DataFrame(pred_agg).loc[real_agg.index]

# ——— GRAFICAR SERIES TEMPORALES ———
plt.figure(figsize=(12, 6))
# Real
plt.plot(real_agg.index, real_agg.values,
         label="REAL", color="#00FFFF", linewidth=2.5)
# Modelos
plt.plot(pred_df.index, pred_df["Model_Granula_15min"],
         label="15 min",
         color="green", linestyle="--", marker="o")
plt.plot(pred_df.index, pred_df["Model_Granula_30min"],
         label="30 min",
         color="orange", linestyle="-.", marker="s")
plt.plot(pred_df.index, pred_df["Model_Granula_60min"],
         label="60 min",
         color="blue", linestyle="-", marker="x")
plt.grid(True)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
plt.xticks(rotation=45, ha="right")
plt.title(f"Valor Real Vs Horizonte de prediccion {horizon_min} min")
plt.xlabel("Fecha")
plt.ylabel(f"{TARGET} (usuarios)")
# Rango de fechas
start = real_agg.index.min().strftime("%Y-%m-%d %H:%M:%S")
end   = real_agg.index.max().strftime("%Y-%m-%d %H:%M:%S")
textstr = f"DATE RANGE:\nTest START: {start}\nTest END:   {end}"
ax = plt.gca()
ax.text(0.95, 0.95, textstr,
        transform=ax.transAxes, fontsize=10,
        verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.7))
plt.legend()
plt.tight_layout()
plt.show()

# ——— BAR PLOT DE MÉTRICAS ———
df_metrics = df_out.pivot(index="Granularidad (min)", columns="Métrica", values=col_horizon)
metrics_list = df_metrics.columns.tolist()
models_list  = df_metrics.index.tolist()
x = np.arange(len(metrics_list))
width = 0.8 / len(models_list)
# Colores iguales a la serie temporal: 15min->green, 30min->orange, 60min->blue
color_map = {15: "green", 30: "orange", 60: "blue"}
plt.figure(figsize=(8, 6))
for i, gran in enumerate(models_list):
    vals = df_metrics.loc[gran, metrics_list].values
    plt.bar(x + i*width, vals, width, label=f"{gran} min", color=color_map.get(gran, 'grey'))

plt.xticks(x + width*(len(models_list)-1)/2, metrics_list)
plt.xlabel('Métrica')
plt.ylabel('Valor métrico')
plt.title(f"Comparativas de metrica por modelo ({horizon_min} min)")
plt.legend(title='Granularidad')
plt.tight_layout()
plt.show()
