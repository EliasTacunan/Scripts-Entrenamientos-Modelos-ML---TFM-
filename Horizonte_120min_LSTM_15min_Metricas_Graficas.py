import os
import json
import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ——— MÉTRICAS ———
def smape(y_true, y_pred, eps=1e-6):
    denom = (np.abs(y_true) + np.abs(y_pred)) + eps
    return np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100

# ——— PARÁMETROS ———
dataset_path  = r"D:\MASTER MUTSRC 2024-2025\TFM\Data - CSV\V2\dataset_cluster_kpi_5G_sample.csv"
model_dir     = r"C:\Users\Elias Tacunan\OneDrive - UPV\5G - TFM\TFM\Python\Entrenamientos\LSTM"
granularities = [15, 30, 60]       
horizon_min   = 120                 # cambia a 120 o 180 según necesites
top_k_cells   = 20

# ——— CARGA Y PREPARACIÓN ———
df = pd.read_csv(dataset_path, parse_dates=["eventdate"])
df.sort_values("eventdate", inplace=True)
top_cells = df.groupby("CELL_ID")["throughput_7"].mean().nlargest(top_k_cells).index
df = df[df["CELL_ID"].isin(top_cells)].copy()
cutoff_date = df["eventdate"].quantile(0.8)
# cíclicas horarias y diarias
df["hour_sin"] = np.sin(2*np.pi*df["eventdate"].dt.hour/24)
df["hour_cos"] = np.cos(2*np.pi*df["eventdate"].dt.hour/24)
df["wday_sin"] = np.sin(2*np.pi*df["eventdate"].dt.dayofweek/7)
df["wday_cos"] = np.cos(2*np.pi*df["eventdate"].dt.dayofweek/7)

metrics   = []
pred_dict = {}
real_ser  = None

for gran in granularities:
    # rutas de modelo y artefactos
    mdl_p  = os.path.join(model_dir, f"modelo_LSTM_throughput7_{gran}min_3h.h5")
    meta_p = os.path.join(model_dir, f"metadata_LSTM_{gran}min_3h.json")
    scl_p  = os.path.join(model_dir, f"scaler_{gran}min.pkl")
    le_p   = os.path.join(model_dir, f"label_encoder_{gran}min.pkl")

    # cargamos metadatos, scaler y encoder
    with open(meta_p, "r") as f: meta = json.load(f)
    INPUT_LEN, PRED_LEN = meta["INPUT_LEN"], meta["PRED_LEN"]
    FEATURES, TARGET   = meta["FEATURES"], meta["TARGET"]
    scaler = pickle.load(open(scl_p, "rb"))
    le     = pickle.load(open(le_p, "rb"))

    # filtrado por granularidad
    df_g = df[df["eventdate"].dt.minute % gran == 0].copy().set_index("eventdate")
    grp  = df_g.groupby("CELL_ID")
    df_g["th7_ma"]  = grp["throughput_7"].transform(lambda x: x.rolling(INPUT_LEN).mean())
    df_g["th7_std"] = grp["throughput_7"].transform(lambda x: x.rolling(INPUT_LEN).std())
    df_g.dropna(subset=FEATURES+[TARGET], inplace=True)
    df_g.reset_index(inplace=True)

    # codificar y normalizar
    df_g["cell_enc"] = le.transform(df_g["CELL_ID"])
    df_g[FEATURES]   = scaler.transform(df_g[FEATURES])

    # construir secuencias
    Xf, Xc, Y, dates = [], [], [], []
    for cell, idxs in df_g.groupby("cell_enc").groups.items():
        arr_f = df_g.loc[idxs, FEATURES].values
        arr_y = df_g.loc[idxs, TARGET].values
        arr_d = df_g.loc[idxs, "eventdate"].values
        for i in range(len(arr_f) - INPUT_LEN - PRED_LEN + 1):
            Xf.append(arr_f[i : i + INPUT_LEN])
            Xc.append(cell)
            Y.append(arr_y[i + INPUT_LEN : i + INPUT_LEN + PRED_LEN])
            dates.append(arr_d[i + INPUT_LEN])

    Xf = np.array(Xf, dtype=np.float32)
    Xc = np.array(Xc, dtype=np.int32).reshape(-1,1)
    Y  = np.array(Y, dtype=np.float32)
    dates = np.array(dates)

    # mantenemos solo el 20% final del tiempo
    mask = dates >= np.datetime64(cutoff_date)
    Xf_t, Xc_t = Xf[mask], Xc[mask]
    Y_t, dates_t = Y[mask], dates[mask]

    # inferencia
    model = load_model(mdl_p)
    Yp = model.predict([Xf_t, Xc_t], batch_size=128, verbose=0)

    if horizon_min % gran != 0:
        print(f"— salto granularidad {gran} min (no divide {horizon_min})")
        continue
    step = horizon_min // gran - 1

    y_true = Y_t[:, step]
    y_hat  = Yp[:, step]

    metrics.append({
        "granularidad_min": gran,
        "MAE": mean_absolute_error(y_true, y_hat),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_hat)),
        "SMAPE": smape(y_true, y_hat)
    })

    idx = pd.to_datetime(dates_t)
    pred_dict[f"Model_Granula_{gran}min"] = pd.Series(y_hat, index=idx)
    if real_ser is None:
        real_ser = pd.Series(y_true, index=idx)

# ——— EXPORTAR EXCEL EN FORMATO PLANTILLA ———
# Construimos el DataFrame de salida según la estructura del template
col_horizon = f"{horizon_min} minutos"
rows = []
for d in metrics:
    gran = d["granularidad_min"]
    for metr in ["MAE", "RMSE", "SMAPE"]:
        rows.append({
            "Modelo": "LSTM",
            "Granularidad (min)": gran,
            "Metrica": metr,
            col_horizon: d[metr]
        })

df_out = pd.DataFrame(rows)
output_file = os.path.join(model_dir, f"metrics_{horizon_min}min.xlsx")
try:
    df_out.to_excel(output_file,
                    sheet_name="Prediccion_Horizontes",
                    index=False)
    print(f"✅ Exportado Excel con formato de plantilla en:\n   {output_file}")
except PermissionError:
    print(f"❌ No puedo escribir en '{output_file}'. ¿Lo tienes abierto?")


# ——— AGRUPAR POR TIMESTAMP PARA ÍNDICES ÚNICOS ———
pred_agg = {k: v.groupby(v.index).mean() for k, v in pred_dict.items()}
real_agg = real_ser.groupby(real_ser.index).mean()
# reindex + dropna para quedarnos solo con fechas comunes
pred_df = pd.DataFrame(pred_agg).reindex(real_agg.index).dropna()

# ——— GRAFICAR ———
plt.figure(figsize=(12, 6))
# Real
plt.plot(real_agg.index, real_agg.values,
         label="REAL", color="#00FFFF", linewidth=2.5)
# Modelos
plt.plot(pred_df.index, pred_df["Model_Granula_15min"],
         label="Model_Granula_15min",
         color="green", linestyle="--", marker="o")
plt.plot(pred_df.index, pred_df["Model_Granula_30min"],
         label="Model_Granula_30min",
         color="orange", linestyle="-.", marker="s")
plt.plot(pred_df.index, pred_df["Model_Granula_60min"],
         label="Model_Granula_60min",
         color="blue", linestyle="-", marker="x")

plt.grid(True)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
plt.xticks(rotation=45, ha="right")
plt.title(f"Valor Real Vs Horizonte de prediccion {horizon_min} minutos")
plt.xlabel("Fecha")
plt.ylabel("throughput_7")

# ——— BLOQUE DE TEXTO CON RANGO DE FECHAS ———
test_start = real_agg.index.min().strftime("%Y-%m-%d %H:%M:%S")
test_end   = real_agg.index.max().strftime("%Y-%m-%d %H:%M:%S")
textstr = (
    f"DATE RANGE:\n"
    f"Test START: {test_start}\n"
    f"Test END:   {test_end}"
)
ax = plt.gca()
ax.text(
    0.95, 0.95, textstr,
    transform=ax.transAxes,
    fontsize=10,
    verticalalignment='top',
    horizontalalignment='right',
    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.7)
)
plt.legend()
plt.tight_layout()
plt.show()

# ——— BAR PLOT AGRUPADO POR MÉTRICA ———
import numpy as np
import matplotlib.pyplot as plt

# Asumiendo que df_metrics está definido tal que:
# índice = ['15 min', '30 min', '60 min']
# columnas = ['MAE', 'RMSE', 'SMAPE']

metrics = ['MAE', 'RMSE', 'SMAPE']
models  = df_metrics.index.tolist()
n_metrics = len(metrics)
n_models  = len(models)
x = np.arange(n_metrics)  # ubicaciones de grupos
width = 0.8 / n_models    # ancho de cada barra

plt.figure(figsize=(8, 6))
for i, model in enumerate(models):
    vals = df_metrics.loc[model, metrics].values
    plt.bar(x + i*width, vals, width, label=model)

plt.xticks(x + width*(n_models-1)/2, metrics)
plt.xlabel('Métrica')
plt.ylabel('Valor')
plt.title(f'Comparativa de métricas por modelo ({horizon_min} min)')
plt.legend(title='Modelo')
plt.tight_layout()
plt.show()

