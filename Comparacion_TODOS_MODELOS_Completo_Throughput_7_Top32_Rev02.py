import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ─── PARÁMETROS ────────────────────────────────────────────────────────
BASE_DIR            = r"C:\Users\Elias Tacunan\OneDrive - UPV\5G - TFM\TFM\Python\Entrenamientos\LSTM_THROUGHPUT_7"
DATA_PATH           = r"D:\MASTER MUTSRC 2024-2025\TFM\Data - CSV\V2\dataset_cluster_kpi_5G_sample.csv"
LSTM_MODEL_PATH     = BASE_DIR + r"\modelo_LSTM_throughput7_SinOutliers_15min_3h.h5"
SCALER_15MIN_PATH   = BASE_DIR + r"\scaler_SinOutliers_15min.pkl"
ENC_15MIN_PATH      = BASE_DIR + r"\label_encoder_SinOutliers_15min.pkl"
XGB_MODEL_PATH      = BASE_DIR + r"\XGB_model_multisalida_15min_3h_V01.pkl"
SCALER_XGB_PATH     = BASE_DIR + r"\scaler_XGB_15min_V01.pkl"
ENC_XGB_PATH        = BASE_DIR + r"\label_encoder_XGB_15min_V01.pkl"
SARIMAX_MODEL_PATH  = BASE_DIR + r"\Sarimax_Throughput_7_global_model_false_seasonal.pkl"
HOLT_MODEL_PATH     = BASE_DIR + r"\HoltWinters_Throughput_7_global_model.pkl"

KPI    = "throughput_7"
FEATURES    = ["connected_users","hour_sin","hour_cos","wday_sin","wday_cos","th7_ma","th7_std"]
FEAT_ALL    = ["connected_users"] + FEATURES[1:]

# ─── 1) CARGAR MODELOS Y SCALERS ─────────────────────────────────────
lstm_model = load_model(LSTM_MODEL_PATH)
with open(SCALER_15MIN_PATH, "rb") as f: scaler_lstm = pickle.load(f)
with open(ENC_15MIN_PATH,    "rb") as f: le_lstm     = pickle.load(f)
with open(XGB_MODEL_PATH,    "rb") as f: xgb_model   = pickle.load(f)
with open(SCALER_XGB_PATH,   "rb") as f: scaler_xgb  = pickle.load(f)
with open(ENC_XGB_PATH,      "rb") as f: le_xgb      = pickle.load(f)

# deducir window_len de LSTM
inp = lstm_model.input_shape
window_len = inp[0][1] if isinstance(inp, list) else inp[1]

# ─── 2) LEER DATOS Y PREPROCESAR ────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=["eventdate"]).sort_values("eventdate")
df["hour_sin"] = np.sin(2*np.pi * df["eventdate"].dt.hour   / 24)
df["hour_cos"] = np.cos(2*np.pi * df["eventdate"].dt.hour   / 24)
df["wday_sin"] = np.sin(2*np.pi * df["eventdate"].dt.dayofweek / 7)
df["wday_cos"] = np.cos(2*np.pi * df["eventdate"].dt.dayofweek / 7)
df.set_index("eventdate", inplace=True)
df["th7_ma"]  = df.groupby("CELL_ID")[KPI].transform(lambda x: x.rolling(window_len).mean())
df["th7_std"] = df.groupby("CELL_ID")[KPI].transform(lambda x: x.rolling(window_len).std())
df.reset_index(inplace=True)

# ─── RANGO TOTAL DEL DATASET ─────────────────────────────────────────
ds_min = df["eventdate"].min()
ds_max = df["eventdate"].max()

# ─── 3) SELECCIONAR TOP32 POR MEDIA HISTÓRICA ────────────────────────
cell_means = df.groupby("CELL_ID")[KPI].mean()
top32 = cell_means.nlargest(32).index.tolist()

# preparar estructuras para promedios
models = ["REAL","TELEFONICA","LSTM","XGB","SARIMA","HW"]
series_dict = {m: [] for m in models}
metrics_list = []

# ─── 4) EVALUAR CADA CELDA ───────────────────────────────────────────
for cell_id in top32:
    sub_orig = df[df["CELL_ID"] == cell_id].sort_values("eventdate")
    # filtrar outliers >3σ
    mu, sigma = sub_orig[KPI].mean(), sub_orig[KPI].std()
    sub = sub_orig[np.abs(sub_orig[KPI] - mu) <= 3*sigma].reset_index(drop=True)
    
    # split train/test
    n = len(sub)
    split_idx = int(0.8 * n)
    train_end  = sub.loc[split_idx-1, "eventdate"]
    test_start = train_end + pd.Timedelta(minutes=15)
    test_end   = sub["eventdate"].max()
    
    train_start = sub.loc[0, "eventdate"]
    # Guardar como globales (última celda procesada) para mostrar en gráfico
    train_start_global = train_start
    train_end_global   = train_end
    test_start_global  = test_start
    test_end_global    = test_end


    # SERIES REALES y TELEFÓNICA
    tmp         = sub.set_index("eventdate")
    s_real      = tmp[KPI].loc[~tmp.index.duplicated(keep='first')]
    s_tel       = tmp[f"{KPI}_forecast_15_minutes"].loc[~tmp.index.duplicated(keep='first')]
    s_tel.index = s_tel.index + pd.Timedelta(minutes=15)
    s_tel.name  = "TELEFONICA"
    
    # LSTM
    ci_l     = le_lstm.transform([cell_id])[0]
    Xl, tl   = [], []
    for i in range(window_len, len(sub)):
        win = sub.iloc[i-window_len:i][FEATURES]
        Xl.append(scaler_lstm.transform(win))
        tl.append(sub.loc[i, "eventdate"])
    Xl_arr    = np.array(Xl, dtype=np.float32)
    ci_arr    = np.full((len(Xl_arr),1), ci_l, dtype=np.int32)
    y_lstm    = lstm_model.predict([Xl_arr, ci_arr])[:,0]
    tl        = [t + pd.Timedelta(minutes=15) for t in tl]
    s_lstm    = pd.Series(y_lstm, index=tl, name="LSTM").loc[~pd.Index(tl).duplicated(keep='first')]
    
    # XGB
    ci_x      = le_xgb.transform([cell_id])[0]
    Xx, tx    = [], []
    for i in range(window_len, len(sub)):
        win = sub.iloc[i-window_len:i]
        sc  = scaler_xgb.transform(win[FEAT_ALL])
        feat = [sc[:,0].mean(), sc[:,0].std(), sc[-1,0]] + sc[-1,1:].tolist() + [ci_x]
        Xx.append(feat)
        tx.append(sub.loc[i, "eventdate"])
    Xx_arr    = np.array(Xx, dtype=np.float32)
    y_xgb     = xgb_model.predict(Xx_arr)[:,0]
    tx        = [t + pd.Timedelta(minutes=15) for t in tx]
    s_xgb     = pd.Series(y_xgb, index=tx, name="XGB").loc[~pd.Index(tx).duplicated(keep='first')]
    
    # Calcular media y desviación de la serie real en el periodo de test
    real_mean  = s_real.loc[test_start:test_end].mean()
    real_std   = s_real.loc[test_start:test_end].std()
    # Filtrar outliers en predicción XGB (> 3σ respecto al valor real)
    s_xgb = s_xgb.copy()
    s_xgb[(s_xgb > real_mean + 3*real_std) | (s_xgb < real_mean - 3*real_std)] = np.nan
    
    
    # SARIMA
    with open(SARIMAX_MODEL_PATH, "rb") as f: sar_res = pickle.load(f)
    dsar = sub.set_index("eventdate")[[KPI, "connected_users"]].copy()
    dsar['th7_ma']  = dsar[KPI].rolling(4, 1).mean()
    dsar['th7_std'] = dsar[KPI].rolling(4, 1).std().fillna(0)
    hr = dsar.index.hour + dsar.index.minute/60
    dsar['hour_sin'] = np.sin(2*np.pi * hr / 24)
    dsar['hour_cos'] = np.cos(2*np.pi * hr / 24)
    exog = dsar[['connected_users','th7_ma','th7_std','hour_sin','hour_cos']]
    y_sar = sar_res.predict(start=test_start, end=test_end, exog=exog.loc[test_start:test_end])
    s_sar = pd.Series(y_sar, index=y_sar.index, name="SARIMA").loc[~y_sar.index.duplicated(keep='first')]
    
    # HOLT-WINTERS
    with open(HOLT_MODEL_PATH, "rb") as f: hw_model = pickle.load(f)
    y_hw = hw_model.predict(start=test_start, end=test_end)
    s_hw = pd.Series(y_hw, index=y_hw.index, name="HW").loc[~y_hw.index.duplicated(keep='first')]
    
    # concatenar y filtrar test
    df_all = pd.concat([s_real.rename("REAL"), s_tel, s_lstm, s_xgb, s_sar, s_hw],
                       axis=1).loc[test_start:test_end].dropna()
    
    # acumular series para promedios
    for m in models:
        series_dict[m].append(df_all[m])
    
    # métricas
    for m in ["TELEFONICA","LSTM","XGB","SARIMA","HW"]:
        y_true = df_all["REAL"]
        y_hat  = df_all[m]
        metrics_list.append({
            "Modelo": m,
            "MAE (Mbps)": mean_absolute_error(y_true, y_hat),
            "RMSE (Mbps)": np.sqrt(mean_squared_error(y_true, y_hat)),
            "SMAPE (%)":   np.mean(2*np.abs(y_hat - y_true)/(np.abs(y_hat)+np.abs(y_true))) * 100
        })

# ─── 5) GRÁFICA SERIES PROMEDIO TOP32 ────────────────────────────────
avg_df = pd.DataFrame({
    m: pd.concat(series_dict[m], axis=1).mean(axis=1)
    for m in series_dict
})
plt.figure(figsize=(18,6))
plt.plot(avg_df.index, avg_df['REAL'],       label='REAL',        color='#00FFFF', linewidth=2)
plt.plot(avg_df.index, avg_df['TELEFONICA'], label='TELEFONICA',   color='purple', linestyle=':', marker='d')
plt.plot(avg_df.index, avg_df['HW'],         label='HOLT-WINTERS', color='orange', linestyle='--', marker='o')
plt.plot(avg_df.index, avg_df['SARIMA'],     label='SARIMA',       color='green',  linestyle='-.', marker='s')
plt.plot(avg_df.index, avg_df['XGB'],        label='XGB',          color='red',    linestyle=':', marker='^')
plt.plot(avg_df.index, avg_df['LSTM'],       label='LSTM',         color='blue',   linestyle='-', marker='x')
plt.title(f'Promedio series TEST | Top 32 cells | KPI={KPI}')
plt.xlabel('Fecha')
plt.ylabel(f'{KPI} (Mbps)')
plt.grid(True)
plt.xticks(rotation=45)

# ─── TEXTO CON RANGO DE FECHAS ─────────────────────────────────────
ds_min = df["eventdate"].min().strftime("%Y-%m-%d %H:%M")
ds_max = df["eventdate"].max().strftime("%Y-%m-%d %H:%M")

range_text = (
    f"Dataset Range:\n"
    f"Fecha MIN: {ds_min}\n"
    f"Fecha MAX: {ds_max}\n"
    f"=====================\n"
    f"Train START: {train_start_global.strftime('%Y-%m-%d %H:%M')}\n"
    f"Train END:   {train_end_global.strftime('%Y-%m-%d %H:%M')}\n"
    f"Test START: {test_start_global.strftime('%Y-%m-%d %H:%M')}\n"
    f"Test END:   {test_end_global.strftime('%Y-%m-%d %H:%M')}"
)
plt.gca().text(
    0.01, 0.95, range_text,
    transform=plt.gca().transAxes,
    fontsize=9,
    verticalalignment='top',
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
)

plt.legend()
plt.tight_layout()
plt.show()

# ─── 6) RESUMEN PROMEDIOS Y EXPORTACIÓN ──────────────────────────────
metrics_df = pd.DataFrame(metrics_list)
summary = metrics_df.groupby("Modelo")[["MAE (Mbps)","RMSE (Mbps)","SMAPE (%)"]].mean().reset_index()

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out_path = BASE_DIR + f"\\summary_top32_{ts}.xlsx"
summary.to_excel(out_path, index=False)
print(f"\nResumen exportado a: {out_path}")

# ─── 7) BARPLOT MÉTRICAS PROMEDIO ───────────────────────────────────
colors = {
    "TELEFONICA": "purple",
    "LSTM":       "blue",
    "XGB":        "red",
    "SARIMA":     "green",
    "HW":         "orange"
}
metrics = ["MAE (Mbps)", "RMSE (Mbps)", "SMAPE (%)"]
x = np.arange(len(metrics))
width = 0.15

plt.figure(figsize=(10,6))
for i, m in enumerate(summary["Modelo"]):
    vals = summary.loc[summary["Modelo"]==m, metrics].values.flatten()
    plt.bar(x + (i-2)*width, vals, width=width, label=m, color=colors[m])
plt.xticks(x, metrics)
plt.ylabel('Valor')
plt.title(f'Métricas Promedio | Top 32 cells | KPI={KPI}')
plt.legend()
plt.tight_layout()
plt.show()






