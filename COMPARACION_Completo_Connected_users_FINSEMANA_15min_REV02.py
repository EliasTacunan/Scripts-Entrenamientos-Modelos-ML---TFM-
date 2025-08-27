import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ─── PARÁMETROS ────────────────────────────────────────────────────────
# Dataset fines de semana
data_path = r"D:\MASTER MUTSRC 2024-2025\TFM\Data - CSV\V2\Particiones CSV\dataset_weekends.csv"
models = {
    'LSTM_Model_General_15min': 'modelo_LSTM_connected_users_SinOutliers_15min_3h.h5',
    'LSTM_Model_Weekends_15min': 'modelo_LSTM_connected_users_FINSEMANA_15min_REV02_3h.h5'
}
scalers = {
    'LSTM_Model_General_15min': 'scaler_connected_users_SinOutliers_15min.pkl',
    'LSTM_Model_Weekends_15min': 'scaler_connected_users_FINSEMANA_REV02_15min.pkl'
}
encoders = {
    'LSTM_Model_General_15min': 'label_encoder_connected_users_SinOutliers_15min.pkl',
    'LSTM_Model_Weekends_15min': 'label_encoder_connected_users_FINSEMANA_REV02_15min.pkl'
}
kpi = 'connected_users'
# Features: throughput_7, variables cíclicas y estadísticas móviles de connected_users
features = ['throughput_7', 'hour_sin', 'hour_cos', 'wday_sin', 'wday_cos', 'cu_ma', 'cu_std']
top_n = 32

# Colores por modelo
colors = {
    'LSTM_Model_General_15min': 'green',
    'LSTM_Model_Weekends_15min': 'orange'
}

# ─── 1) CARGAR CSV y PREPROCESADO COMÚN ─────────────────────────────────
df = pd.read_csv(data_path, parse_dates=['eventdate'])
df.sort_values('eventdate', inplace=True)
# Variables cíclicas
df['hour_sin'] = np.sin(2 * np.pi * df['eventdate'].dt.hour / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['eventdate'].dt.hour / 24)
df['wday_sin'] = np.sin(2 * np.pi * df['eventdate'].dt.dayofweek / 7)
df['wday_cos'] = np.cos(2 * np.pi * df['eventdate'].dt.dayofweek / 7)

# Rolling stats de connected_users (cu)
df.set_index('eventdate', inplace=True)
window_len = 12  # 3h de datos
df['cu_ma'] = df.groupby('CELL_ID')[kpi].transform(lambda x: x.rolling(window_len).mean())
df['cu_std'] = df.groupby('CELL_ID')[kpi].transform(lambda x: x.rolling(window_len).std())
df.reset_index(inplace=True)

# Eliminar outliers > cu_ma + 3*cu_std
mask = df[kpi] <= (df['cu_ma'] + 3 * df['cu_std'])
df = df.loc[mask].copy()

# Seleccionar top N celdas por media de KPI
top_cells = df.groupby('CELL_ID')[kpi].mean().nlargest(top_n).index.tolist()

# Definir periodo de test usando la primera celda
df0 = df[df['CELL_ID'] == top_cells[0]].copy()
split = int(len(df0) * 0.8)
train_end = df0.iloc[split - 1]['eventdate']
test_start = train_end + pd.Timedelta(minutes=15)
test_end = df['eventdate'].max()

# ─── Función para generar serie de predicción ───────────────────────────
def generar_serie(model_key, df_cell):
    model = load_model(models[model_key])
    win_len = model.input_shape[1] if not isinstance(model.input_shape, list) else model.input_shape[0][1]
    scaler = pickle.load(open(scalers[model_key], 'rb'))
    encoder = pickle.load(open(encoders[model_key], 'rb'))
    cid = df_cell['CELL_ID'].iloc[0]
    enc_val = encoder.transform([cid])[0]
    X, times = [], []
    for i in range(win_len, len(df_cell)):
        seq = df_cell.iloc[i-win_len:i]
        feats = scaler.transform(seq[features])
        X.append(feats)
        times.append(df_cell.iloc[i]['eventdate'])
    X = np.array(X, dtype=np.float32)
    ci = np.full((len(X), 1), enc_val, dtype=np.int32)
    preds = model.predict([X, ci])[:, 0]
    series = pd.Series(preds, index=pd.to_datetime(times) + pd.Timedelta(minutes=15))
    s = series.loc[test_start:test_end]
    return s[~s.index.duplicated(keep='first')]

# ─── Calcular series y métricas por celda ───────────────────────────────
real_dict, pred_dict = {}, {m: {} for m in models}
error_list = []
for cell in top_cells:
    df_cell = df[df['CELL_ID'] == cell].sort_values('eventdate')
    s_real = df_cell.set_index('eventdate')[kpi].loc[test_start:test_end]
    s_real = s_real[~s_real.index.duplicated(keep='first')]
    real_dict[cell] = s_real
    for m in models:
        s_pred = generar_serie(m, df_cell)
        pred_dict[m][cell] = s_pred
        common = s_real.index.intersection(s_pred.index)
        y_true = s_real.loc[common]
        y_hat = s_pred.loc[common]
        mae = mean_absolute_error(y_true, y_hat)
        rmse = np.sqrt(mean_squared_error(y_true, y_hat))
        smape = (2 * np.abs(y_hat - y_true) / (np.abs(y_hat) + np.abs(y_true))).mean() * 100
        error_list.append([cell, m, mae, rmse, smape])

# ─── DataFrame de errores y resumen con unidades ─────────────────────────
df_errors = pd.DataFrame(error_list, columns=['CELL_ID','Modelo','MAE','RMSE','SMAPE'])
df_summary = df_errors.groupby('Modelo')[['MAE','RMSE','SMAPE']].mean().reset_index()
# Agregar unidades a nombres de columnas
df_summary.rename(columns={
    'MAE': 'MAE (usuarios)',
    'RMSE': 'RMSE (usuarios)',
    'SMAPE': 'SMAPE (%)'
}, inplace=True)
# Exportar métricas promedio con unidades
out_file = f"metrics_top{top_n}_{datetime.now():%Y%m%d_%H%M%S}_with_units.xlsx"
df_summary.to_excel(out_file, index=False)
print(f"Métricas promedio guardadas en: {out_file}")

# ─── Series promedio en test ────────────────────────────────────────────
time_idx = sorted(real_dict[top_cells[0]].index)
df_real = pd.DataFrame(real_dict).reindex(time_idx)
real_avg = df_real.mean(axis=1)
pred_avg = {m: pd.DataFrame(pred_dict[m]).reindex(time_idx).mean(axis=1) for m in models}

# ─── Graficar series promedio ─────────────────────────────────────────
plt.figure(figsize=(18,6))
plt.plot(
    time_idx,
    real_avg,
    label='REAL_AVG',
    color="#00FFFF",
    linewidth=2.5
)
for m in models:
    plt.plot(
        time_idx,
        pred_avg[m],
        label=m,
        color=colors[m],
        linestyle="--" if m=='LSTM_Model_General_15min' else "-",
        marker="o" if m=='LSTM_Model_General_15min' else "x"
    )
plt.title(f"Valor real vs Test Modelos KPI={kpi}")
plt.xlabel('Fecha')
plt.ylabel(f"{kpi} (usuarios)")
textstr = f"Date Range:\nTest START: {test_start}\nTest END:   {test_end}"
plt.gca().text(
    0.95,
    0.95,
    textstr,
    transform=plt.gca().transAxes,
    fontsize=10,
    verticalalignment='top',
    horizontalalignment='right',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray')
)
plt.grid(True)
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# ─── Graficar métricas promedio ────────────────────────────────────────
metrics_keys = ['MAE (usuarios)', 'RMSE (usuarios)', 'SMAPE (%)']
idx = np.arange(len(metrics_keys))
width = 0.35
plt.figure(figsize=(10,6))
for i, m in enumerate(df_summary['Modelo']):
    vals = df_summary[df_summary['Modelo'] == m][metrics_keys].values.flatten()
    plt.bar(
        idx + (i - 0.5) * width,
        vals,
        width,
        label=m,
        color=colors[m]
    )
plt.xticks(idx, metrics_keys)
plt.ylabel('Valor')
plt.title("Comparativa de métricas por Modelo")
plt.legend()
plt.tight_layout()
plt.show()
