import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ─── PARÁMETROS ────────────────────────────────────────────────────────
# Nuevo dataset de fines de semana
DATA_PATH = r"D:\MASTER MUTSRC 2024-2025\TFM\Data - CSV\V2\Particiones CSV\dataset_weekends.csv"
MODELS = {
    'LSTM_Model_General_15min': 'modelo_LSTM_throughput7_SinOutliers_15min_3h.h5',
    'LSTM_Model_Weekends_15min': 'modelo_LSTM_Weekends_REV02_throughput7_15min_3h.h5'
}
SCALERS = {
    'LSTM_Model_General_15min': 'scaler_SinOutliers_15min.pkl',
    'LSTM_Model_Weekends_15min': 'scaler_Weekends_REV02_15min.pkl'
}
ENCODERS = {
    'LSTM_Model_General_15min': 'label_encoder_SinOutliers_15min.pkl',
    'LSTM_Model_Weekends_15min': 'label_encoder_Weekends_REV02_15min.pkl'
}
KPI = 'throughput_7'
FEATURES = ['connected_users', 'hour_sin', 'hour_cos', 'wday_sin', 'wday_cos', 'th7_ma', 'th7_std']
TOP_N = 32

# ─── 1) CARGAR CSV y PREPROCESADO COMÚN ─────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=['eventdate'])
df.sort_values('eventdate', inplace=True)

# Eliminar outliers: valores de KPI mayores a media + 3*desviación estándar
mean_kpi = df[KPI].mean()
std_kpi = df[KPI].std()
df = df[df[KPI] <= mean_kpi + 3 * std_kpi]

# Variables cíclicas
df['hour_sin'] = np.sin(2 * np.pi * df['eventdate'].dt.hour / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['eventdate'].dt.hour / 24)
df['wday_sin'] = np.sin(2 * np.pi * df['eventdate'].dt.dayofweek / 7)
df['wday_cos'] = np.cos(2 * np.pi * df['eventdate'].dt.dayofweek / 7)
# Rolling stats
window_len = 12
df.set_index('eventdate', inplace=True)
df['th7_ma'] = df.groupby('CELL_ID')[KPI].transform(lambda x: x.rolling(window_len).mean())
df['th7_std'] = df.groupby('CELL_ID')[KPI].transform(lambda x: x.rolling(window_len).std())
df.reset_index(inplace=True)

# Seleccionar top N celdas por media de KPI
top_cells = df.groupby('CELL_ID')[KPI].mean().nlargest(TOP_N).index.tolist()

# Determinar periodo de test usando la primera celda
df0 = df[df['CELL_ID'] == top_cells[0]].copy()
split = int(len(df0) * 0.8)
train_end = df0.iloc[split - 1]['eventdate']
test_start = train_end + pd.Timedelta(minutes=15)
test_end = df['eventdate'].max()

# ─── Función para generar serie de predicción ───────────────────────────
def generar_serie(model_key, df_cell):
    model = load_model(MODELS[model_key])
    win_len = model.input_shape[1] if not isinstance(model.input_shape, list) else model.input_shape[0][1]
    scaler = pickle.load(open(SCALERS[model_key], 'rb'))
    encoder = pickle.load(open(ENCODERS[model_key], 'rb'))
    cid = df_cell['CELL_ID'].iloc[0]
    enc_val = encoder.transform([cid])[0]
    X, times = [], []
    for i in range(win_len, len(df_cell)):
        X.append(scaler.transform(df_cell.iloc[i-win_len:i][FEATURES]))
        times.append(df_cell.iloc[i]['eventdate'])
    X = np.array(X, dtype=np.float32)
    ci = np.full((len(X), 1), enc_val, dtype=np.int32)
    preds = model.predict([X, ci])[:, 0]
    idx = pd.to_datetime(times) + pd.Timedelta(minutes=15)
    serie = pd.Series(preds, index=idx)
    serie = serie.loc[test_start:test_end]
    return serie[~serie.index.duplicated(keep='first')]

# ─── Calcular series y métricas por celda ───────────────────────────────
real_dict = {}
pred_dict = {m: {} for m in MODELS}
error_list = []
for cell in top_cells:
    df_cell = df[df['CELL_ID'] == cell].sort_values('eventdate')
    # Serie real
    s_real = df_cell.set_index('eventdate')[KPI].loc[test_start:test_end]
    s_real = s_real[~s_real.index.duplicated(keep='first')]
    real_dict[cell] = s_real
    # Predicciones y métricas
    for m in MODELS:
        s_pred = generar_serie(m, df_cell)
        pred_dict[m][cell] = s_pred
        common = s_real.index.intersection(s_pred.index)
        y_true = s_real.loc[common]
        y_hat = s_pred.loc[common]
        mae = mean_absolute_error(y_true, y_hat)
        rmse = np.sqrt(mean_squared_error(y_true, y_hat))
        smape = (2 * np.abs(y_hat - y_true) / (np.abs(y_hat) + np.abs(y_true))).mean() * 100
        error_list.append([cell, m, mae, rmse, smape])

# ─── DataFrame de errores y resumen promedio ─────────────────────────────
df_errors = pd.DataFrame(error_list, columns=['CELL_ID','Modelo','MAE','RMSE','SMAPE'])
# Renombrar con unidades
df_summary = df_errors.groupby('Modelo')[['MAE','RMSE','SMAPE']].mean().reset_index()
df_summary.rename(columns={
    'MAE': 'MAE (Mbps)',
    'RMSE': 'RMSE (Mbps)',
    'SMAPE': 'SMAPE (%)'
}, inplace=True)

# ─── Series promedio en test ────────────────────────────────────────────
time_idx = sorted(real_dict[top_cells[0]].index)
df_real = pd.DataFrame(real_dict).reindex(time_idx)
real_avg = df_real.mean(axis=1)

pred_avg = {}
for m in MODELS:
    df_m = pd.DataFrame(pred_dict[m]).reindex(time_idx)
    pred_avg[m] = df_m.mean(axis=1)

# ─── Guardar métricas promedio ─────────────────────────────────────────
out_file = f"metrics_top{TOP_N}_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
df_summary.to_excel(out_file, index=False)
print(f"Métricas promedio guardadas en: {out_file}")

# ─── Graficar series promedio ─────────────────────────────────────────
plt.figure(figsize=(18,6))
plt.plot(time_idx, real_avg, label='REAL_AVG', color="#00FFFF", linewidth=2.5)
plt.plot(time_idx, pred_avg['LSTM_Model_General_15min'], label='LSTM_Model_General_15min', color="green", linestyle="--", marker="o")
plt.plot(time_idx, pred_avg['LSTM_Model_Weekends_15min'], label='LSTM_Model_Weekends_15min', color="orange", linestyle="-", marker="x")
plt.title(f"Valor real vs Test Modelos KPI={KPI}")
plt.xlabel('Fecha')
plt.ylabel(f'{KPI} (Mbps)')
textstr = f"Date Range:\nTest START: {test_start}\nTest END:   {test_end}"
plt.gca().text(0.95, 0.95, textstr, transform=plt.gca().transAxes,
               fontsize=10, verticalalignment='top', horizontalalignment='right',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray'))
plt.grid(True)
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# ─── Graficar métricas promedio ────────────────────────────────────────
metrics = ['MAE (Mbps)', 'RMSE (Mbps)', 'SMAPE (%)']
idx = np.arange(len(metrics))
width = 0.35
colors = {
    'LSTM_Model_General_15min': 'green',
    'LSTM_Model_Weekends_15min': 'orange'
}
plt.figure(figsize=(10,6))
for i, m in enumerate(df_summary['Modelo']):
    vals = df_summary[df_summary['Modelo'] == m][metrics].values.flatten()
    plt.bar(idx + (i - 0.5) * width, vals, width, label=m, color=colors[m])
plt.xticks(idx, metrics)
plt.ylabel('Valor')
plt.title("Comparativa de métricas por Modelo")
plt.legend()
plt.tight_layout()
plt.show()
