import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pickle
import time

def main():
    # Ruta de los datos
    csv_path = r'D:\MASTER MUTSRC 2024-2025\TFM\Data - CSV\V2\dataset_cluster_kpi_5G_sample.csv'
    #csv_path = r'/home/ricardonbar/NWDAF/Elias/CSV/dataset_cluster_kpi_5G_sample.csv'
    # Leer datos y asegurar datetime limpio
    df = pd.read_csv(csv_path)
    df['eventdate'] = pd.to_datetime(df['eventdate'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['eventdate'])
    df = df.set_index('eventdate').sort_index()
    df = df[~df.index.duplicated(keep='first')]
    df = df.asfreq('15min', method='pad')

    # Verificar datos
    if df.empty:
        raise ValueError("El DataFrame está vacío después de reindexar.")

    # Crear variables
    df_agg = df[['throughput_7', 'connected_users']].copy()
    df_agg['th7_ma'] = df_agg['throughput_7'].rolling(window=4, min_periods=1).mean()
    df_agg['th7_std'] = df_agg['throughput_7'].rolling(window=4, min_periods=1).std().fillna(0)
    hour = df_agg.index.hour + df_agg.index.minute / 60.0
    df_agg['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    df_agg['hour_cos'] = np.cos(2 * np.pi * hour / 24)

    # Definir target y exógenas
    exog_cols = ['connected_users', 'th7_ma', 'th7_std', 'hour_sin', 'hour_cos']
    y = df_agg['throughput_7']
    exog = df_agg[exog_cols]

    # Split train/test (80/20)
    n = len(df_agg)
    split = int(0.8 * n)
    if split < 1 or split >= n:
        raise ValueError("Split 80/20 inválido.")
    y_train, exog_train = y.iloc[:split], exog.iloc[:split]

    # Entrenamiento SARIMAX
    order = (1, 0, 1)
    seasonal_order = (1, 1, 1, 96)
    print("Iniciando entrenamiento del modelo SARIMAX global...")
    start_time = time.time()
    model = SARIMAX(
        endog=y_train,
        exog=exog_train,
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    res = model.fit(disp=True)
    elapsed = time.time() - start_time
    print(f"Entrenamiento completado en {elapsed:.2f} segundos.")

    # Guardar modelo
    with open('Sarimax_Throughput_7_global_model_false_seasonal.pkl', 'wb') as f:
        pickle.dump(res, f)

if __name__ == '__main__':
    main()