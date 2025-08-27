import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import pickle
import time


def preprocess_holt_winters(csv_path):
    """
    Lee el CSV, convierte eventdate a datetime, establece índice temporal
    y reindexa con frecuencia de 15 minutos rellenando hacia adelante.
    Retorna la serie 'connected_users'.
    """
    df = pd.read_csv(csv_path)
    df['eventdate'] = pd.to_datetime(df['eventdate'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['eventdate'])
    df = df.set_index('eventdate').sort_index()
    df = df[~df.index.duplicated(keep='first')]
    # Asegurar frecuencia de 15 minutos, rellenando hacia adelante
    df = df.asfreq('15min', method='pad')
    return df['connected_users']


def train_holt_winters(connected_series, seasonal_periods=96):
    """
    Ajusta un modelo Holt-Winters aditivo con estacionalidad diaria
    sobre la serie de 'connected_users'.
    Guarda el modelo entrenado en disco.
    """
    # Split 80/20 para entrenamiento
    n = len(connected_series)
    split = int(0.8 * n)
    if split < 1 or split >= n:
        raise ValueError("Split 80/20 inválido: verifica el tamaño de la serie.")
    train_series = connected_series.iloc[:split]

    print("Iniciando entreno Holt-Winters para connected_users...")
    start = time.time()
    hw_model = ExponentialSmoothing(
        train_series,
        trend='add',
        seasonal='add',
        seasonal_periods=seasonal_periods
    ).fit()
    elapsed = time.time() - start
    print(f"Holt-Winters (connected_users) entrenado en {elapsed:.2f} segundos.")

    # Guardar modelo con nombre específico
    with open('HoltWinters_Connected_Users_global_model.pkl', 'wb') as f:
        pickle.dump(hw_model, f)

    return hw_model


def main():
    csv_path = r'D:\MASTER MUTSRC 2024-2025\TFM\Data - CSV\V2\dataset_cluster_kpi_5G_sample.csv'
    connected_series = preprocess_holt_winters(csv_path)
    train_holt_winters(connected_series)


if __name__ == '__main__':
    main()
