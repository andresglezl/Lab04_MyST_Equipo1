"""Configuración común de pytest.

Agrega ``code/`` al inicio de ``sys.path`` (la carpeta se llama igual que el
módulo ``code`` de la biblioteca estándar, por eso sus módulos se importan por
nombre: ``import data``, ``import env``...) y ofrece datos reales y sintéticos.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import data  # noqa: E402


@pytest.fixture(scope="session")
def serie_real():
    """Barras limpias, features y la escala de Q del filtro de Kalman."""
    df, _ = data.cargar_datos()
    varianza_ref = data.varianza_referencia_kalman(df)
    return df, data.calcular_features(df, varianza_ref), varianza_ref


@pytest.fixture(scope="session")
def datos_fold1(serie_real):
    """Datos del fold 1 listos para el entorno (con su normalizador)."""
    df, features, _ = serie_real
    params = data.ajustar_normalizador(features, *data.indices_fold(df, 1)["train"])
    return {"fold": 1, "obs": data.aplicar_normalizador(features, params), "columnas": list(features.columns),
            "open": df["open"].to_numpy(float), "high": df["high"].to_numpy(float),
            "low": df["low"].to_numpy(float), "close": df["close"].to_numpy(float),
            "volumen_usdt": df["volumen_usdt"].to_numpy(float), "timestamp": df["timestamp"].to_numpy(),
            "atr_rel": features["atr_14_rel"].to_numpy(float), "periodos": data.indices_fold(df, 1)}


def datos_sinteticos(barras: list[tuple[float, float, float, float]], atr: float = 0.01) -> dict:
    """Construye un periodo de prueba a mano.

    La barra 0 es la de decisión (solo aporta el ATR); la operación llena al
    open de la barra 1. ``barras`` es una lista de (open, high, low, close).
    """
    o, h, l, c = (np.array(col, dtype=float) for col in zip(*barras))
    n = len(barras)
    return {"fold": 0, "obs": np.zeros((n, 1), dtype=np.float32), "columnas": ["x"],
            "open": o, "high": h, "low": l, "close": c, "volumen_usdt": np.full(n, 1e9),
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="h").to_numpy(),
            "atr_rel": np.full(n, atr), "periodos": {"test": (1, n - 1)}}
