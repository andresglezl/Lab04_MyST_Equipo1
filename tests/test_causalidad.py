"""Prueba obligatoria 2: causalidad de la observación.

Reconstruir la observación usando solo las barras 0..i debe dar EXACTAMENTE el
mismo vector que el cálculo sobre la serie completa. Los parámetros ajustados
(la escala de Q del filtro de Kalman y el normalizador del fold) se congelan con
el entrenamiento y se pasan igual a ambos cálculos, como en el pipeline.
"""

import numpy as np

import data


def test_observacion_hasta_i_igual_a_serie_completa(serie_real):
    df, features, varianza_ref = serie_real
    params = data.ajustar_normalizador(features, *data.indices_fold(df, 1)["train"])
    completa = data.aplicar_normalizador(features, params)
    rng = np.random.default_rng(0)
    indices = list(rng.integers(200, len(df) - 1, size=6)) + [len(df) // 2, len(df) - 2]
    for i in indices:
        parcial = data.calcular_features(df.iloc[:i + 1], varianza_ref)
        obs_i = data.aplicar_normalizador(parcial, params)[i]
        np.testing.assert_array_equal(obs_i, completa[i], err_msg=f"índice {i}")
        np.testing.assert_array_equal(parcial.iloc[i].to_numpy(), features.iloc[i].to_numpy())


def test_objetivo_no_esta_en_la_observacion():
    assert not any(c.startswith("fwd") or "futuro" in c for c in data.COLUMNAS_FEATURES)
