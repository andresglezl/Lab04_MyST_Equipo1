"""Convenciones de métricas: Sortino y selección de las peores operaciones."""

import numpy as np
import pandas as pd
import pytest

from evaluate import metricas_curva, peores_operaciones


def test_sortino_usa_desviacion_a_la_baja_sobre_todas_las_observaciones():
    r = np.array([0.02, -0.01, 0.03, -0.02, 0.01])
    curva = pd.Series(100 * np.cumprod(np.r_[1.0, 1 + r]))
    abajo = np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * np.sqrt(252)
    assert metricas_curva(curva, 252)["sortino"] == pytest.approx(r.mean() * 252 / abajo)


def test_peores_operaciones_no_se_traslapan():
    def op(fold, semilla, ini, fin, pnl):
        return {"fold": fold, "semilla": semilla, "algoritmo": "DQN", "ts_entrada": ini, "ts_salida": fin,
                "pnl_neto": pnl, "capital_antes": 100.0}
    bit = pd.DataFrame([
        op(2, 1, "2024-08-05 04:00", "2024-08-05 06:00", -7.0),   # mismo evento que la siguiente
        op(2, 4, "2024-08-05 03:00", "2024-08-05 06:00", -6.0),
        op(2, 2, "2024-03-05 19:00", "2024-03-05 19:00", -5.0),
        op(1, 0, "2023-01-10 00:00", "2023-01-10 05:00", -1.0),
        op(1, 0, "2023-02-10 00:00", "2023-02-10 05:00", +3.0),
    ])
    peores = peores_operaciones(bit)
    assert list(peores["pnl_neto"]) == [-7.0, -5.0, -1.0]
    assert list(peores["corridas_mismo_evento"]) == [2, 1, 1]
