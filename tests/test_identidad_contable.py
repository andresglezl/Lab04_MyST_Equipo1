"""Prueba obligatoria 4: capital final = capital inicial + suma del P&L neto de la bitácora."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluate import curva_comprar_mantener, descomponer_siempre_largo, ejecutar_politica, politica_aleatoria

ARTEFACTOS = Path(__file__).resolve().parents[1] / "artifacts"


@pytest.mark.parametrize("periodo", ["val", "test"])
@pytest.mark.parametrize("config", [{}, {"permitir_cortos": True}, {"slippage": 0.0005, "costo": 0.0025}])
def test_identidad_en_simulacion(datos_fold1, periodo, config):
    res = ejecutar_politica(datos_fold1, periodo, politica_aleatoria(3), config)
    inicial = res["config"]["capital_inicial"]
    assert len(res["bitacora"]) > 100
    assert res["capital_final"] == pytest.approx(inicial + res["bitacora"]["pnl_neto"].sum(), rel=1e-10)
    assert res["curva"].iloc[-1] == pytest.approx(res["capital_final"], rel=1e-12)
    # Cada operación encadena su capital con la anterior.
    np.testing.assert_allclose(res["bitacora"]["capital_antes"].iloc[1:], res["bitacora"]["capital_despues"].iloc[:-1])


def test_descomposicion_siempre_largo_suma(datos_fold1):
    """mercado + gestor + costos = log-retorno de siempre largo, y costos = n * 2 * ln(1 - c)."""
    d = descomponer_siempre_largo(datos_fold1, curva_comprar_mantener(datos_fold1, "test"))
    total = d["log_mercado"] + d["log_gestor"] + d["log_costos"]
    assert total == pytest.approx(np.log1p(d["retorno_total_con_costos"]), abs=1e-12)
    assert d["log_costos"] == pytest.approx(d["log_costos_teorico"], rel=1e-3)


@pytest.mark.skipif(not (ARTEFACTOS / "trade_log_fold_1.csv").exists(), reason="corre primero main.py")
def test_identidad_en_bitacoras_generadas():
    """La identidad se cumple en cada (fold, semilla) de las bitácoras de prueba exportadas."""
    for k in range(1, 5):
        bitacora = pd.read_csv(ARTEFACTOS / f"trade_log_fold_{k}.csv")
        for _, g in bitacora.groupby("semilla"):
            assert g["capital_despues"].iloc[-1] == pytest.approx(
                g["capital_antes"].iloc[0] + g["pnl_neto"].sum(), rel=1e-9)
