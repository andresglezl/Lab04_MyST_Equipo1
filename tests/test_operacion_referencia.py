"""Prueba obligatoria 3: operaciones de referencia calculadas a mano.

Parámetros comunes: capital 100,000, nocional 100% (1,000 BTC a 100), costo
0.125% por lado, ATR relativo 1%, k_sl = k_tp = 2 -> SL = 98, TP = 102, H = 3.
La barra 0 es la de decisión; la entrada llena al open de la barra 1 (= 100).

    Costo de entrada = 0.00125 * 100,000 = 125
    Costo de salida  = 0.00125 * 1,000 * precio_salida
"""

import numpy as np
import pytest
from conftest import datos_sinteticos

from env import EntornoTrading

CFG = {"horizonte": 3, "k_sl": 2.0, "k_tp": 2.0, "costo": 0.00125, "capital_inicial": 100_000.0}
QUIETA = (100.0, 100.5, 99.5, 100.0)

CASOS = {
    # nombre: (barras 1.., intrabar, razón, precio salida, tau, ambigua)
    "stop": ([(100, 101, 99.5, 100.5), (100.5, 101, 97.9, 98.5)], "stop_first", "stop", 98.0, 2, False),
    "take_profit": ([(100, 101, 99.5, 100.5), (100.5, 102.5, 100, 102.2)], "stop_first", "take_profit", 102.0, 2, False),
    "horizonte": ([(100, 101, 99.5, 100.5), (100.5, 101, 99.8, 100.2), (100.2, 101.2, 100, 100.8)],
                  "stop_first", "horizon", 100.8, 3, False),
    "ambigua_stop_first": ([(100, 102.5, 97.5, 101)], "stop_first", "stop", 98.0, 1, True),
    "ambigua_tp_first": ([(100, 102.5, 97.5, 101)], "tp_first", "take_profit", 102.0, 1, True),
    "gap_bajo_stop": ([(100, 100.5, 99.5, 99.0), (97.0, 97.5, 96.0, 97.2)], "stop_first", "stop", 97.0, 2, False),
}


@pytest.mark.parametrize("nombre", CASOS)
def test_operacion_a_mano(nombre):
    barras, intrabar, razon, precio_salida, tau, ambigua = CASOS[nombre]
    datos = datos_sinteticos([QUIETA, *barras, QUIETA])
    entorno = EntornoTrading(datos, "test", {**CFG, "intrabar": intrabar})
    entorno.reset(seed=0)
    _, recompensa, _, _, info = entorno.step(1)

    bruto = 1_000 * (precio_salida - 100.0)
    costos = 125.0 + 1.25 * precio_salida
    assert info["razon_salida"] == razon
    assert info["tau"] == tau
    assert info["barra_ambigua"] == ambigua
    assert info["precio_entrada"] == pytest.approx(100.0)
    assert info["precio_salida"] == pytest.approx(precio_salida)
    assert info["pnl_bruto"] == pytest.approx(bruto)
    assert info["costos"] == pytest.approx(costos)
    assert info["pnl_neto"] == pytest.approx(bruto - costos)
    assert entorno.capital == pytest.approx(100_000 + bruto - costos)
    assert recompensa == pytest.approx(100 * np.log((100_000 + bruto - costos) / 100_000))


def test_valores_numericos_del_stop():
    """Cifras explícitas del caso stop: P&L bruto -2,000, costos 247.5, neto -2,247.5."""
    datos = datos_sinteticos([QUIETA, *CASOS["stop"][0], QUIETA])
    entorno = EntornoTrading(datos, "test", CFG)
    entorno.reset(seed=0)
    _, _, _, _, info = entorno.step(1)
    assert (info["pnl_bruto"], info["costos"], info["pnl_neto"]) == pytest.approx((-2_000.0, 247.5, -2_247.5))


def test_plano_avanza_una_barra_sin_contribucion():
    datos = datos_sinteticos([QUIETA] * 4)
    entorno = EntornoTrading(datos, "test", CFG)
    entorno.reset(seed=0)
    _, recompensa, _, _, info = entorno.step(0)
    assert (recompensa, info["tau"], entorno.capital) == (0.0, 1, 100_000.0)


def test_contribucion_por_paso_sin_descuento_igual_a_terminal():
    """Con gamma = 1 las dos contribuciones coinciden (los log-retornos telescopan)."""
    barras = [QUIETA, *CASOS["horizonte"][0], QUIETA]
    recompensas = []
    for modo in ("terminal", "por_paso"):
        entorno = EntornoTrading(datos_sinteticos(barras), "test", {**CFG, "recompensa": modo, "gamma": 1.0})
        entorno.reset(seed=0)
        recompensas.append(entorno.step(1)[1])
    assert recompensas[0] == pytest.approx(recompensas[1])


def test_fin_periodo_cierra_al_ultimo_close():
    """Si el periodo de datos termina antes de H barras, sale al último close con razón "fin_periodo"."""
    datos = datos_sinteticos([QUIETA, (100, 101, 99.5, 100.5), (100.5, 101, 99.8, 100.3)])
    entorno = EntornoTrading(datos, "test", CFG)
    entorno.reset(seed=0)
    _, _, _, truncated, info = entorno.step(1)
    assert info["razon_salida"] == "fin_periodo"
    assert info["tau"] == 2
    assert info["precio_salida"] == pytest.approx(100.3)
    assert truncated
