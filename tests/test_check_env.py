"""Prueba obligatoria 1: el entorno pasa ``check_env`` sin advertencias."""

import warnings

import pytest
from stable_baselines3.common.env_checker import check_env

from env import EntornoTrading


@pytest.mark.parametrize("config", [{}, {"permitir_cortos": True}, {"recompensa": "por_paso", "retraso_obs": 1}])
@pytest.mark.parametrize("periodo", ["train", "val", "test"])
def test_check_env_sin_advertencias(datos_fold1, periodo, config):
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        check_env(EntornoTrading(datos_fold1, periodo, config), warn=True)
    assert not avisos, [str(a.message) for a in avisos]
