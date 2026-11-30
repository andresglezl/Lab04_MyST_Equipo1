"""Funciones de contribución C(S_t, x_t, W_{t+1}) del gestor semi-Markov.

Las dos funciones reciben la trayectoria de valor de la cuenta (marcada a
mercado al cierre de cada barra de la operación, con los costos ya
descontados) y regresan la contribución de UNA decisión de apertura:

- ``terminal``: se paga una sola vez al cierre, igual al log-retorno neto de la
  operación sobre el capital. Es la contribución principal.
- ``por_paso``: el mismo log-retorno, pero repartido barra a barra y descontado
  con gamma^k dentro de la operación. Es la alternativa comparada.

Sin descuento interno las dos son idénticas (la suma de log-retornos por barra
telescopa al log-retorno total), así que la única diferencia entre ellas es
dónde cae el crédito dentro de la operación. Se multiplican por 100 para que la
recompensa quede en puntos porcentuales: es un cambio de unidades, no un
coeficiente de moldeo.
"""

from __future__ import annotations

import numpy as np

ESCALA = 100.0


def contribucion_terminal(valores: np.ndarray, gamma: float) -> float:
    """Log-retorno neto de la operación, pagado al cierre.

    Args:
        valores: valor de la cuenta antes de abrir (posición 0) y al cierre de
            cada barra de la operación (la última es el capital realizado).
        gamma: no se usa; se recibe para que ambas funciones tengan la misma firma.
    """
    return float(ESCALA * np.log(valores[-1] / valores[0]))


def contribucion_por_paso(valores: np.ndarray, gamma: float) -> float:
    """Suma descontada de los log-retornos por barra: sum_k gamma^k * r_k.

    El costo de entrada cae en r_0 (sin descuento) y el de salida en la última
    barra (descontado gamma^(tau-1)); por eso esta versión subpondera las
    pérdidas que llegan tarde dentro de la operación.
    """
    r = np.diff(np.log(valores))
    return float(ESCALA * np.sum(gamma ** np.arange(len(r)) * r))


CONTRIBUCIONES = {"terminal": contribucion_terminal, "por_paso": contribucion_por_paso}
