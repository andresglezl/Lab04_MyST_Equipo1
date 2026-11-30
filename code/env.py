"""Entorno Gymnasium semi-Markov: gestor de posiciones para BTCUSDT horario.

Formulación de Powell implementada aquí:

- Estado S_t = (R_t, I_t, B_t). R_t (físico) = posición, precio de entrada,
  tiempo en posición y capital; vive en los atributos del entorno. I_t y B_t
  (información y creencia) son las variables normalizadas de ``data.py``.
  El agente solo decide cuando está plano, así que en cada época de decisión
  R_t = (0, -, 0, K_t) y la observación contiene solo (I_t, B_t): con tamaño
  proporcional al capital, K_t no cambia la decisión óptima (los log-retornos
  no dependen de la escala), por eso no se incluye.
- Decisión x_t: Discrete(2) = {0: permanecer plano, 1: abrir largo}; con
  ``permitir_cortos`` se agrega {2: abrir corto}. No existe acción de cierre:
  la salida la decide el gestor (horizonte, stop o take-profit).
- Información exógena W_{t+1}: la barra OHLCV siguiente.
- Transición: plano avanza una barra (tau = 1). Abrir llena al open de t+1 y el
  entorno simula barra por barra hasta el primer evento de cierre (tau >= 1).
- Contribución: ``reward.py`` (log-retorno neto con costos por lado).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from reward import CONTRIBUCIONES

#: Configuración base del simulador. Los valores de tenencia (H, k_sl, k_tp)
#: son hiperparámetros que se eligen en validación (ver ``train.py``).
CONFIG_BASE = {
    "horizonte": 24,           # H: barras máximas en posición
    "k_sl": 3.5,               # stop-loss a k_sl * ATR relativo de la entrada
    "k_tp": 3.5,               # take-profit a k_tp * ATR relativo de la entrada
    "costo": 0.00125,          # 0.125% por lado sobre el nocional
    "slippage": 0.0,           # deslizamiento adverso adicional por lado (fracción)
    "intrabar": "stop_first",  # resolución de barras que tocan SL y TP
    "recompensa": "terminal",  # "terminal" | "por_paso"
    "permitir_cortos": False,
    "retraso_obs": 0,          # 1 = la observación llega con una barra de retraso
    "fraccion": 1.0,           # nocional = fraccion * capital (sin apalancamiento)
    "capital_inicial": 100_000.0,
    "gamma": 0.99,
    "largo_episodio": 720,     # barras por episodio de entrenamiento (~1 mes)
}


def simular_operacion(o, h, l, c, entrada, ultimo, direccion, nivel_sl, nivel_tp, horizonte, intrabar):
    """Recorre las barras desde la de entrada hasta el primer evento de cierre.

    Reglas (en orden, por barra j):
    1. Desde la segunda barra, si el open ya cruzó un nivel (gap), se llena al
       open: es el peor caso para el stop y el caso realista para el TP.
    2. Si el rango High-Low toca SL y TP en la misma barra (ambigua), gana el
       que indique ``intrabar`` ("stop_first" es el supuesto conservador).
    3. Si toca solo uno, se llena exactamente en ese nivel.
    4. Si se cumplen H barras, se sale al close de la barra H ("horizon"). Si
       el periodo de datos termina antes, se cierra al último close ("fin_periodo").

    Returns:
        Tupla ``(indice_salida, precio_salida, razon, ambigua)``.
    """
    fin = min(entrada + horizonte - 1, ultimo)
    for j in range(entrada, fin + 1):
        if j > entrada:
            if direccion * (o[j] - nivel_sl) <= 0:
                return j, o[j], "stop", False
            if direccion * (o[j] - nivel_tp) >= 0:
                return j, o[j], "take_profit", False
        toca_sl = l[j] <= nivel_sl if direccion > 0 else h[j] >= nivel_sl
        toca_tp = h[j] >= nivel_tp if direccion > 0 else l[j] <= nivel_tp
        if toca_sl and toca_tp:
            if intrabar == "stop_first":
                return j, nivel_sl, "stop", True
            return j, nivel_tp, "take_profit", True
        if toca_sl:
            return j, nivel_sl, "stop", False
        if toca_tp:
            return j, nivel_tp, "take_profit", False
    razon = "horizon" if fin == entrada + horizonte - 1 else "fin_periodo"
    return fin, c[fin], razon, False


class EntornoTrading(gym.Env):
    """Gestor de posiciones semi-Markov sobre un periodo (train/val/test) de un fold.

    Con ``episodios_aleatorios`` (entrenamiento) cada episodio es una ventana de
    ``largo_episodio`` barras con inicio aleatorio; la última operación puede
    terminar después de la ventana (nunca se corta una operación a la mitad).
    Sin él (evaluación) el episodio es un recorrido determinista de todo el
    periodo, empezando con la decisión al cierre de la barra previa para poder
    llenar en el primer open.
    """

    metadata = {"render_modes": []}

    def __init__(self, datos: dict, periodo: str = "train", config: dict | None = None,
                 columnas: list[str] | None = None, episodios_aleatorios: bool | None = None):
        super().__init__()
        # Por defecto: ventanas aleatorias en train y recorrido completo en val/test.
        self.episodios_aleatorios = periodo == "train" if episodios_aleatorios is None else episodios_aleatorios
        self.cfg = {**CONFIG_BASE, **(config or {})}
        self.datos = datos
        self.periodo = periodo
        self.inicio, self.fin = datos["periodos"][periodo]
        columnas = columnas or datos["columnas"]
        self.obs = datos["obs"][:, [datos["columnas"].index(col) for col in columnas]]
        self.contribucion = CONTRIBUCIONES[self.cfg["recompensa"]]
        self.action_space = spaces.Discrete(3 if self.cfg["permitir_cortos"] else 2)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(self.obs.shape[1],), dtype=np.float32)

    # -- API de Gymnasium ---------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Reinicia capital, bitácora y curva de capital; elige el inicio del episodio."""
        super().reset(seed=seed)
        if self.episodios_aleatorios:
            self.t = int(self.np_random.integers(self.inicio, self.fin - self.cfg["largo_episodio"]))
            self.t_fin = self.t + self.cfg["largo_episodio"]
        else:
            self.t, self.t_fin = self.inicio - 1, self.fin
        self.capital = self.cfg["capital_inicial"]
        self.bitacora: list[dict] = []
        self.curva: list[tuple[int, float]] = [(self.t, self.capital)]
        return self._observacion(), {}

    def step(self, accion):
        """Aplica x_t y avanza hasta la siguiente época de decisión.

        Returns:
            ``(obs, recompensa, terminated, truncated, info)``; ``info["tau"]``
            es la duración real en barras de la transición.
        """
        accion = int(accion)
        t0 = self.t
        if accion == 0:
            self.t += 1
            self.curva.append((self.t, self.capital))
            recompensa, info = 0.0, {"tau": 1}
        else:
            recompensa, info = self._operar(1 if accion == 1 else -1)
        terminated = self.capital <= 0          # ruina: único estado terminal real
        truncated = self.t >= self.t_fin        # fin de la ventana o del periodo
        info["tau"] = self.t - t0
        return self._observacion(), recompensa, bool(terminated), bool(truncated), info

    # -- Lógica interna ------------------------------------------------------

    def _observacion(self) -> np.ndarray:
        """Vector (I_t, B_t) normalizado, con el retraso de datos configurado."""
        return self.obs[self.t - self.cfg["retraso_obs"]].copy()

    def _operar(self, direccion: int) -> tuple[float, dict]:
        """Abre una posición al open de t+1, la simula hasta el cierre y la contabiliza.

        Contabilidad (K = capital antes de abrir, c = costo, s = slippage):
            nocional N = fraccion * K,  unidades q = N / p_e
            p_e = open_{t+1} * (1 + d*s),  p_x = nivel_de_salida * (1 - d*s)
            P&L bruto = d * q * (p_x - p_e);  costos = c*N + c*q*p_x
            K' = K + P&L bruto - costos
        """
        d = self.datos
        cfg = self.cfg
        t, entrada = self.t, self.t + 1
        p_e = d["open"][entrada] * (1 + direccion * cfg["slippage"])
        atr = d["atr_rel"][t - cfg["retraso_obs"]]
        nivel_sl = p_e * (1 - direccion * cfg["k_sl"] * atr)
        nivel_tp = p_e * (1 + direccion * cfg["k_tp"] * atr)
        salida, nivel_salida, razon, ambigua = simular_operacion(
            d["open"], d["high"], d["low"], d["close"], entrada, self.fin, direccion,
            nivel_sl, nivel_tp, cfg["horizonte"], cfg["intrabar"])
        p_x = nivel_salida * (1 - direccion * cfg["slippage"])

        capital_antes = self.capital
        nocional = cfg["fraccion"] * capital_antes
        unidades = nocional / p_e
        costo_entrada = cfg["costo"] * nocional
        costo_salida = cfg["costo"] * unidades * p_x
        pnl_bruto = direccion * unidades * (p_x - p_e)
        pnl_neto = pnl_bruto - costo_entrada - costo_salida
        self.capital = capital_antes + pnl_neto

        # Valor marcado a mercado al cierre de cada barra intermedia (para la
        # contribución por paso y la curva de capital); la última es K'.
        marcas = [capital_antes - costo_entrada + direccion * unidades * (d["close"][j] - p_e)
                  for j in range(entrada, salida)]
        valores = np.array([capital_antes, *marcas, self.capital])
        self.curva.extend(zip(range(entrada, salida), marcas))
        self.curva.append((salida, self.capital))
        recompensa = self.contribucion(valores, cfg["gamma"])

        self.t = salida
        operacion = {
            "indice_decision": t, "indice_entrada": entrada, "indice_salida": salida,
            "ts_entrada": d["timestamp"][entrada], "ts_salida": d["timestamp"][salida],
            "direccion": direccion, "razon_salida": razon, "barra_ambigua": ambigua,
            "precio_entrada": p_e, "precio_salida": p_x, "nivel_sl": nivel_sl, "nivel_tp": nivel_tp,
            "nocional": nocional, "unidades": unidades,
            "volumen_usdt_entrada": d["volumen_usdt"][entrada],
            "pnl_bruto": pnl_bruto, "costos": costo_entrada + costo_salida, "pnl_neto": pnl_neto,
            "capital_antes": capital_antes, "capital_despues": self.capital,
            "barras": salida - t, "recompensa": recompensa,
        }
        self.bitacora.append(operacion)
        return recompensa, dict(operacion)
