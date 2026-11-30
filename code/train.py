"""Entrenamiento con Stable-Baselines3 por fold y semilla, con descuento semi-Markov.

Cada transición del entorno dura tau barras (``info["tau"]``). El descuento
correcto entre la época de decisión t y la siguiente es gamma^tau, no gamma:

- DQN:  y = r + gamma^tau * max_a Q_target(s', a) * (1 - done)
- PPO:  delta_t = r_t + gamma^tau_t * V(s_{t+1}) - V(s_t)  dentro del GAE.

Para DQN basta un replay buffer que devuelva ``discounts = gamma^tau``: el
``DQN.train`` de SB3 ya usa ese campo en el target (lo introdujo para n-step).
Para PPO se reescribe el cálculo del GAE del rollout buffer y un callback
registra tau en cada paso.
"""

from __future__ import annotations

import json
import platform
import random
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import gymnasium
import numpy as np
import pandas as pd
import stable_baselines3
import torch as th
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.buffers import ReplayBuffer, RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from env import EntornoTrading
from evaluate import ejecutar_politica, metricas_estrategia, politica_modelo

RAIZ = Path(__file__).resolve().parents[1]
DIR_ARTEFACTOS = RAIZ / "artifacts"


# ---------------------------------------------------------------------------
# Buffers y algoritmos semi-Markov
# ---------------------------------------------------------------------------

class ReplayBufferSemiMarkov(ReplayBuffer):
    """Replay buffer que guarda la duración tau y regresa el descuento gamma^tau.

    Cada fila es (estado en la apertura, acción, recompensa al cierre, estado
    al cierre, done) más tau. Se usa con un solo entorno (n_envs = 1).
    """

    def __init__(self, *args, gamma: float = 0.99, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_envs == 1, "El buffer semi-Markov asume un solo entorno."
        self.gamma = gamma
        self.taus = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        """Guarda tau en la misma posición que el resto de la transición."""
        self.taus[self.pos] = [info["tau"] for info in infos]
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        """Muestras de SB3 con ``discounts = gamma^tau`` (las usa DQN.train)."""
        muestras = super()._get_samples(batch_inds, env)
        descuentos = self.gamma ** self.taus[batch_inds, 0].reshape(-1, 1)
        return muestras._replace(discounts=self.to_torch(descuentos))


class DQNSemiMarkov(DQN):
    """DQN de SB3 que usa ``ReplayBufferSemiMarkov`` con el mismo gamma del agente."""

    def __init__(self, *args, gamma: float = 0.99, **kwargs):
        super().__init__(*args, gamma=gamma, replay_buffer_class=ReplayBufferSemiMarkov,
                         replay_buffer_kwargs={"gamma": gamma}, **kwargs)


class RolloutBufferSemiMarkov(RolloutBuffer):
    """Rollout buffer cuyo GAE descuenta cada paso con gamma^tau_t."""

    def reset(self) -> None:
        super().reset()
        self.taus = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        """Igual que SB3, cambiando gamma por gamma^tau_t en delta y en la traza."""
        assert (self.taus >= 1).all(), "Falta registrar tau (usa PPOSemiMarkov)."
        last_values = last_values.clone().cpu().numpy().flatten()
        ultima_ventaja = 0
        for paso in reversed(range(self.buffer_size)):
            if paso == self.buffer_size - 1:
                no_terminal = 1.0 - dones.astype(np.float32)
                valor_siguiente = last_values
            else:
                no_terminal = 1.0 - self.episode_starts[paso + 1]
                valor_siguiente = self.values[paso + 1]
            descuento = self.gamma ** self.taus[paso]
            delta = self.rewards[paso] + descuento * valor_siguiente * no_terminal - self.values[paso]
            ultima_ventaja = delta + descuento * self.gae_lambda * no_terminal * ultima_ventaja
            self.advantages[paso] = ultima_ventaja
        self.returns = self.advantages + self.values


class CallbackTau(BaseCallback):
    """Registra tau en el rollout buffer y corrige el bootstrap de los truncados.

    SB3 llama a este callback después de ``env.step`` y antes de
    ``rollout_buffer.add``, así que ``buffer.pos`` es la fila del paso actual.
    Al truncar un episodio SB3 suma gamma * V(s_T) a la recompensa; aquí se
    suma la diferencia (gamma^tau - gamma) * V(s_T) para que quede gamma^tau.
    """

    def _on_step(self) -> bool:
        buffer = self.model.rollout_buffer
        infos = self.locals["infos"]
        taus = np.array([info["tau"] for info in infos], dtype=np.float32)
        buffer.taus[buffer.pos] = taus
        for i, info in enumerate(infos):
            if self.locals["dones"][i] and info.get("TimeLimit.truncated", False):
                obs = self.model.policy.obs_to_tensor(info["terminal_observation"])[0]
                with th.no_grad():
                    valor = self.model.policy.predict_values(obs)[0].item()
                self.locals["rewards"][i] += (self.model.gamma ** taus[i] - self.model.gamma) * valor
        return True


class PPOSemiMarkov(PPO):
    """PPO de SB3 con ``RolloutBufferSemiMarkov`` y ``CallbackTau`` siempre activos."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, rollout_buffer_class=RolloutBufferSemiMarkov, **kwargs)

    def learn(self, total_timesteps, callback=None, **kwargs):
        callbacks = [CallbackTau()] + ([callback] if callback is not None else [])
        return super().learn(total_timesteps, callback=CallbackList(callbacks), **kwargs)


# ---------------------------------------------------------------------------
# Hiperparámetros
# ---------------------------------------------------------------------------

#: Hiperparámetros fijos de cada algoritmo (no se buscan en la malla).
HIPER_FIJOS = {
    "DQN": {"buffer_size": 50_000, "learning_starts": 1_000, "batch_size": 64, "train_freq": 4,
            "target_update_interval": 1_000, "exploration_fraction": 0.3,
            "exploration_final_eps": 0.05, "policy_kwargs": {"net_arch": [64, 64]}},
    "PPO": {"n_steps": 1_024, "batch_size": 64, "n_epochs": 10, "gae_lambda": 0.95,
            "ent_coef": 0.01, "policy_kwargs": {"net_arch": [64, 64]}},
}
CLASES = {"DQN": DQNSemiMarkov, "PPO": PPOSemiMarkov}


def fijar_semillas(semilla: int) -> None:
    """Fija random, numpy, torch (y SB3, que usa los tres) con la misma semilla."""
    random.seed(semilla)
    np.random.seed(semilla)
    th.manual_seed(semilla)
    set_random_seed(semilla)


def versiones() -> dict:
    """Versiones de las bibliotecas que determinan el resultado de una corrida."""
    return {"python": platform.python_version(), "stable_baselines3": stable_baselines3.__version__,
            "gymnasium": gymnasium.__version__, "torch": th.__version__, "numpy": np.__version__,
            "pandas": pd.__version__}


def entrenar_corrida(datos: dict, algoritmo: str, config_env: dict, learning_rate: float,
                     semilla: int, pasos: int, columnas: list[str] | None = None):
    """Entrena un modelo en el train del fold y regresa modelo, curva y metadatos.

    Args:
        datos: salida de ``data.preparar_fold``.
        algoritmo: "DQN" o "PPO".
        config_env: parámetros del simulador (se combinan con ``CONFIG_BASE``).
        learning_rate: tasa de aprendizaje.
        semilla: semilla de la corrida.
        pasos: épocas de decisión de entrenamiento (timesteps de SB3).
        columnas: variables de la observación (por defecto, todas).

    Returns:
        Tupla ``(modelo, curva, metadatos)``; ``curva`` tiene la recompensa de
        cada episodio contra los pasos acumulados.
    """
    fijar_semillas(semilla)
    inicio = time.time()
    entorno = Monitor(EntornoTrading(datos, "train", config_env, columnas))
    entorno.reset(seed=semilla)
    entorno.action_space.seed(semilla)
    gamma = entorno.unwrapped.cfg["gamma"]
    modelo = CLASES[algoritmo]("MlpPolicy", entorno, learning_rate=learning_rate, gamma=gamma,
                               seed=semilla, device="cpu", verbose=0, **HIPER_FIJOS[algoritmo])
    modelo.learn(total_timesteps=pasos)
    curva = pd.DataFrame({"recompensa_episodio": entorno.get_episode_rewards(),
                          "pasos": np.cumsum(entorno.get_episode_lengths())})
    metadatos = {
        "fold": datos["fold"], "algoritmo": algoritmo, "semilla": semilla, "pasos": pasos,
        "learning_rate": learning_rate, "config_env": entorno.unwrapped.cfg,
        "hiperparametros_fijos": HIPER_FIJOS[algoritmo],
        "columnas": columnas or datos["columnas"], "versiones": versiones(),
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "duracion_s": round(time.time() - inicio, 1),
    }
    return modelo, curva, metadatos


def guardar_metadatos(metadatos: dict, nombre: str) -> None:
    """Escribe ``artifacts/run_metadata/<nombre>.json``."""
    carpeta = DIR_ARTEFACTOS / "run_metadata"
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / f"{nombre}.json").write_text(json.dumps(metadatos, indent=2, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# Experimentos (todos se evalúan SOLO en validación)
# ---------------------------------------------------------------------------

#: Parámetros del periodo de tenencia de la malla. Las parejas (H, k) salen de
#: ``holding_analysis.csv``: k ~ percentil 75 de la excursión adversa máxima
#: en H barras (en ATR), para que el stop solo salte en movimientos atípicos.
TENENCIAS = {"H12_k2.5": {"horizonte": 12, "k_sl": 2.5, "k_tp": 2.5},
             "H24_k3.5": {"horizonte": 24, "k_sl": 3.5, "k_tp": 3.5}}
TASAS = {"DQN": [1e-4, 5e-4], "PPO": [1e-4, 3e-4]}
SEMILLAS = [0, 1, 2, 3, 4]
PASOS = 100_000

#: Criterio de selección, declarado antes de correr la malla.
CRITERIO = "max Sharpe medio en validación entre semillas (desempate: retorno total medio)"

DIR_MODELOS = DIR_ARTEFACTOS / "models"
_DATOS: dict = {}


def spec_corrida(experimento: str, fold: int, algoritmo: str, tenencia: str, lr: float, semilla: int,
                 pasos: int, extra_env: dict | None = None, columnas: list[str] | None = None,
                 variante: str = "base") -> dict:
    """Describe una corrida (lo que necesita el proceso trabajador para ejecutarla)."""
    nombre = f"f{fold}_{experimento}_{algoritmo}_{tenencia}_lr{lr:g}_{variante}_s{semilla}"
    return {"nombre": nombre, "experimento": experimento, "fold": fold, "algoritmo": algoritmo,
            "tenencia": tenencia, "learning_rate": lr, "semilla": semilla, "pasos": pasos,
            "variante": variante, "config_env": {**TENENCIAS[tenencia], **(extra_env or {})},
            "columnas": columnas}


def specs_malla(folds, semillas, pasos) -> list[dict]:
    """Malla DQN: tasa de aprendizaje x parámetros de tenencia."""
    return [spec_corrida("malla", f, "DQN", ten, lr, s, pasos)
            for f in folds for ten in TENENCIAS for lr in TASAS["DQN"] for s in semillas]


def specs_con_elegida(elegidas: dict, semillas, pasos, familias: dict) -> list[dict]:
    """Corridas que parten de la configuración DQN elegida en cada fold.

    - ``alternativa``: contribución por paso y espacio de decisión con cortos.
    - ``ablacion``: se quita una familia de variables a la vez.
    - ``ppo``: segundo algoritmo, con su propia malla de tasa de aprendizaje.
    """
    todas = [c for cols in familias.values() for c in cols]
    specs = []
    for f, e in elegidas.items():
        ten, lr = e["tenencia"], e["learning_rate"]
        for s in semillas:
            specs.append(spec_corrida("alternativa", f, "DQN", ten, lr, s, pasos,
                                      {"recompensa": "por_paso"}, variante="por_paso"))
            specs.append(spec_corrida("alternativa", f, "DQN", ten, lr, s, pasos,
                                      {"permitir_cortos": True}, variante="cortos"))
            for fam, cols in familias.items():
                specs.append(spec_corrida("ablacion", f, "DQN", ten, lr, s, pasos,
                                          columnas=[c for c in todas if c not in cols], variante=f"sin_{fam}"))
            for lr_ppo in TASAS["PPO"]:
                specs.append(spec_corrida("ppo", f, "PPO", ten, lr_ppo, s, pasos))
    return specs


def _iniciar_trabajador(datos_por_fold: dict) -> None:
    """Inicializa cada proceso: datos de los folds en memoria y un hilo de torch."""
    global _DATOS
    _DATOS = datos_por_fold
    th.set_num_threads(1)


def ejecutar_corrida(spec: dict) -> tuple[dict, pd.DataFrame]:
    """Entrena, guarda modelo y metadatos, y evalúa en VALIDACIÓN (nunca en prueba)."""
    datos = _DATOS[spec["fold"]]
    modelo, curva, meta = entrenar_corrida(datos, spec["algoritmo"], spec["config_env"],
                                           spec["learning_rate"], spec["semilla"], spec["pasos"],
                                           spec["columnas"])
    ruta = DIR_MODELOS / f"fold_{spec['fold']}" / f"{spec['nombre']}.zip"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(ruta)
    meta.update({"nombre": spec["nombre"], "experimento": spec["experimento"],
                 "variante": spec["variante"], "ruta_modelo": str(ruta.relative_to(RAIZ))})
    guardar_metadatos(meta, spec["nombre"])

    val = ejecutar_politica(datos, "val", politica_modelo(modelo), spec["config_env"], spec["columnas"])
    fila = {k: spec[k] for k in ("nombre", "experimento", "fold", "algoritmo", "tenencia",
                                 "learning_rate", "variante", "semilla", "pasos")}
    fila.update({"ruta_modelo": meta["ruta_modelo"], "duracion_s": meta["duracion_s"],
                 **metricas_estrategia(val)})
    curva = curva.assign(nombre=spec["nombre"], experimento=spec["experimento"], fold=spec["fold"],
                         algoritmo=spec["algoritmo"], variante=spec["variante"], semilla=spec["semilla"])
    return fila, curva


def correr_corridas(specs: list[dict], datos_por_fold: dict, procesos: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ejecuta corridas independientes en paralelo (cada una con su semilla fija).

    El resultado no depende del orden ni del número de procesos: cada corrida
    fija sus propias semillas al empezar.
    """
    with ProcessPoolExecutor(max_workers=procesos, initializer=_iniciar_trabajador,
                             initargs=(datos_por_fold,)) as pool:
        resultados = list(pool.map(ejecutar_corrida, specs))
    filas, curvas = zip(*resultados)
    return pd.DataFrame(filas), pd.concat(curvas, ignore_index=True)


def seleccionar(resultados: pd.DataFrame, claves: list[str]) -> dict:
    """Elige por fold la configuración con mayor Sharpe medio en validación.

    Returns:
        ``{fold: {clave: valor, "sharpe_val_medio": ..., "semilla_representativa": ...}}``;
        la semilla representativa es la de Sharpe de validación mediano dentro de
        la configuración elegida (se usa para las figuras de una sola corrida).
    """
    elegidas = {}
    for fold, bloque in resultados.groupby("fold"):
        resumen = (bloque.groupby(claves)[["sharpe", "retorno_total"]].mean()
                   .sort_values(["sharpe", "retorno_total"], ascending=False))
        mejor = dict(zip(claves, resumen.index[0] if len(claves) > 1 else [resumen.index[0]]))
        corridas = bloque.loc[(bloque[claves] == pd.Series(mejor)).all(axis=1)].sort_values("sharpe")
        mediana = corridas.iloc[len(corridas) // 2]
        elegidas[int(fold)] = {**mejor, "sharpe_val_medio": float(resumen["sharpe"].iloc[0]),
                               "semilla_representativa": int(mediana["semilla"]),
                               "modelos": dict(zip(corridas["semilla"].astype(int), corridas["ruta_modelo"]))}
    return elegidas
