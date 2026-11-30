"""Ejecución de políticas, métricas, benchmarks, bitácoras y análisis de operaciones.

Convenciones (declaradas en el reporte):
- Tasa libre de riesgo = 0.
- BTC y la estrategia se anualizan con 8,760 horas (24 x 365); el S&P 500 con
  252 días hábiles.
- Retorno en exceso (alfa) = retorno anualizado de la estrategia menos el
  retorno anualizado del benchmark en el mismo periodo.
- Rotación = nocional operado (entrada + salida) / capital promedio,
  anualizada con las horas del periodo.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from env import CONFIG_BASE, EntornoTrading

RAIZ = Path(__file__).resolve().parents[1]
DIR_ARTEFACTOS = RAIZ / "artifacts"
RUTA_SP500 = RAIZ / "data" / "sp500_daily.csv"
HORAS_ANIO = 8760
DIAS_ANIO_SP = 252


# ---------------------------------------------------------------------------
# Ejecución de una política
# ---------------------------------------------------------------------------

def ejecutar_politica(datos: dict, periodo: str, politica, config: dict | None = None,
                      columnas: list[str] | None = None) -> dict:
    """Recorre un periodo completo (val/test/train) de forma determinista.

    Args:
        datos: salida de ``data.preparar_fold``.
        periodo: "train", "val" o "test"; siempre se recorre el periodo completo.
        politica: función ``obs -> acción``.
        config: parámetros del simulador.
        columnas: variables de la observación (para modelos de la ablación).

    Returns:
        Diccionario con la bitácora (DataFrame), la curva de capital horaria
        (Series indexada por timestamp) y el capital final.
    """
    entorno = EntornoTrading(datos, periodo, config, columnas, episodios_aleatorios=False)
    obs, _ = entorno.reset(seed=0)
    terminado = False
    while not terminado:
        obs, _, te, tr, _ = entorno.step(politica(obs))
        terminado = te or tr
    indices, valores = zip(*entorno.curva)
    curva = pd.Series(valores, index=pd.DatetimeIndex(datos["timestamp"][list(indices)]), name="capital")
    curva = curva[~curva.index.duplicated(keep="last")]
    return {"bitacora": pd.DataFrame(entorno.bitacora), "curva": curva, "capital_final": entorno.capital,
            "config": entorno.cfg}


def politica_modelo(modelo):
    """Política determinista de un modelo SB3 (acción greedy / modo de la distribución)."""
    return lambda obs: int(modelo.predict(obs, deterministic=True)[0])


def politica_aleatoria(semilla: int):
    """Línea base: elige uniformemente entre plano y largo en cada decisión."""
    rng = np.random.default_rng(semilla)
    return lambda obs: int(rng.integers(2))


def politica_constante(accion: int):
    """Línea base: siempre la misma acción (0 = siempre plano, 1 = siempre largo)."""
    return lambda obs: accion


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def metricas_curva(curva: pd.Series, periodos_anio: float) -> dict:
    """Métricas de riesgo/retorno de una curva de capital (cualquier frecuencia)."""
    r = curva.pct_change().dropna()
    total = curva.iloc[-1] / curva.iloc[0] - 1
    anios = len(r) / periodos_anio
    anual = (1 + total) ** (1 / anios) - 1 if anios > 0 and total > -1 else -1.0
    vol = r.std() * np.sqrt(periodos_anio)
    # Desviación a la baja estándar: sqrt(mean(min(r, 0)^2)) sobre TODAS las observaciones, anualizada.
    abajo = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))) * np.sqrt(periodos_anio)
    mdd = float((curva / curva.cummax() - 1).min())
    return {
        "retorno_total": total, "retorno_anualizado": anual, "volatilidad_anualizada": vol,
        "sharpe": r.mean() / r.std() * np.sqrt(periodos_anio) if r.std() > 0 else 0.0,
        "sortino": r.mean() * periodos_anio / abajo if abajo > 0 else 0.0,
        "max_drawdown": mdd, "calmar": anual / abs(mdd) if mdd < 0 else 0.0,
    }


def duracion_horas(bitacora: pd.DataFrame) -> pd.Series:
    """Horas desde el open de la barra de entrada hasta el cierre de la de salida."""
    return (pd.to_datetime(bitacora["ts_salida"]) - pd.to_datetime(bitacora["ts_entrada"])).dt.total_seconds() / 3600 + 1


def metricas_estrategia(resultado: dict) -> dict:
    """Métricas completas de una ejecución: curva + estadísticas de la bitácora."""
    curva, bit = resultado["curva"], resultado["bitacora"]
    m = metricas_curva(curva, HORAS_ANIO)
    horas = (curva.index[-1] - curva.index[0]).total_seconds() / 3600
    if len(bit):
        nocional = (bit["nocional"] + bit["unidades"] * bit["precio_salida"]).sum()
        m.update({"n_operaciones": len(bit), "hit_rate": float((bit["pnl_neto"] > 0).mean()),
                  "duracion_promedio_h": float(duracion_horas(bit).mean()),
                  "rotacion_anual": nocional / curva.mean() * HORAS_ANIO / horas,
                  "pct_barras_ambiguas": float(bit["barra_ambigua"].mean()),
                  "pct_tiempo_en_mercado": float(duracion_horas(bit).sum() / horas)})
    else:
        m.update({"n_operaciones": 0, "hit_rate": np.nan, "duracion_promedio_h": np.nan,
                  "rotacion_anual": 0.0, "pct_barras_ambiguas": np.nan, "pct_tiempo_en_mercado": 0.0})
    return m


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def curva_comprar_mantener(datos: dict, periodo: str, costo: float = CONFIG_BASE["costo"],
                           capital: float = CONFIG_BASE["capital_inicial"]) -> pd.Series:
    """Compra al primer open del periodo y vende al último close, 0.125% por lado.

    La curva vale K al open de la primera barra y se marca al close de cada barra;
    el último punto ya descuenta el costo de venta.
    """
    ini, fin = datos["periodos"][periodo]
    unidades = capital * (1 - costo) / datos["open"][ini]
    valores = unidades * datos["close"][ini:fin + 1]
    valores[-1] *= (1 - costo)
    ts = pd.DatetimeIndex(datos["timestamp"][ini:fin + 1])
    inicio = pd.Series([capital], index=[ts[0] - pd.Timedelta(hours=1)])
    return pd.concat([inicio, pd.Series(valores, index=ts)]).rename("capital")


def cargar_sp500(descargar: bool = True) -> pd.DataFrame:
    """Precios diarios del S&P 500 (^GSPC) SOLO para el benchmark, con caché local.

    Nunca se usan como variable del modelo. Si existe ``data/sp500_daily.csv``
    se lee de ahí y la corrida es reproducible sin internet.
    """
    if not RUTA_SP500.exists():
        if not descargar:
            raise FileNotFoundError(RUTA_SP500)
        import yfinance as yf
        crudo = yf.download("^GSPC", start="2017-08-01", end="2026-05-01", interval="1d",
                            auto_adjust=False, progress=False)
        crudo.columns = [c[0] if isinstance(c, tuple) else c for c in crudo.columns]
        crudo = crudo[["Open", "Close"]].rename(columns=str.lower)
        crudo.index.name = "fecha"
        crudo.to_csv(RUTA_SP500)
    return pd.read_csv(RUTA_SP500, index_col="fecha", parse_dates=True)


def curva_sp500(sp: pd.DataFrame, inicio: pd.Timestamp, fin: pd.Timestamp,
                costo: float = CONFIG_BASE["costo"], capital: float = CONFIG_BASE["capital_inicial"]) -> pd.Series:
    """Indexación al S&P 500: compra al open del primer día hábil, vende al último close."""
    bloque = sp.loc[inicio.normalize():fin.normalize()]
    unidades = capital * (1 - costo) / bloque["open"].iloc[0]
    valores = unidades * bloque["close"]
    valores.iloc[-1] *= (1 - costo)
    previo = pd.Series([capital], index=[bloque.index[0] - pd.Timedelta(days=1)])
    return pd.concat([previo, valores]).rename("capital")


# ---------------------------------------------------------------------------
# Bitácora y análisis de operaciones
# ---------------------------------------------------------------------------

def bitacora_con_estado(bitacora: pd.DataFrame, features: pd.DataFrame, fold: int, semilla: int,
                        algoritmo: str) -> pd.DataFrame:
    """Agrega duración en horas y las variables de estado (en crudo) al momento de decidir."""
    if bitacora.empty:
        return bitacora
    estado = features.iloc[bitacora["indice_decision"].to_numpy()].add_prefix("estado_").reset_index(drop=True)
    salida = bitacora.reset_index(drop=True).assign(fold=fold, semilla=semilla, algoritmo=algoritmo,
                                                    duracion_h=duracion_horas(bitacora).to_numpy())
    return pd.concat([salida, estado], axis=1)


def peores_operaciones(bitacoras: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Las ``n`` operaciones de prueba con mayor pérdida neta (en % del capital) que no se traslapan.

    Se recorren de la peor a la mejor y se toma una operación solo si su intervalo
    [entrada, salida] no se traslapa con el de ninguna ya elegida: si varias
    semillas tomaron el mismo evento de mercado, cuenta solo la peor.
    ``corridas_mismo_evento`` cuenta cuántas corridas (fold, algoritmo, semilla)
    tuvieron una operación perdedora traslapada con la elegida (incluida ella) y
    ``corridas_detalle`` las enumera.
    """
    b = bitacoras.assign(retorno_neto=bitacoras["pnl_neto"] / bitacoras["capital_antes"],
                         _ini=pd.to_datetime(bitacoras["ts_entrada"]), _fin=pd.to_datetime(bitacoras["ts_salida"]))
    b = b.sort_values("retorno_neto", kind="stable")
    elegidas = []
    for i, fila in b.iterrows():
        if fila["retorno_neto"] >= 0 or len(elegidas) == n:
            break
        if all(fila["_fin"] < b.at[j, "_ini"] or fila["_ini"] > b.at[j, "_fin"] for j in elegidas):
            elegidas.append(i)
    salida = b.loc[elegidas].copy()
    perdedoras = b[b["pnl_neto"] < 0]
    conteos, detalles = [], []
    for _, fila in salida.iterrows():
        mismo = perdedoras[(perdedoras["_ini"] <= fila["_fin"]) & (perdedoras["_fin"] >= fila["_ini"])]
        corridas = mismo[["fold", "algoritmo", "semilla"]].drop_duplicates().sort_values(["fold", "semilla"])
        conteos.append(len(corridas))
        detalles.append("; ".join(f"f{r.fold}/{r.algoritmo}/s{r.semilla}" for r in corridas.itertuples()))
    salida["corridas_mismo_evento"] = conteos
    salida["corridas_detalle"] = detalles
    return salida.drop(columns=["_ini", "_fin"]).reset_index(drop=True)


def correlacion_con_btc(curva: pd.Series, datos: dict) -> float:
    """Correlación de Pearson entre los retornos horarios del agente y los de BTC."""
    btc = pd.Series(datos["close"], index=pd.DatetimeIndex(datos["timestamp"])).pct_change()
    r = curva.pct_change()
    alineado = pd.concat([r, btc], axis=1, join="inner").dropna()
    if alineado.iloc[:, 0].std() == 0:
        return np.nan
    return float(alineado.corr().iloc[0, 1])


def participacion_volumen(bitacora: pd.DataFrame, capitales=(1e5, 1e6, 1e7, 1e8, 50 * 1e7)) -> pd.DataFrame:
    """Fracción del volumen horario (Volume USDT) de la barra de entrada que se consumiría.

    El nocional escala linealmente con el capital porque el tamaño es una
    fracción fija; 50 x 1e7 representa 50 fondos de 10 M USDT con la misma señal.
    """
    filas = []
    for capital in capitales:
        nocional = bitacora["nocional"] / bitacora["capital_antes"] * capital
        part = nocional / bitacora["volumen_usdt_entrada"].replace(0, np.nan)
        filas.append({"capital": capital, "participacion_mediana": part.median(),
                      "participacion_p95": part.quantile(0.95), "participacion_max": part.max(),
                      "pct_operaciones_sobre_10pct": float((part > 0.10).mean())})
    return pd.DataFrame(filas)


def registrar_acceso_prueba(ruta_config: Path, etapa: str, uso: str) -> None:
    """Agrega a ``test_access_log.json`` una entrada por cada etapa que lee el periodo de prueba.

    Cada entrada guarda la fecha, la etapa, para qué se usó y el SHA-256 de la
    configuración congelada: todas deben tener el mismo hash (nada cambió entre accesos).
    """
    ruta_log = DIR_ARTEFACTOS / "test_access_log.json"
    accesos = json.loads(ruta_log.read_text(encoding="utf-8")) if ruta_log.exists() else []
    accesos.append({"fecha": datetime.now().isoformat(timespec="seconds"), "etapa": etapa, "uso": uso,
                    "config_congelada": ruta_config.name,
                    "sha256_config": hashlib.sha256(ruta_config.read_bytes()).hexdigest()})
    ruta_log.write_text(json.dumps(accesos, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Etapa de prueba (se ejecuta una sola vez, con la configuración congelada)
# ---------------------------------------------------------------------------

#: Escenarios de fallas de producción (sección 3.10) sobre la política congelada.
ESCENARIOS = {
    "base": {},
    "tp_first": {"intrabar": "tp_first"},
    "retraso_1_barra": {"retraso_obs": 1},
    "costo_x2": {"costo": 2 * CONFIG_BASE["costo"]},
    "slippage_5bps": {"slippage": 0.0005},
    "costo_x2_slippage_5bps": {"costo": 2 * CONFIG_BASE["costo"], "slippage": 0.0005},
}


def metricas_benchmark(curva: pd.Series, periodos_anio: float) -> dict:
    """Métricas de un benchmark de una sola operación (compra al inicio, venta al final)."""
    m = metricas_curva(curva, periodos_anio)
    horas = (curva.index[-1] - curva.index[0]).total_seconds() / 3600
    m.update({"n_operaciones": 1, "hit_rate": float(m["retorno_total"] > 0), "duracion_promedio_h": horas,
              "rotacion_anual": 2 * curva.iloc[0] / curva.mean() * HORAS_ANIO / horas,
              "pct_barras_ambiguas": 0.0, "pct_tiempo_en_mercado": 1.0})
    return m


def lineas_base(datos: dict, periodo: str, semillas_aleatorio=range(5)) -> list[dict]:
    """Aleatorio (varias semillas), siempre largo y siempre plano, con costos."""
    politicas = [("aleatorio", s, politica_aleatoria(s)) for s in semillas_aleatorio]
    politicas += [("siempre_largo", 0, politica_constante(1)), ("siempre_plano", 0, politica_constante(0))]
    filas = []
    for nombre, semilla, politica in politicas:
        res = ejecutar_politica(datos, periodo, politica)
        filas.append({"fold": datos["fold"], "periodo": periodo, "estrategia": nombre, "semilla": semilla,
                      **metricas_estrategia(res)})
    return filas


def evaluar_prueba(ruta_config: Path, datos_por_fold: dict, features: pd.DataFrame,
                   sp: pd.DataFrame, clases: dict) -> dict:
    """ÚNICA función que ejecuta políticas aprendidas en el periodo de prueba.

    Solo lee ``config_congelada.json`` (configuración y rutas de los modelos ya
    entrenados) y deja registro del acceso en ``test_access_log.json``.

    Args:
        ruta_config: ruta de la configuración congelada.
        datos_por_fold: salida de ``data.preparar_fold`` por fold.
        features: variables en crudo (para guardar el estado de cada entrada).
        sp: precios diarios del S&P 500 (solo benchmark).
        clases: ``{"DQN": clase, "PPO": clase}`` para cargar los modelos.

    Returns:
        Diccionario con las tablas por semilla, por fold y las curvas de capital.
    """
    congelada = json.loads(ruta_config.read_text(encoding="utf-8"))
    registrar_acceso_prueba(ruta_config, "evaluacion_prueba",
                            "métricas de la política congelada, benchmarks y líneas base (única evaluación)")
    por_semilla, bitacoras, curvas, benchmarks, base_test, largo = [], [], {}, {}, [], []
    for fold_txt, cfg in congelada["folds"].items():
        fold, datos = int(fold_txt), datos_por_fold[int(fold_txt)]
        for alg in ("DQN", "PPO"):
            for semilla, ruta in cfg[alg]["modelos"].items():
                modelo = clases[alg].load(RAIZ / ruta, device="cpu")
                res = ejecutar_politica(datos, "test", politica_modelo(modelo), cfg[alg]["config_env"])
                por_semilla.append({"fold": fold, "estrategia": alg, "semilla": int(semilla),
                                    **metricas_estrategia(res),
                                    "corr_btc": correlacion_con_btc(res["curva"], datos)})
                curvas[(fold, alg, int(semilla))] = res["curva"]
                if alg == congelada["algoritmo_principal"]:
                    bitacoras.append(bitacora_con_estado(res["bitacora"], features, fold, int(semilla), alg))
        bh = curva_comprar_mantener(datos, "test")
        benchmarks[fold] = {"comprar_mantener_btc": bh, "sp500": curva_sp500(sp, bh.index[1], bh.index[-1])}
        base_test += lineas_base(datos, "test")
        largo.append(descomponer_siempre_largo(datos, bh))
    return {"congelada": congelada, "por_semilla": pd.DataFrame(por_semilla),
            "bitacoras": pd.concat(bitacoras, ignore_index=True), "curvas": curvas,
            "benchmarks": benchmarks, "lineas_base_test": pd.DataFrame(base_test),
            "siempre_largo": pd.DataFrame(largo)}


def descomponer_siempre_largo(datos: dict, bh: pd.Series) -> dict:
    """Separa el resultado de "siempre largo" en prueba en dirección del mercado, gestor y costos.

    Se corre la misma política con costo 0.125% y con costo 0. Las diferencias,
    en log-retorno (que suma entre efectos):
    - mercado = ln(1 + R_BTC): comprar y mantener (con sus dos comisiones);
    - gestor = ln(1 + R_sin_costos) - ln(1 + R_BTC): salir por SL/TP/horizonte y
      re-entrar al open siguiente, sin comisiones;
    - costos = ln(1 + R_con_costos) - ln(1 + R_sin_costos): comisiones de cada operación.
    """
    con = ejecutar_politica(datos, "test", politica_constante(1))
    sin = ejecutar_politica(datos, "test", politica_constante(1), {"costo": 0.0})
    r_con, r_sin = con["capital_final"] / CONFIG_BASE["capital_inicial"] - 1, sin["capital_final"] / CONFIG_BASE["capital_inicial"] - 1
    r_btc = bh.iloc[-1] / bh.iloc[0] - 1
    return {"fold": datos["fold"], "n_operaciones": len(con["bitacora"]),
            "comisiones_usdt": float(con["bitacora"]["costos"].sum()),
            "comisiones_pct_capital_inicial": float(con["bitacora"]["costos"].sum() / CONFIG_BASE["capital_inicial"]),
            "retorno_total_con_costos": r_con, "retorno_total_sin_costos": r_sin,
            "retorno_total_comprar_mantener": r_btc,
            "log_mercado": np.log1p(r_btc), "log_gestor": np.log1p(r_sin) - np.log1p(r_btc),
            "log_costos": np.log1p(r_con) - np.log1p(r_sin),
            "log_costos_teorico": len(con["bitacora"]) * 2 * np.log(1 - CONFIG_BASE["costo"])}


def tabla_metricas(prueba: dict) -> pd.DataFrame:
    """Construye ``metrics_summary.csv``: por fold y agregado (media y desviación entre folds).

    Las filas de DQN/PPO y del aleatorio son la media entre semillas del fold;
    la desviación entre semillas se guarda en columnas ``desv_semillas_*``.
    """
    filas = []
    for fold, bench in prueba["benchmarks"].items():
        ref = {"comprar_mantener_btc": metricas_benchmark(bench["comprar_mantener_btc"], HORAS_ANIO),
               "sp500": metricas_benchmark(bench["sp500"], DIAS_ANIO_SP)}
        bloque = [{"fold": fold, "estrategia": nombre, **m} for nombre, m in ref.items()]
        for fuente in (prueba["por_semilla"], prueba["lineas_base_test"]):
            for nombre, g in fuente[fuente["fold"] == fold].groupby("estrategia", sort=False):
                numericas = g.drop(columns=["fold", "estrategia", "semilla", "periodo"], errors="ignore")
                fila = {"fold": fold, "estrategia": nombre, **numericas.mean().to_dict(), "n_semillas": len(g)}
                if len(g) > 1:
                    fila["desv_semillas_sharpe"] = g["sharpe"].std()
                    fila["desv_semillas_retorno_total"] = g["retorno_total"].std()
                bloque.append(fila)
        for fila in bloque:
            fila["alfa_vs_btc"] = fila["retorno_anualizado"] - ref["comprar_mantener_btc"]["retorno_anualizado"]
            fila["alfa_vs_sp500"] = fila["retorno_anualizado"] - ref["sp500"]["retorno_anualizado"]
        filas += bloque
    tabla = pd.DataFrame(filas)
    numericas = tabla.columns.drop(["fold", "estrategia"])
    agregados = []
    for nombre, g in tabla.groupby("estrategia", sort=False):
        agregados.append({"fold": "media", "estrategia": nombre, **g[numericas].mean().to_dict()})
        agregados.append({"fold": "desv", "estrategia": nombre, **g[numericas].std().to_dict()})
    return pd.concat([tabla, pd.DataFrame(agregados)], ignore_index=True)


def pct_barras_rango_ambiguo(datos: dict, periodo: str, k: float) -> float:
    """Fracción de barras cuyo rango High-Low alcanza 2k ATR (de la barra previa).

    Solo en esas barras pueden tocarse SL y TP a la vez (están a k ATR por
    debajo y por encima de la entrada), así que es la cota superior de las
    operaciones que el supuesto intrabarra podría afectar.
    """
    ini, fin = datos["periodos"][periodo]
    rango = (datos["high"] - datos["low"])[ini:fin + 1] / datos["open"][ini:fin + 1]
    return float((rango >= 2 * k * datos["atr_rel"][ini - 1:fin]).mean())


def periodo_mayor_drawdown(curva: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp, float]:
    """Pico y valle del máximo drawdown de una curva de capital."""
    dd = curva / curva.cummax() - 1
    valle = dd.idxmin()
    pico = curva.loc[:valle].idxmax()
    return pico, valle, float(dd.min())


def experimentos_robustez(prueba: dict, datos_por_fold: dict, clases: dict) -> pd.DataFrame:
    """Fallas de producción con la política principal congelada (sección 3.10).

    Para cada fold y semilla re-ejecuta la prueba bajo cada escenario de
    ``ESCENARIOS``. Además, con los modelos del fold 4 (entrenados hasta 2024)
    evalúa 2018 y 2022 como escenarios de régimen; esos años están DENTRO de su
    entrenamiento, así que el resultado es una cota optimista.
    """
    congelada = prueba["congelada"]
    alg = congelada["algoritmo_principal"]
    registrar_acceso_prueba(DIR_ARTEFACTOS / "config_congelada.json", "fallas_produccion_3.10",
                            "re-ejecución de la política congelada bajo escenarios; no se usa para decidir nada")
    filas = []
    for fold_txt, cfg in congelada["folds"].items():
        fold, datos = int(fold_txt), datos_por_fold[int(fold_txt)]
        for semilla, ruta in cfg[alg]["modelos"].items():
            politica = politica_modelo(clases[alg].load(RAIZ / ruta, device="cpu"))
            for escenario, cambio in ESCENARIOS.items():
                res = ejecutar_politica(datos, "test", politica, {**cfg[alg]["config_env"], **cambio})
                filas.append({"fold": fold, "semilla": int(semilla), "escenario": escenario,
                              "periodo": "test", **metricas_estrategia(res)})
            if fold == 4:
                ts = pd.Series(datos["timestamp"])
                for anio in (2018, 2022):
                    pos = np.flatnonzero(ts.dt.year == anio)
                    regimen = {**datos, "periodos": {**datos["periodos"], "test": (int(pos[0]), int(pos[-1]))}}
                    res = ejecutar_politica(regimen, "test", politica, cfg[alg]["config_env"])
                    filas.append({"fold": fold, "semilla": int(semilla), "escenario": f"regimen_{anio}_in_sample",
                                  "periodo": str(anio), **metricas_estrategia(res)})
    tabla = pd.DataFrame(filas).assign(analisis="fallas_produccion_3.10", agregacion=AGREGACION_CORRIDA)
    resumen = _media_corridas(tabla, ["escenario", "periodo"])
    capacidad = participacion_volumen(prueba["bitacoras"]).assign(
        escenario="capacidad", fold="todos", analisis="capacidad_3.10",
        agregacion="sobre todas las operaciones de prueba (4 folds x 5 semillas)")
    return pd.concat([tabla, resumen, capacidad], ignore_index=True)


#: Etiquetas de agregación para ``robustness_results.csv``.
AGREGACION_CORRIDA = "corrida individual (fold, semilla); retornos = retorno total y anualizado del periodo"
AGREGACION_MEDIA = ("media de 4 folds x 5 semillas (= media entre folds de la media por fold); "
                    "retorno_total = retorno total del periodo de prueba, retorno_anualizado = su versión anualizada")


def _media_corridas(tabla: pd.DataFrame, claves: list[str]) -> pd.DataFrame:
    """Fila resumen por escenario: media de todas las corridas (fold, semilla)."""
    return (tabla.drop(columns=["semilla", "agregacion"]).groupby(claves + ["analisis"], sort=False)
            .mean(numeric_only=True).reset_index()
            .assign(fold="media_folds_semillas", agregacion=AGREGACION_MEDIA))


#: Distancias de SL/TP (en ATR) del análisis de sensibilidad intrabarra; 3.5 es la elegida.
K_SENSIBILIDAD = (1.0, 2.0, 3.5)


def sensibilidad_intrabarra(prueba: dict, datos_por_fold: dict, clases: dict) -> pd.DataFrame:
    """Análisis de sensibilidad POSTERIOR del supuesto intrabarra (stop_first vs tp_first).

    Con la política congelada, sin reentrenar, cambia k_sl = k_tp = k para que
    haya barras que toquen ambos niveles, y corre la prueba con cada regla. No se
    usa para ninguna decisión: igual que el resto de la sección 3.10, solo mide.
    También reporta la fracción de barras cuyo rango alcanza 2k ATR (cota
    superior de las operaciones que el supuesto puede afectar).
    """
    congelada = prueba["congelada"]
    alg = congelada["algoritmo_principal"]
    # Siempre se incluye el k congelado de cada fold, aunque no esté en K_SENSIBILIDAD.
    ks = sorted(set(K_SENSIBILIDAD) | {cfg[alg]["config_env"]["k_sl"] for cfg in congelada["folds"].values()})
    registrar_acceso_prueba(DIR_ARTEFACTOS / "config_congelada.json", "sensibilidad_intrabarra_posterior",
                            f"stop_first vs tp_first con k = {ks} ATR; análisis posterior, no se usa para decidir")
    filas, rangos = [], []
    for fold_txt, cfg in congelada["folds"].items():
        fold, datos = int(fold_txt), datos_por_fold[int(fold_txt)]
        for k in ks:
            rangos.append({"fold": fold, "escenario": "rango_ambiguo", "k_atr": k,
                           "pct_barras_rango_ambiguo": pct_barras_rango_ambiguo(datos, "test", k),
                           "analisis": "sensibilidad_intrabarra_posterior",
                           "agregacion": "fracción de barras de prueba del fold"})
        for semilla, ruta in cfg[alg]["modelos"].items():
            politica = politica_modelo(clases[alg].load(RAIZ / ruta, device="cpu"))
            for k in ks:
                for regla in ("stop_first", "tp_first"):
                    config = {**cfg[alg]["config_env"], "k_sl": k, "k_tp": k, "intrabar": regla}
                    res = ejecutar_politica(datos, "test", politica, config)
                    filas.append({"fold": fold, "semilla": int(semilla), "escenario": f"intrabarra_k{k:g}_{regla}",
                                  "periodo": "test", "k_atr": k, "intrabar": regla, **metricas_estrategia(res)})
    tabla = pd.DataFrame(filas).assign(analisis="sensibilidad_intrabarra_posterior", agregacion=AGREGACION_CORRIDA)
    resumen = _media_corridas(tabla, ["escenario", "periodo", "k_atr", "intrabar"])
    return pd.concat([tabla, resumen, pd.DataFrame(rangos)], ignore_index=True)
