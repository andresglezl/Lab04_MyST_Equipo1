"""Carga, limpieza, variables causales, normalización y análisis de datos.

Convención temporal (supuesto de llenado): toda variable de la fila ``t`` usa
solo información disponible al CIERRE de la barra ``t``. La decisión que se toma
con esa información se ejecuta al OPEN de la barra ``t+1`` (ver ``env.py``).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from statsmodels.tsa.stattools import adfuller, kpss

RAIZ = Path(__file__).resolve().parents[1]
RUTA_CSV = RAIZ / "data" / "Binance_BTCUSDT_1h.csv"
DIR_ARTEFACTOS = RAIZ / "artifacts"

#: Registros que declara el PDF de lineamientos (sección 3.1).
REGISTROS_PDF = 75_558

#: Folds walk-forward de ventana expansiva (sección 3.6 del PDF). Todas las
#: fechas son inclusivas; el entrenamiento siempre empieza en la primera barra.
FOLDS = {
    1: {"fin_train": "2021-12-31 23:59", "val": ("2022-01-01", "2022-12-31 23:59"), "test": ("2023-01-01", "2023-12-31 23:59")},
    2: {"fin_train": "2022-12-31 23:59", "val": ("2023-01-01", "2023-12-31 23:59"), "test": ("2024-01-01", "2024-12-31 23:59")},
    3: {"fin_train": "2023-12-31 23:59", "val": ("2024-01-01", "2024-12-31 23:59"), "test": ("2025-01-01", "2025-12-31 23:59")},
    4: {"fin_train": "2024-12-31 23:59", "val": ("2025-01-01", "2025-12-31 23:59"), "test": ("2026-01-01", "2026-04-30 23:59")},
}

#: Barras iniciales que se descartan porque las ventanas rodantes más largas
#: (168 h) todavía no tienen historia completa.
WARMUP = 168

#: Familias de variables del estado de información/creencia (para la ablación).
FAMILIAS = {
    "retornos": ["ret_1h", "ret_4h", "ret_12h", "ret_24h", "ret_72h"],
    "volatilidad": ["vol_24h", "vol_168h", "atr_14_rel", "rango_hl"],
    "actividad": ["volumen_z", "trades_z", "gap_horas"],
    "calendario": ["hora_sin", "hora_cos", "dia_sin", "dia_cos"],
    "creencia": ["kf_mu", "kf_std", "kf_z", "ewma_vol"],
}
COLUMNAS_FEATURES = [c for cols in FAMILIAS.values() for c in cols]

#: Recorte de la observación normalizada, en desviaciones estándar.
CLIP_Z = 5.0

#: Factor de suavizamiento EWMA de la varianza (RiskMetrics, lambda = 0.94).
LAMBDA_EWMA = 0.94

#: Cociente señal/ruido q = Q / mediana(r^2) del filtro de Kalman de la deriva.
#: La ganancia estacionaria es K ~ sqrt(q) = 0.014, es decir, una vida media de
#: ln(2)/K ~ 48 h: más larga que el horizonte de tenencia, para que mu_t sea una
#: tendencia y no ruido de la última barra.
Q_RELATIVO = 2e-4


# ---------------------------------------------------------------------------
# Carga y limpieza
# ---------------------------------------------------------------------------

def cargar_datos(ruta: Path = RUTA_CSV) -> tuple[pd.DataFrame, dict]:
    """Lee el CSV de Canvas, lo limpia y regresa las barras únicas en orden.

    Problemas que se manejan explícitamente:
    - primera línea de banner (``skiprows=1``);
    - orden descendente del archivo (se ordena ascendente);
    - ``Unix`` mezcla milisegundos y microsegundos, por eso se usa ``Date``;
    - ``Date`` mezcla formatos con y sin ``.000`` (``format="mixed"``);
    - marcas duplicadas: se verifica que su OHLCV sea idéntico y se descartan.
    No se interpola ninguna barra faltante.

    Returns:
        Tupla ``(df, resumen)`` con el DataFrame limpio (índice entero 0..n-1)
        y un diccionario con los conteos de la limpieza.
    """
    crudo = pd.read_csv(ruta, skiprows=1)
    crudo["timestamp"] = pd.to_datetime(crudo["Date"], format="mixed")
    crudo = crudo.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                                  "Volume BTC": "volumen_btc", "Volume USDT": "volumen_usdt",
                                  "tradecount": "trades"})
    columnas = ["open", "high", "low", "close", "volumen_btc", "volumen_usdt", "trades"]

    duplicadas = crudo[crudo["timestamp"].duplicated(keep=False)]
    variantes = duplicadas.groupby("timestamp")[columnas].nunique().max(axis=1)
    if (variantes > 1).any():
        raise ValueError("Hay timestamps duplicados con OHLCV distinto; no se pueden descartar sin revisar.")

    df = (crudo.drop_duplicates("timestamp").sort_values("timestamp")
          .reset_index(drop=True)[["timestamp", *columnas]])

    horas = df["timestamp"].diff().dt.total_seconds().div(3600)
    rejilla = pd.date_range(df["timestamp"].min().floor("h"), df["timestamp"].max(), freq="h")
    huecos = horas[horas > 1.5]
    ohlc_invalido = ((df["high"] < df[["open", "close"]].max(axis=1))
                     | (df["low"] > df[["open", "close"]].min(axis=1))
                     | (df[["open", "high", "low", "close"]] <= 0).any(axis=1))
    resumen = {
        "filas_crudas": int(len(crudo)),
        "unix_13_digitos": int((crudo["Unix"].astype(str).str.len() == 13).sum()),
        "unix_16_digitos": int((crudo["Unix"].astype(str).str.len() == 16).sum()),
        "filas_duplicadas": int(len(duplicadas)),
        "timestamps_duplicados": int(duplicadas["timestamp"].nunique()),
        "rango_duplicados": [str(duplicadas["timestamp"].min()), str(duplicadas["timestamp"].max())],
        "barras_unicas": int(len(df)),
        "registros_pdf": REGISTROS_PDF,
        "diferencia_vs_pdf": int(len(df) - REGISTROS_PDF),
        "horas_en_rejilla": int(len(rejilla)),
        "horas_faltantes": int(len(rejilla) - len(df)),
        "numero_huecos": int(len(huecos)),
        "hueco_maximo_horas": float(huecos.max()),
        "huecos_mayores_24h": int((huecos > 24).sum()),
        "barras_fuera_de_hora_exacta": int((df["timestamp"] != df["timestamp"].dt.floor("h")).sum()),
        "barras_volumen_cero": int((df["volumen_usdt"] <= 0).sum()),
        "barras_ohlc_inconsistentes": int(ohlc_invalido.sum()),
        "inicio": str(df["timestamp"].iloc[0]),
        "fin": str(df["timestamp"].iloc[-1]),
    }
    return df, resumen


# ---------------------------------------------------------------------------
# Variables causales
# ---------------------------------------------------------------------------

def varianza_referencia_kalman(df: pd.DataFrame) -> float:
    """Mediana de r^2 en el entrenamiento del fold 1 (2017-08 a 2021-12).

    Ese periodo está contenido en el entrenamiento de los cuatro folds, así que
    usarlo para fijar Q no filtra información de validación ni de prueba.
    """
    r = np.log(df["close"]).diff()
    en_fold1 = df["timestamp"] <= pd.Timestamp(FOLDS[1]["fin_train"])
    return float(np.nanmedian(r[en_fold1] ** 2))


def filtro_kalman_deriva(r: np.ndarray, varianza_obs: np.ndarray, horas_gap: np.ndarray,
                         q: float) -> tuple[np.ndarray, np.ndarray]:
    """Filtro de Kalman local-level sobre el retorno horario (estado de creencia).

    Modelo:  mu_t = mu_{t-1} + w_t,  w_t ~ N(0, Q)     (deriva que cambia despacio)
             r_t  = mu_t + v_t,      v_t ~ N(0, R_t)   (retorno observado)
    R_t es la varianza EWMA hasta t-1: el ruido de observación crece con la
    volatilidad reciente, lo que hace que la incertidumbre P_t no sea constante.
    En un hueco de g horas sin datos se aplican g predicciones extra (P crece).

    Returns:
        Tupla ``(mu, P)`` con la estimación posterior y su varianza, por barra.
    """
    n = len(r)
    mu, P = np.full(n, np.nan), np.full(n, np.nan)
    m, p = 0.0, 1e-4
    for t in range(n):
        if np.isnan(r[t]) or np.isnan(varianza_obs[t]):
            continue
        p = p + q * (1.0 + horas_gap[t])         # predicción (incluye horas faltantes)
        ganancia = p / (p + varianza_obs[t])      # K_t = P_{t|t-1} / (P_{t|t-1} + R_t)
        m = m + ganancia * (r[t] - m)             # actualización de la media
        p = (1.0 - ganancia) * p                  # actualización de la varianza
        mu[t], P[t] = m, p
    return mu, P


def calcular_features(df: pd.DataFrame, varianza_ref: float) -> pd.DataFrame:
    """Calcula todas las variables causales sobre las barras existentes.

    Cada columna en la fila t usa solo filas <= t (ventanas rodantes hacia
    atrás, EWMA con ``adjust=False`` y una recursión de Kalman hacia adelante).
    Las ventanas se miden en barras: si hay un hueco, una ventana de 24 barras
    abarca más de 24 horas; ``gap_horas`` le dice al agente que eso ocurrió.

    Args:
        df: barras limpias de ``cargar_datos``.
        varianza_ref: escala de Q del filtro de Kalman (ver
            ``varianza_referencia_kalman``).

    Returns:
        DataFrame con las columnas de ``COLUMNAS_FEATURES`` alineado con ``df``.
    """
    c, h, l = df["close"], df["high"], df["low"]
    logc = np.log(c)
    r = logc.diff()
    f = pd.DataFrame(index=df.index)

    for k in (1, 4, 12, 24, 72):
        f[f"ret_{k}h"] = logc - logc.shift(k)

    f["vol_24h"] = r.rolling(24).std()
    f["vol_168h"] = r.rolling(168).std()
    rango_verdadero = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    f["atr_14_rel"] = rango_verdadero.ewm(alpha=1 / 14, adjust=False).mean() / c
    f["rango_hl"] = np.log(h / l)

    for nombre, serie in (("volumen_z", df["volumen_usdt"]), ("trades_z", df["trades"])):
        x = np.log1p(serie)
        f[nombre] = (x - x.rolling(168).mean()) / x.rolling(168).std()
    horas = df["timestamp"].diff().dt.total_seconds().div(3600)
    huecos = (horas - 1).clip(lower=0).round().fillna(0)
    f["gap_horas"] = np.log1p(huecos)

    hora = df["timestamp"].dt.hour
    dia = df["timestamp"].dt.day_of_week
    f["hora_sin"], f["hora_cos"] = np.sin(2 * np.pi * hora / 24), np.cos(2 * np.pi * hora / 24)
    f["dia_sin"], f["dia_cos"] = np.sin(2 * np.pi * dia / 7), np.cos(2 * np.pi * dia / 7)

    varianza_ewma = (r ** 2).ewm(alpha=1 - LAMBDA_EWMA, adjust=False).mean()
    mu, P = filtro_kalman_deriva(r.to_numpy(), varianza_ewma.shift(1).to_numpy(),
                                 huecos.to_numpy(), Q_RELATIVO * varianza_ref)
    f["kf_mu"] = mu
    f["kf_std"] = np.sqrt(P)
    f["kf_z"] = mu / np.sqrt(P)
    f["ewma_vol"] = np.sqrt(varianza_ewma)
    return f[COLUMNAS_FEATURES]


def objetivo_futuro(df: pd.DataFrame, horizonte: int) -> pd.Series:
    """Log-retorno futuro a ``horizonte`` barras: log(C_{t+H} / C_t).

    Usa información POSTERIOR a t: solo sirve para ``feature_analysis`` y nunca
    entra en la observación del agente.
    """
    logc = np.log(df["close"])
    return logc.shift(-horizonte) - logc


# ---------------------------------------------------------------------------
# Folds y normalización
# ---------------------------------------------------------------------------

def indices_fold(df: pd.DataFrame, fold: int) -> dict[str, tuple[int, int]]:
    """Índices enteros inclusivos ``(inicio, fin)`` de train/val/test de un fold.

    El entrenamiento empieza después del warm-up de las ventanas rodantes.
    """
    ts = df["timestamp"]
    spec = FOLDS[fold]

    def rango(ini, fin):
        pos = np.flatnonzero((ts >= pd.Timestamp(ini)) & (ts <= pd.Timestamp(fin)))
        return int(pos[0]), int(pos[-1])

    fin_train = int(np.flatnonzero(ts <= pd.Timestamp(spec["fin_train"]))[-1])
    return {"train": (WARMUP, fin_train), "val": rango(*spec["val"]), "test": rango(*spec["test"])}


def ajustar_normalizador(features: pd.DataFrame, inicio: int, fin: int) -> dict:
    """Media y desviación estándar por columna, SOLO con filas [inicio, fin] (train)."""
    bloque = features.iloc[inicio:fin + 1]
    return {"media": bloque.mean().to_dict(), "desv": bloque.std().replace(0, 1.0).to_dict(),
            "filas_ajuste": [int(inicio), int(fin)], "clip_z": CLIP_Z}


def aplicar_normalizador(features: pd.DataFrame, params: dict) -> np.ndarray:
    """Aplica el z-score congelado del fold y recorta a [-CLIP_Z, CLIP_Z].

    Las filas sin historia suficiente (NaN del warm-up) quedan en 0.
    """
    cols = list(params["media"])
    z = (features[cols] - pd.Series(params["media"])) / pd.Series(params["desv"])
    return z.clip(-CLIP_Z, CLIP_Z).fillna(0.0).to_numpy(dtype=np.float32)


def guardar_normalizador(params: dict, fold: int) -> Path:
    """Guarda los parámetros del normalizador en ``artifacts/normalizer_fold_k.json``."""
    ruta = DIR_ARTEFACTOS / f"normalizer_fold_{fold}.json"
    ruta.write_text(json.dumps(params, indent=2), encoding="utf-8")
    return ruta


def preparar_fold(df: pd.DataFrame, features: pd.DataFrame, fold: int) -> dict:
    """Ajusta y guarda el normalizador del fold y regresa lo que usa el entorno.

    Returns:
        Diccionario con la matriz de observación normalizada, los arreglos de
        precios, el ATR relativo en crudo (para SL/TP), los índices de los
        periodos y el nombre de cada columna.
    """
    idx = indices_fold(df, fold)
    params = ajustar_normalizador(features, *idx["train"])
    guardar_normalizador(params, fold)
    return {
        "fold": fold,
        "obs": aplicar_normalizador(features, params),
        "columnas": list(features.columns),
        "open": df["open"].to_numpy(float), "high": df["high"].to_numpy(float),
        "low": df["low"].to_numpy(float), "close": df["close"].to_numpy(float),
        "volumen_usdt": df["volumen_usdt"].to_numpy(float),
        "timestamp": df["timestamp"].to_numpy(),
        "atr_rel": features["atr_14_rel"].to_numpy(float),
        "periodos": idx,
    }


# ---------------------------------------------------------------------------
# Análisis (solo con datos de entrenamiento)
# ---------------------------------------------------------------------------

def pruebas_estacionariedad(x: pd.Series, max_obs: int = 20_000) -> tuple[float, float]:
    """p-valores de ADF (H0: raíz unitaria) y KPSS (H0: estacionaria).

    Para acotar el tiempo de cómputo se usa un rezago fijo de 24 h y, si la serie
    es más larga, las últimas ``max_obs`` observaciones contiguas del bloque.
    """
    x = x.dropna().iloc[-max_obs:]
    if x.std() == 0:
        return float("nan"), float("nan")
    p_adf = adfuller(x, maxlag=24, autolag=None, result_object=False)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # KPSS avisa cuando el p-valor sale de su tabla (0.01-0.10)
        p_kpss = kpss(x, regression="c", nlags=24)[1]
    return float(p_adf), float(p_kpss)


def analisis_features(df: pd.DataFrame, features: pd.DataFrame, fold: int, horizonte: int) -> pd.DataFrame:
    """Relación de cada variable con el retorno futuro, solo en el train del fold.

    El objetivo se recorta ``horizonte`` barras antes del fin del entrenamiento
    para que no mire hacia validación.

    Returns:
        DataFrame con familia, información mutua, Pearson, Spearman, p-valores
        ADF/KPSS y la autocorrelación de rezago 1 de cada variable.
    """
    ini, fin = indices_fold(df, fold)["train"]
    y = objetivo_futuro(df, horizonte).iloc[ini:fin + 1 - horizonte]
    X = features.iloc[ini:fin + 1 - horizonte]
    validas = X.notna().all(axis=1) & y.notna()
    X, y = X[validas], y[validas]
    mi = mutual_info_regression(X.to_numpy(), y.to_numpy(), n_neighbors=3, random_state=0)
    familia_de = {c: fam for fam, cols in FAMILIAS.items() for c in cols}
    filas = []
    for j, col in enumerate(X.columns):
        p_adf, p_kpss = pruebas_estacionariedad(X[col])
        filas.append({
            "fold": fold, "feature": col, "familia": familia_de[col], "horizonte_objetivo_h": horizonte,
            "informacion_mutua": mi[j],
            "pearson": stats.pearsonr(X[col], y)[0], "spearman": stats.spearmanr(X[col], y)[0],
            "adf_pvalor": p_adf, "kpss_pvalor": p_kpss, "autocorr_lag1": X[col].autocorr(1),
            "n_obs": int(len(y)), "inicio_train": str(df["timestamp"].iloc[ini]),
            "fin_train": str(df["timestamp"].iloc[fin]),
        })
    return pd.DataFrame(filas)


def analisis_horizonte(df: pd.DataFrame, features: pd.DataFrame, fold: int,
                       horizontes=(1, 4, 8, 12, 24, 48)) -> pd.DataFrame:
    """Evidencia de entrenamiento para elegir H, SL y TP.

    Para cada horizonte h calcula: la autocorrelación de |r| al rezago h
    (persistencia de la volatilidad), la información mutua de ``kf_z`` y
    ``ret_24h`` con el retorno futuro a h, y las excursiones máximas
    favorable/adversa (MFE/MAE) de una posición larga en unidades de ATR.
    """
    ini, fin = indices_fold(df, fold)["train"]
    r = np.log(df["close"]).diff()
    atr = features["atr_14_rel"]
    abs_r = r.iloc[ini:fin + 1].abs()
    filas = []
    for h in horizontes:
        y = objetivo_futuro(df, h)
        sel = slice(ini, fin + 1 - h)
        datos = pd.concat([features[["kf_z", "ret_24h"]].iloc[sel], y.iloc[sel]], axis=1).dropna()
        datos = datos.iloc[::4]   # submuestra para acotar el costo del estimador k-NN de MI
        mi = mutual_info_regression(datos.iloc[:, :2].to_numpy(), datos.iloc[:, 2].to_numpy(),
                                    n_neighbors=3, random_state=0)
        # Excursiones de una entrada al open de t+1 durante las h barras siguientes.
        entrada = df["open"].shift(-1)
        maximo = df["high"][::-1].rolling(h).max()[::-1].shift(-1)
        minimo = df["low"][::-1].rolling(h).min()[::-1].shift(-1)
        mfe = ((maximo / entrada - 1) / atr).iloc[sel].dropna()
        mae = ((1 - minimo / entrada) / atr).iloc[sel].dropna()
        filas.append({
            "fold": fold, "horizonte_h": h, "acf_abs_ret": abs_r.autocorr(h),
            "mi_kf_z": mi[0], "mi_ret_24h": mi[1],
            "std_ret_futuro": float(y.iloc[sel].std()),
            "mfe_mediana_atr": float(mfe.median()), "mae_mediana_atr": float(mae.median()),
            "mae_p75_atr": float(mae.quantile(0.75)), "mfe_p75_atr": float(mfe.quantile(0.75)),
        })
    return pd.DataFrame(filas)


def identificar_regimenes(df: pd.DataFrame, fin: int, umbral: float = 0.50) -> pd.DataFrame:
    """Segmenta el precio en regímenes con un zig-zag sobre cierres diarios.

    Un giro se confirma cuando el precio retrocede más de ``umbral`` desde el
    último extremo. Es análisis exploratorio ex post (no entra al modelo).
    Cada segmento se caracteriza por retorno, volatilidad anualizada, tendencia
    y máximo drawdown dentro del segmento.
    """
    datos = df.iloc[:fin + 1]
    diario = datos.set_index("timestamp")["close"].resample("D").last().dropna()
    giros, direccion, extremo_i = [0], 0, 0
    for i in range(1, len(diario)):
        p, ext = diario.iloc[i], diario.iloc[extremo_i]
        if direccion >= 0 and p > ext or direccion < 0 and p < ext:
            extremo_i = i
        elif direccion >= 0 and p < ext * (1 - umbral) or direccion < 0 and p > ext * (1 + umbral):
            giros.append(extremo_i)
            direccion, extremo_i = (-1 if direccion >= 0 else 1), i
    giros.append(len(diario) - 1)
    giros = sorted(set(giros))

    r_h = np.log(datos.set_index("timestamp")["close"]).diff()
    filas = []
    for a, b in zip(giros[:-1], giros[1:]):
        ini, fin_ = diario.index[a], diario.index[b] + pd.Timedelta(hours=23)
        precio = datos.set_index("timestamp")["close"].loc[ini:fin_]
        retorno = precio.iloc[-1] / precio.iloc[0] - 1
        dias = max((precio.index[-1] - precio.index[0]).days, 1)
        filas.append({
            "inicio": str(ini.date()), "fin": str(diario.index[b].date()), "dias": dias,
            "tipo": "alcista" if retorno > 0 else "bajista",
            "retorno_total": retorno,
            "tendencia_anualizada": (1 + retorno) ** (365 / dias) - 1,
            "vol_anualizada": r_h.loc[ini:fin_].std() * np.sqrt(8760),
            "max_drawdown": float((precio / precio.cummax() - 1).min()),
        })
    return pd.DataFrame(filas)


def deriva_features(datos: dict, periodos: dict[str, tuple[int, int]]) -> pd.DataFrame:
    """Qué tanto cambia la distribución de cada variable normalizada frente al train.

    Para cada periodo (por ejemplo 2018, 2022 o la prueba) calcula el estadístico
    de Kolmogorov-Smirnov contra el entrenamiento del fold y la fracción de
    observaciones que quedan recortadas en +-CLIP_Z (fuera del rango visto).
    """
    ini, fin = datos["periodos"]["train"]
    base = datos["obs"][ini:fin + 1]
    filas = []
    for nombre, (a, b) in periodos.items():
        bloque = datos["obs"][a:b + 1]
        for j, col in enumerate(datos["columnas"]):
            filas.append({"fold": datos["fold"], "periodo": nombre, "feature": col,
                          "ks": stats.ks_2samp(base[:, j], bloque[:, j]).statistic,
                          "pct_recortado": float((np.abs(bloque[:, j]) >= CLIP_Z).mean()),
                          "media_z": float(bloque[:, j].mean())})
    return pd.DataFrame(filas)
