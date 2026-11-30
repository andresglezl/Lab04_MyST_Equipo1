"""Figuras del laboratorio: EDA en PDF, curvas de entrenamiento, capital y análisis.

Todas las figuras llevan título, ejes con unidades y leyenda, con fuentes
grandes para que se lean proyectadas. Colores categóricos en orden fijo:
azul = estrategia (DQN), naranja = BTC, aqua = S&P 500, amarillo = PPO.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from data import pruebas_estacionariedad

AZUL, NARANJA, AQUA, AMARILLO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, VERDE, VIOLETA, ROJO = "#e87ba4", "#008300", "#6250d6", "#e34948"
GRIS, TINTA = "#8a8984", "#0b0b0b"
DPI = 170

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 13,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.8, "lines.linewidth": 2,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "text.color": TINTA, "axes.labelcolor": TINTA,
})


def _guardar(fig, ruta: Path) -> Path:
    """Guarda en PNG a ``DPI`` y cierra la figura."""
    fig.tight_layout()
    fig.savefig(ruta, dpi=DPI)
    plt.close(fig)
    return ruta


def _pagina_tabla(pdf: PdfPages, tabla: pd.DataFrame, titulo: str) -> None:
    """Agrega al PDF una página con una tabla legible."""
    fig, ax = plt.subplots(figsize=(13, 0.55 * len(tabla) + 1.8))
    ax.axis("off")
    t = ax.table(cellText=tabla.values, colLabels=tabla.columns, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    t.scale(1, 1.5)
    ax.set_title(titulo)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------

def generar_eda(df: pd.DataFrame, features: pd.DataFrame, resumen: dict, regimenes: pd.DataFrame,
                fin_train: int, ruta: Path) -> pd.DataFrame:
    """``btcusdt_eda.pdf`` con datos de entrenamiento del fold 4 (2017-08 a 2024-12).

    Páginas: limpieza, precio con regímenes, tabla de regímenes, distribución de
    retornos, ACF/PACF de r y r^2, y pruebas ADF/KPSS.

    Returns:
        Tabla de pruebas de estacionariedad (también va en el PDF).
    """
    train = df.iloc[:fin_train + 1]
    precio = train.set_index("timestamp")["close"]
    r = np.log(precio).diff().dropna()
    with PdfPages(ruta) as pdf:
        limpieza = pd.DataFrame([
            ("Filas crudas del CSV", resumen["filas_crudas"]),
            ("Unix en ms (13 dígitos) / en µs (16 dígitos)", f"{resumen['unix_13_digitos']} / {resumen['unix_16_digitos']}"),
            ("Filas duplicadas (timestamps distintos)", f"{resumen['filas_duplicadas']} ({resumen['timestamps_duplicados']})"),
            ("Rango de los duplicados", " a ".join(resumen["rango_duplicados"])),
            ("Barras únicas tras limpieza", resumen["barras_unicas"]),
            ("Registros que declara el PDF", resumen["registros_pdf"]),
            ("Diferencia contra el PDF", resumen["diferencia_vs_pdf"]),
            ("Horas faltantes en la rejilla horaria", resumen["horas_faltantes"]),
            ("Huecos (> 24 h)", f"{resumen['numero_huecos']} ({resumen['huecos_mayores_24h']})"),
            ("Hueco máximo (horas)", f"{resumen['hueco_maximo_horas']:.0f}"),
            ("Barras fuera de la hora exacta (feb-2018)", resumen["barras_fuera_de_hora_exacta"]),
            ("Barras con volumen cero", resumen["barras_volumen_cero"]),
            ("Barras OHLC inconsistentes", resumen["barras_ohlc_inconsistentes"]),
            ("Datos de esta EDA", f"entrenamiento del fold 4: {train['timestamp'].iloc[0]} a {train['timestamp'].iloc[-1]}"),
        ], columns=["Concepto", "Valor"])
        _pagina_tabla(pdf, limpieza, "Limpieza de datos de BTCUSDT 1h")

        fig, ax = plt.subplots(figsize=(13, 6.5))
        ax.semilogy(precio.index, precio, color=TINTA, linewidth=1.2, label="Cierre BTCUSDT")
        for _, reg in regimenes.iterrows():
            ax.axvspan(pd.Timestamp(reg["inicio"]), pd.Timestamp(reg["fin"]), alpha=0.15,
                       color=AQUA if reg["tipo"] == "alcista" else ROJO, linewidth=0)
        ax.plot([], [], color=AQUA, alpha=0.4, linewidth=10, label="Régimen alcista")
        ax.plot([], [], color=ROJO, alpha=0.4, linewidth=10, label="Régimen bajista")
        ax.set(title="Precio y regímenes (zig-zag de 50% sobre cierres diarios)", xlabel="Fecha",
               ylabel="Precio (USDT, escala log)")
        ax.legend(loc="upper left")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        tabla_reg = regimenes.assign(
            retorno_total=lambda d: (100 * d["retorno_total"]).map("{:+.0f}%".format),
            tendencia_anualizada=lambda d: (100 * d["tendencia_anualizada"]).map("{:+.0f}%".format),
            vol_anualizada=lambda d: (100 * d["vol_anualizada"]).map("{:.0f}%".format),
            max_drawdown=lambda d: (100 * d["max_drawdown"]).map("{:.0f}%".format))
        _pagina_tabla(pdf, tabla_reg, "Caracterización de regímenes (entrenamiento del fold 4)")

        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        rz = (r - r.mean()) / r.std()
        axes[0].hist(rz.clip(-10, 10), bins=200, density=True, color=AZUL, alpha=0.8,
                     label=f"Retornos 1h (asimetría {stats.skew(r):.2f}, curtosis exc. {stats.kurtosis(r):.1f})")
        x = np.linspace(-10, 10, 400)
        axes[0].plot(x, stats.norm.pdf(x), color=NARANJA, label="Normal estándar")
        axes[0].set(yscale="log", ylim=(1e-5, 1), title="Distribución de retornos horarios",
                    xlabel="Retorno estandarizado (desv. est.)", ylabel="Densidad (escala log)")
        axes[0].legend(loc="lower center", fontsize=11)
        stats.probplot(rz, dist="norm", plot=axes[1])
        axes[1].get_lines()[0].set(color=AZUL, markersize=3, label="Cuantiles observados")
        axes[1].get_lines()[1].set(color=NARANJA, label="Normal")
        axes[1].set(title="Gráfica Q-Q contra la normal", xlabel="Cuantil teórico", ylabel="Cuantil observado")
        axes[1].legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for fila, (serie, nombre) in enumerate(((r, "r_t"), (r ** 2, "r_t²"))):
            plot_acf(serie, lags=72, ax=axes[fila, 0], zero=False, color=AZUL, vlines_kwargs={"colors": AZUL})
            plot_pacf(serie, lags=72, ax=axes[fila, 1], zero=False, method="ywm", color=AZUL,
                      vlines_kwargs={"colors": AZUL})
            axes[fila, 0].set(title=f"ACF de {nombre}", xlabel="Rezago (horas)", ylabel="Autocorrelación")
            axes[fila, 1].set(title=f"PACF de {nombre}", xlabel="Rezago (horas)", ylabel="Autocorr. parcial")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        series = {"precio": precio, "log precio": np.log(precio), "retorno 1h": r, "retorno² 1h": r ** 2}
        series.update({c: features[c].iloc[:fin_train + 1] for c in features.columns})
        filas = []
        for nombre, s in series.items():
            p_adf, p_kpss = pruebas_estacionariedad(pd.Series(np.asarray(s)))
            filas.append({"serie": nombre, "adf_pvalor": p_adf, "kpss_pvalor": p_kpss,
                          "conclusion": "estacionaria" if p_adf < 0.05 and p_kpss > 0.05 else
                          ("no estacionaria" if p_adf >= 0.05 else "estacionaria con dudas (KPSS rechaza)")})
        pruebas = pd.DataFrame(filas)
        _pagina_tabla(pdf, pruebas.assign(adf_pvalor=pruebas["adf_pvalor"].map("{:.4f}".format),
                                          kpss_pvalor=pruebas["kpss_pvalor"].map("{:.3f}".format)),
                      "ADF (H0: raíz unitaria) y KPSS (H0: estacionaria), últimas 20,000 h del train")
    return pruebas


# ---------------------------------------------------------------------------
# Entrenamiento y validación
# ---------------------------------------------------------------------------

def curvas_entrenamiento(curvas: pd.DataFrame, fold: int, fraccion_exploracion: float, pasos: int,
                         ruta: Path) -> Path:
    """Recompensa por episodio contra pasos, todas las semillas, con anotaciones.

    Anota el fin de la exploración epsilon de DQN y la meseta (primer paso en
    que la media móvil entre semillas llega al 90% de su nivel final).
    """
    fig, ax = plt.subplots(figsize=(13, 7.5))
    colores = [AZUL, NARANJA, AQUA, AMARILLO, MAGENTA]
    medias = []
    for i, (semilla, g) in enumerate(curvas.groupby("semilla")):
        movil = g["recompensa_episodio"].rolling(15, min_periods=1).mean()
        ax.plot(g["pasos"], g["recompensa_episodio"], color=colores[i % 5], alpha=0.12, linewidth=1)
        ax.plot(g["pasos"], movil, color=colores[i % 5], label=f"Semilla {semilla} (media móvil 15 ep.)")
        medias.append(pd.Series(movil.to_numpy(), index=g["pasos"].to_numpy()))
    rejilla = np.linspace(0, pasos, 200)
    media = np.mean([np.interp(rejilla, m.index, m.to_numpy()) for m in medias], axis=0)
    ax.plot(rejilla, media, color=TINTA, linewidth=3, label="Media entre semillas")
    fin_eps = fraccion_exploracion * pasos
    ax.axvline(fin_eps, color=GRIS, linestyle="--")
    ax.annotate("fin de exploración ε", (fin_eps, ax.get_ylim()[1]), textcoords="offset points",
                xytext=(6, -18), fontsize=13, color=GRIS)
    inicial, final = media[:10].mean(), media[-20:].mean()
    umbral = inicial + 0.9 * (final - inicial)
    cruce = np.flatnonzero((media - umbral) * np.sign(final - inicial) >= 0)
    if len(cruce) and abs(final - inicial) > 1e-9:
        x = rejilla[cruce[0]]
        ax.annotate(f"meseta: {final:+.1f} pp/episodio", (x, media[cruce[0]]), xytext=(0.62, 0.93),
                    textcoords="axes fraction", fontsize=13, arrowprops={"arrowstyle": "->", "color": TINTA})
    ax.axhline(0, color=TINTA, linewidth=0.8)
    ax.set(title=f"Fold {fold}: recompensa por episodio de entrenamiento (DQN, config. elegida)",
           xlabel="Pasos de entrenamiento (épocas de decisión)",
           ylabel="Recompensa del episodio (pp de log-retorno)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=11)
    return _guardar(fig, ruta)


def barras_por_grupo(tabla: pd.DataFrame, columna: str, grupo: str, serie: str, titulo: str,
                     etiqueta_y: str, ruta: Path, error: str | None = None) -> Path:
    """Barras agrupadas genéricas (ablación, robustez, algoritmos, semillas)."""
    pivote = tabla.pivot(index=grupo, columns=serie, values=columna)
    errores = tabla.pivot(index=grupo, columns=serie, values=error) if error else None
    colores = [AZUL, NARANJA, AQUA, AMARILLO, MAGENTA, VERDE, VIOLETA, ROJO]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ancho = 0.8 / pivote.shape[1]
    x = np.arange(len(pivote))
    for i, col in enumerate(pivote.columns):
        ax.bar(x + i * ancho, pivote[col], width=ancho * 0.92, color=colores[i % 8], label=str(col),
               yerr=None if errores is None else errores[col], capsize=3)
    ax.set_xticks(x + ancho * (pivote.shape[1] - 1) / 2, [str(i) for i in pivote.index])
    ax.axhline(0, color=TINTA, linewidth=0.8)
    ax.set(title=titulo, ylabel=etiqueta_y, xlabel=grupo.replace("_", " ").capitalize())
    ax.legend(fontsize=11, ncol=min(4, pivote.shape[1]))
    return _guardar(fig, ruta)


# ---------------------------------------------------------------------------
# Prueba
# ---------------------------------------------------------------------------

def curvas_capital_prueba(fold: int, curvas: dict, bh: pd.Series, sp: pd.Series, ruta: Path) -> Path:
    """Estrategia (todas las semillas) contra comprar y mantener BTC y el S&P 500."""
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i, (semilla, c) in enumerate(sorted(curvas.items())):
        diario = c.resample("D").last().dropna()
        ax.plot(diario.index, 100 * diario / c.iloc[0], color=AZUL, alpha=0.35, linewidth=1.2,
                label="DQN (cada semilla)" if i == 0 else None)
    media = pd.concat([c.resample("D").last() / c.iloc[0] for c in curvas.values()], axis=1).mean(axis=1).dropna()
    ax.plot(media.index, 100 * media, color=AZUL, linewidth=3, label="DQN (media de semillas)")
    bh_d = bh.resample("D").last().dropna()
    ax.plot(bh_d.index, 100 * bh_d / bh.iloc[0], color=NARANJA, label="Comprar y mantener BTC")
    ax.plot(sp.index, 100 * sp / sp.iloc[0], color=AQUA, label="S&P 500 (diario)")
    ax.axhline(100, color=TINTA, linewidth=0.8)
    ax.set(title=f"Fold {fold}: curvas de capital en prueba (con costos)", xlabel="Fecha",
           ylabel="Capital (base 100)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(loc="upper left")
    return _guardar(fig, ruta)


def grafica_max_drawdown(curva: pd.Series, bitacora: pd.DataFrame, datos: dict, pico, valle,
                         fold: int, semilla: int, ruta: Path) -> Path:
    """Precio y acciones del agente durante su mayor drawdown en prueba."""
    margen = max((valle - pico) * 0.25, pd.Timedelta(days=2))
    ini, fin = pico - margen, valle + margen
    precio = pd.Series(datos["close"], index=pd.DatetimeIndex(datos["timestamp"])).loc[ini:fin]
    ops = bitacora[(pd.to_datetime(bitacora["ts_entrada"]) >= ini) & (pd.to_datetime(bitacora["ts_entrada"]) <= fin)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, height_ratios=[2, 1])
    a1.plot(precio.index, precio, color=TINTA, linewidth=1.2, label="Cierre BTCUSDT")
    a1.scatter(pd.to_datetime(ops["ts_entrada"]), ops["precio_entrada"], marker="^", s=90, color=AZUL,
               edgecolor="white", zorder=3, label="Entrada largo")
    for razon, color in (("stop", ROJO), ("take_profit", AQUA), ("horizon", AMARILLO), ("fin_periodo", GRIS)):
        sel = ops[ops["razon_salida"] == razon]
        a1.scatter(pd.to_datetime(sel["ts_salida"]), sel["precio_salida"], marker="v", s=90, color=color,
                   edgecolor="white", zorder=3, label=f"Salida: {razon}")
    a1.axvspan(pico, valle, color=ROJO, alpha=0.08, linewidth=0)
    a1.set(title=f"Mayor drawdown en prueba: fold {fold}, semilla {semilla}", ylabel="Precio (USDT)")
    a1.legend(loc="best", fontsize=11, ncol=2)
    c = curva.loc[ini:fin]
    a2.plot(c.index, 100 * c / curva.loc[pico], color=AZUL, label="Capital del agente (pico = 100)")
    a2.axvspan(pico, valle, color=ROJO, alpha=0.08, linewidth=0, label="Pico a valle")
    a2.set(xlabel="Fecha", ylabel="Capital (base 100)")
    a2.legend(loc="lower left")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    return _guardar(fig, ruta)


def sensibilidad_intrabarra(resumen: pd.DataFrame, rangos: pd.DataFrame, ruta: Path) -> Path:
    """Sensibilidad posterior del supuesto intrabarra a la distancia de SL/TP (k ATR).

    Izquierda: retorno total medio en prueba con cada regla. Derecha: operaciones
    con salida ambigua y barras con rango suficiente para tocar SL y TP.
    """
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    ks = sorted(resumen["k_atr"].unique())
    x = np.arange(len(ks))
    for i, (regla, color) in enumerate((("stop_first", AZUL), ("tp_first", NARANJA))):
        valores = resumen[resumen["intrabar"] == regla].set_index("k_atr").loc[ks, "retorno_total"] * 100
        a1.bar(x + (i - 0.5) * 0.38, valores, width=0.36, color=color, label=regla)
    a1.set_xticks(x, [f"k = {k:g}" for k in ks])
    a1.axhline(0, color=TINTA, linewidth=0.8)
    a1.set(title="Retorno total en prueba por regla", xlabel="Distancia de SL y TP (ATR)",
           ylabel="Retorno total (%, media 4 folds × 5 semillas)")
    a1.legend()
    ambiguas = resumen[resumen["intrabar"] == "stop_first"].set_index("k_atr").loc[ks, "pct_barras_ambiguas"] * 100
    barras = rangos.groupby("k_atr")["pct_barras_rango_ambiguo"].mean().loc[ks] * 100
    a2.bar(x - 0.19, ambiguas, width=0.36, color=AQUA, label="Operaciones con salida ambigua")
    a2.bar(x + 0.19, barras, width=0.36, color=AMARILLO, label="Barras con rango ≥ 2k ATR")
    a2.set_xticks(x, [f"k = {k:g}" for k in ks])
    a2.set(title="Exposición al supuesto intrabarra", xlabel="Distancia de SL y TP (ATR)",
           ylabel="Porcentaje (%)")
    a2.legend()
    fig.suptitle("Sensibilidad posterior del supuesto intrabarra (política congelada, sin reentrenar)", fontsize=17)
    return _guardar(fig, ruta)
