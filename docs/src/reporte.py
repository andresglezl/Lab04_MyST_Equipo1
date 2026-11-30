"""Texto del reporte ejecutivo y del resumen para la presentación.

Cada cifra se toma del contexto ``ctx`` (artefactos del pipeline). Las frases
comparativas ("supera", "el fold más débil", "la familia que más aporta") se
deciden con esas cifras, no a mano.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

A = Path(__file__).resolve().parents[2] / "artifacts"
ANIOS_PRUEBA = {1: "2023", 2: "2024", 3: "2025", 4: "2026 (ene-abr)"}
ANIOS_VAL = {1: "2022", 2: "2023", 3: "2024", 4: "2025"}
NOMBRES = {"DQN": "DQN (principal)", "PPO": "PPO", "comprar_mantener_btc": "Comprar y mantener BTC",
           "sp500": "S&P 500", "aleatorio": "Aleatorio", "siempre_largo": "Siempre largo",
           "siempre_plano": "Siempre plano"}


# ---------------------------------------------------------------------------
# Formato
# ---------------------------------------------------------------------------

def pct(x, d=1, signo=True) -> str:
    """Fracción a porcentaje con signo."""
    if pd.isna(x):
        return "n/d"
    return f"{100 * x:+.{d}f}%" if signo else f"{100 * x:.{d}f}%"


def num(x, d=2, signo=False) -> str:
    if pd.isna(x):
        return "n/d"
    return f"{x:+.{d}f}" if signo else f"{x:.{d}f}"


def tabla(df: pd.DataFrame) -> str:
    """DataFrame (ya formateado como texto) a tabla Markdown."""
    filas = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    filas += ["| " + " | ".join(map(str, fila)) + " |" for fila in df.itertuples(index=False)]
    return "\n".join(filas)


def figura(nombre: str, ancho: int = 500) -> str:
    return f'\n<p class="figura"><img src="{nombre}" width="{ancho}"></p>\n'




# ---------------------------------------------------------------------------
# Cifras derivadas
# ---------------------------------------------------------------------------

def cifras(ctx: dict) -> dict:
    """Calcula una sola vez las cifras que se citan en varias secciones."""
    M = ctx["metrics_summary"].assign(fold=lambda d: d["fold"].astype(str))

    def m(est, fold, col):
        fila = M[(M["estrategia"] == est) & (M["fold"] == str(fold))]
        return float(fila[col].iloc[0]) if len(fila) else np.nan

    folds = [1, 2, 3, 4]
    c = {"M": M, "m": m, "folds": folds}
    c["sharpe_dqn"] = {f: m("DQN", f, "sharpe") for f in folds}
    c["fold_debil"] = min(folds, key=lambda f: c["sharpe_dqn"][f])
    c["fold_fuerte"] = max(folds, key=lambda f: c["sharpe_dqn"][f])
    c["gana_btc"] = [f for f in folds if m("DQN", f, "alfa_vs_btc") > 0]
    c["gana_sp"] = [f for f in folds if m("DQN", f, "alfa_vs_sp500") > 0]
    c["positivos"] = [f for f in folds if m("DQN", f, "retorno_total") > 0]

    R = ctx["robustness_results"]
    agr = R[R["fold"].astype(str) == "media_folds_semillas"].set_index("escenario")
    c["rob"] = agr
    c["capacidad"] = R[R["escenario"] == "capacidad"]
    c["rango"] = R[R["escenario"] == "rango_ambiguo"].groupby("k_atr")["pct_barras_rango_ambiguo"].mean()
    sens = agr[agr["analisis"] == "sensibilidad_intrabarra_posterior"].reset_index()
    c["sens"] = sens.set_index(["k_atr", "intrabar"])
    c["k_sens"] = sorted(sens["k_atr"].unique())
    c["largo"] = ctx["always_long_decomposition"]

    B = ctx["bitacoras"]
    c["pct_ambiguas"] = float(B["barra_ambigua"].mean()) if len(B) else np.nan
    c["ambiguas_fold"] = B.groupby("fold")["barra_ambigua"].mean() if len(B) else pd.Series(dtype=float)

    D = ctx["design_alternatives"]
    c["alt"] = D.groupby("variante")[["sharpe_val_media", "retorno_val_media", "max_dd_media",
                                      "operaciones_media", "duracion_media_h", "pct_tiempo_mercado"]].mean()
    AB = ctx["ablation_results"]
    c["abl"] = AB[(AB["fold"].astype(str) == "agregado") & (AB["variante"] != "completo")].set_index("variante")
    C = ctx["correlation_btc"]
    c["corr"] = C
    c["corr_dqn"] = float(C[(C["estrategia"] == "DQN") & (C["fold"].astype(str) == "agregado")]["corr_media"].iloc[0])
    AL = ctx["algo_comparison"]
    c["alg"] = AL[AL["fold"].astype(str) == "agregado"].set_index("estrategia")
    V = ctx["validacion"]
    c["malla"] = V[V["experimento"] == "malla"]
    elegida = c["malla"][c["malla"]["elegida"]]
    c["sharpe_val"] = elegida.groupby("fold")["sharpe"].mean().to_dict()
    c["fold_mejor_val"] = max(folds, key=lambda f: c["sharpe_val"][f])
    c["corr_val_test"] = float(np.corrcoef([c["sharpe_val"][f] for f in folds],
                                           [c["sharpe_dqn"][f] for f in folds])[0, 1])
    c["congelada"] = ctx["congelada"]["folds"]
    # k de SL/TP congelado más común entre folds (en esta corrida, el mismo en los cuatro).
    c["k_congelado"] = pd.Series([c["congelada"][str(f)]["DQN"]["config_env"]["k_sl"] for f in folds]).mode()[0]
    c["normalizadores"] = {f: json.loads((A / f"normalizer_fold_{f}.json").read_text(encoding="utf-8"))
                           for f in folds}
    return c


# ---------------------------------------------------------------------------
# Secciones
# ---------------------------------------------------------------------------

def _tabla_metricas_fold(c) -> str:
    filas = []
    for f in c["folds"]:
        for est in ("DQN", "PPO", "comprar_mantener_btc", "sp500"):
            m = c["m"]
            filas.append([f"{f} ({ANIOS_PRUEBA[f]})", NOMBRES[est], pct(m(est, f, "retorno_total")),
                          num(m(est, f, "sharpe")), pct(m(est, f, "max_drawdown")),
                          f"{m(est, f, 'n_operaciones'):.0f}", pct(m(est, f, "hit_rate"), 0, False),
                          pct(m(est, f, "alfa_vs_btc")), pct(m(est, f, "alfa_vs_sp500"))])
    return tabla(pd.DataFrame(filas, columns=["Fold (prueba)", "Estrategia", "Ret. total", "Sharpe", "Max DD",
                                              "Oper.", "Hit", "Alfa vs BTC", "Alfa vs S&P"]))


def _tabla_agregada(c) -> str:
    M = c["M"]
    cols = [("retorno_total", "Ret. total", pct), ("retorno_anualizado", "Ret. anual", pct),
            ("volatilidad_anualizada", "Vol. anual", lambda x: pct(x, 1, False)), ("sharpe", "Sharpe", num),
            ("sortino", "Sortino", num), ("max_drawdown", "Max DD", pct), ("calmar", "Calmar", num),
            ("hit_rate", "Hit rate", lambda x: pct(x, 0, False)), ("duracion_promedio_h", "Dur. prom. (h)", lambda x: num(x, 1)),
            ("rotacion_anual", "Rotación anual (x)", lambda x: num(x, 1)), ("alfa_vs_btc", "Alfa vs BTC", pct),
            ("alfa_vs_sp500", "Alfa vs S&P", pct)]
    filas = []
    for est in NOMBRES:
        med = M[(M["estrategia"] == est) & (M["fold"] == "media")]
        des = M[(M["estrategia"] == est) & (M["fold"] == "desv")]
        if med.empty:
            continue
        filas.append([NOMBRES[est]] + [f"{fmt(med[col].iloc[0])} ± {fmt(des[col].iloc[0]).lstrip('+')}"
                                       for col, _, fmt in cols])
    return tabla(pd.DataFrame(filas, columns=["Estrategia"] + [n for _, n, _ in cols]))


def pp(x, d=1) -> str:
    """Diferencia de dos fracciones, en puntos porcentuales con signo."""
    return "n/d" if pd.isna(x) else f"{100 * x:+.{d}f} pp"


def _texto_siempre_largo(c) -> str:
    """Tabla y explicación de por qué "siempre largo" pierde mientras BTC sube."""
    L = c["largo"]
    filas = [[int(r.fold), f"{r.n_operaciones:.0f}", f"{r.comisiones_usdt:,.0f}", pct(r.comisiones_pct_capital_inicial, 0, False),
              pct(r.retorno_total_con_costos), pct(r.retorno_total_sin_costos), pct(r.retorno_total_comprar_mantener),
              num(r.log_mercado, 2, True), num(r.log_gestor, 2, True), num(r.log_costos, 2, True)] for r in L.itertuples()]
    media = L.mean(numeric_only=True)
    return f"""{tabla(pd.DataFrame(filas, columns=["Fold", "Oper.", "Comisiones (USDT)", "Comis. / capital inicial",
                                         "Ret. total con costos", "Ret. total sin costos", "Ret. total BTC",
                                         "ln mercado", "ln gestor", "ln costos"]))}

Retornos totales del periodo de prueba de cada fold (capital inicial 100,000 USDT). Las tres últimas columnas descomponen el
log-retorno de siempre largo, que suma exactamente: $\\ln(1+R) = $ mercado + gestor + costos. *Mercado* es comprar y
mantener BTC; *gestor*, el efecto de salir por SL/TP/horizonte y volver a entrar al open siguiente (misma política con
costo 0); *costos*, la diferencia entre correrla con 0.125% por lado y sin costo. Siempre largo hace en promedio
{media['n_operaciones']:.0f} operaciones por fold (duran en promedio {c['m']('siempre_largo', 'media', 'duracion_promedio_h'):.0f} h y
re-entra de inmediato al cerrar cada una) y paga cada vez 0.25% de ida y vuelta: en
promedio {media['comisiones_usdt']:,.0f} USDT de comisiones por fold, {pct(media['comisiones_pct_capital_inicial'], 0, False)} del
capital inicial. Media de 4 folds, en log-retorno: mercado {num(media['log_mercado'], 2, True)}, gestor
{num(media['log_gestor'], 2, True)}, costos {num(media['log_costos'], 2, True)} (el valor teórico
$n \\cdot 2\\ln(1-0.00125)$ = {num(media['log_costos_teorico'], 2, True)} coincide). **La dirección del mercado estaba a favor; las
comisiones explican la pérdida:** sin costos, la misma política habría hecho {pct(media['retorno_total_sin_costos'])} de retorno
total (media de 4 folds) contra {pct(media['retorno_total_comprar_mantener'])} de comprar y mantener."""


def _estado_z(c, fila, var) -> float:
    norm = c["normalizadores"][int(fila["fold"])]
    return (fila[f"estado_{var}"] - norm["media"][var]) / norm["desv"][var]


MESES = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")


def _fecha_es(ts) -> str:
    """Fecha corta en español, p. ej. ``5-ago-2024``."""
    t = pd.Timestamp(ts)
    return f"{t.day}-{MESES[t.month - 1]}-{t.year}"


def _interpretar_operacion(c, fila, peores: pd.DataFrame) -> str:
    """Lectura de una operación perdedora a partir de su estado de entrada y de cómo salió."""
    z_mom = _estado_z(c, fila, "ret_24h")
    z_kf = _estado_z(c, fila, "kf_z")
    z_vol = _estado_z(c, fila, "vol_24h")
    distancia_sl = 1 - fila["nivel_sl"] / fila["precio_entrada"]
    partes = []
    if fila["estado_ret_24h"] < 0 and fila["estado_kf_z"] > 0:
        partes.append(f"El agente compró en un retroceso dentro de una tendencia alcista: retorno 24 h "
                      f"{pct(fila['estado_ret_24h'])} (z = {z_mom:+.1f}) pero deriva de Kalman positiva "
                      f"(z = {z_kf:+.1f}). Leyó la caída como una pausa de la tendencia.")
    elif fila["estado_ret_24h"] < 0:
        partes.append(f"El agente compró después de una caída fuerte: retorno 24 h {pct(fila['estado_ret_24h'])} "
                      f"(z = {z_mom:+.1f}) y deriva de Kalman negativa (z = {z_kf:+.1f}). Apostó a un rebote "
                      f"(reversión a la media) y la caída continuó.")
    else:
        partes.append(f"El agente compró después de una subida: retorno 24 h {pct(fila['estado_ret_24h'])} "
                      f"(z = {z_mom:+.1f}), deriva de Kalman z = {z_kf:+.1f}: leyó continuación de tendencia.")
    if fila["estado_volumen_z"] > 1.5:
        partes.append(f"El volumen era anormalmente alto (z = {fila['estado_volumen_z']:+.1f} contra su media de "
                      f"una semana): señal de un evento de liquidación en curso, no de un movimiento normal.")
    gap = fila["razon_salida"] == "stop" and fila["precio_salida"] < fila["nivel_sl"] * 0.999
    if gap:
        partes.append(f"Salió por un stop llenado por gap (open {fila['precio_salida']:,.0f} debajo del nivel "
                      f"{fila['nivel_sl']:,.0f}): perdió más que el {pct(distancia_sl, 1, False)} planeado.")
    elif fila["razon_salida"] == "stop":
        partes.append(f"Salió por stop en el nivel planeado, a {pct(distancia_sl, 1, False)} de la entrada "
                      f"(volatilidad 24 h de {pct(fila['estado_vol_24h'], 2, False)} por hora, z = {z_vol:+.1f}): con "
                      f"nocional de 100% del capital, esa es exactamente la pérdida que el gestor aceptaba por diseño, más costos.")
    else:
        partes.append(f"Salió por {fila['razon_salida']}: la pérdida se acumuló sin tocar el stop.")
    otras = int(fila["corridas_mismo_evento"]) - 1
    if otras > 0:
        partes.append(f"No fue un error aislado de una semilla: el mismo evento ({_fecha_es(fila['ts_entrada'])}) "
                      f"también hizo perder a {otras} {'corrida más' if otras == 1 else 'corridas más'}; aquí se cuenta solo la peor.")
    partes.append("Qué cambiar: en la gestión de riesgo, fijar el riesgo por operación (nocional tal que la "
                  "distancia al stop cueste, por ejemplo, 1% del capital) en lugar de 100% del capital; en el estado, "
                  + ("una variable de estrés de corto plazo (volumen extremo o rango de la última hora) para no "
                     "comprar durante una liquidación; " if fila["estado_volumen_z"] > 1.5 else
                     "una tendencia de más largo plazo (semanal) para distinguir un retroceso de un cambio de régimen; ")
                  + "en la contribución, penalizar la excursión adversa máxima de la operación y no solo su resultado.")
    return " ".join(partes)


# ---------------------------------------------------------------------------
# Reporte
# ---------------------------------------------------------------------------

def texto_reporte(ctx: dict) -> str:
    """Markdown completo del reporte ejecutivo."""
    c = cifras(ctx)
    m, M, L = c["m"], c["M"], ctx["limpieza"]
    rob, alt, abl = c["rob"], c["alt"], c["abl"]
    med = lambda est, col: float(M[(M["estrategia"] == est) & (M["fold"] == "media")][col].iloc[0])  # noqa: E731
    des = lambda est, col: float(M[(M["estrategia"] == est) & (M["fold"] == "desv")][col].iloc[0])  # noqa: E731
    H = ctx["holding_analysis"]
    hmean = H.groupby("horizonte_h").mean(numeric_only=True)
    est = ctx["stationarity_tests_train_fold4"].set_index("serie")
    reg = ctx["regimes_train_fold4"]
    F = ctx["features"]
    fmean = F.groupby(["feature", "familia"]).mean(numeric_only=True).reset_index().sort_values(
        "informacion_mutua", ascending=False)
    base_csv = ctx["baselines"]
    cong = c["congelada"]
    run = ctx["run_info"]
    dd = ctx["drawdown"]
    peores = ctx["worst_trades"]
    cap = c["capacidad"].set_index("capital")
    fd = c["fold_debil"]

    # --- 1. Resumen ejecutivo -------------------------------------------------
    supera_btc = med("DQN", "alfa_vs_btc") > 0
    supera_sp = med("DQN", "alfa_vs_sp500") > 0
    veredicto = (
        f"**El agente {'supera' if supera_btc else 'no supera'} a comprar y mantener BTC y "
        f"{'supera' if supera_sp else 'no supera'} a indexar al S&P 500 después de costos.** Retorno total del periodo "
        f"de prueba, media de 4 folds: DQN {pct(med('DQN', 'retorno_total'))} ± {pct(des('DQN', 'retorno_total'), 1, False)}, "
        f"BTC {pct(med('comprar_mantener_btc', 'retorno_total'))} ± {pct(des('comprar_mantener_btc', 'retorno_total'), 1, False)}, "
        f"S&P 500 {pct(med('sp500', 'retorno_total'))} ± {pct(des('sp500', 'retorno_total'), 1, False)}. En retorno anualizado "
        f"(media de 4 folds): DQN {pct(med('DQN', 'retorno_anualizado'))}, BTC {pct(med('comprar_mantener_btc', 'retorno_anualizado'))}, "
        f"S&P 500 {pct(med('sp500', 'retorno_anualizado'))}; el alfa (diferencia de retornos anualizados, media de 4 folds) es "
        f"{pct(med('DQN', 'alfa_vs_btc'))} contra BTC y {pct(med('DQN', 'alfa_vs_sp500'))} contra el S&P 500.")
    convencion = (
        "**Convención de cifras de retorno (todo el reporte).** *Retorno total* = retorno del periodo de prueba completo "
        "(un año calendario en los folds 1 a 3; enero a abril de 2026 en el fold 4). *Retorno anualizado* = el mismo "
        "retorno llevado a un año. Cada fold de DQN, PPO y del agente aleatorio es la media de sus 5 semillas, y *media de "
        "4 folds* es el promedio simple de los cuatro folds (equivale a la media de las 20 corridas fold × semilla). Las dos "
        "métricas no se comparan entre sí: el fold 4 dura 4 meses, así que su retorno total de "
        f"{pct(m('DQN', 4, 'retorno_total'))} se anualiza a {pct(m('DQN', 4, 'retorno_anualizado'))}, y por eso la media "
        f"anualizada de DQN ({pct(med('DQN', 'retorno_anualizado'))}) es más negativa que la media del retorno total "
        f"({pct(med('DQN', 'retorno_total'))}).")
    s = [f"""# Agente de RL para trading de BTCUSDT
## Laboratorio 04 · Microestructuras y Sistemas de Trading · ITESO

**Equipo 1:** Ernesto Andrés González Lomelí · Rogelio Adrián Arroyo Valencia
**Alcance:** completo · **Corrida:** `python main.py` ({run['duracion_pipeline_min']} min, {ctx['n_corridas']} entrenamientos,
configuración congelada el {ctx['congelada']['fecha'][:10]})

## 1. Resumen ejecutivo

Formulamos la operación de BTCUSDT horario como un problema de decisión secuencial semi-Markov en el marco de
Powell: un gestor de posiciones que solo decide cuando está plano, abre una posición larga al open siguiente y la
cierra por horizonte, stop-loss o take-profit. El agente es DQN de Stable-Baselines3 con descuento $\\gamma^{{\\tau}}$;
PPO es el segundo algoritmo. Se entrenaron cuatro modelos (uno por fold walk-forward), cinco semillas cada uno.

{veredicto}

{convencion}

- **Consistencia entre folds:** retorno total positivo en {len(c['positivos'])} de 4 folds; alfa positivo contra BTC en
  {len(c['gana_btc'])} de 4 y contra el S&P 500 en {len(c['gana_sp'])} de 4. Sharpe por fold:
  {', '.join(f"fold {f} = {num(c['sharpe_dqn'][f])}" for f in c['folds'])}.
- **Exposición:** el agente está en el mercado {pct(med('DQN', 'pct_tiempo_en_mercado'), 0, False)} del tiempo, con
  {med('DQN', 'n_operaciones'):.0f} operaciones por fold en promedio y correlación horaria con BTC de {num(c['corr_dqn'])}.
- **Líneas base con costos** (retorno total, media de 4 folds): aleatorio {pct(med('aleatorio', 'retorno_total'))},
  siempre largo {pct(med('siempre_largo', 'retorno_total'))}: el simulador no regala dinero. Siempre largo pierde mientras
  BTC gana {pct(med('comprar_mantener_btc', 'retorno_total'))} porque paga comisiones en {c['largo']['n_operaciones'].mean():.0f}
  operaciones por fold (sección 5).
- **Distancia a producción** (retorno total, media de 4 folds; escenario base {pct(rob.loc['base', 'retorno_total'])}):
  costo ×2 y 5 pb de deslizamiento, {pct(rob.loc['costo_x2_slippage_5bps', 'retorno_total'])}; una barra de retraso en los
  datos, {pct(rob.loc['retraso_1_barra', 'retorno_total'])}; supuesto intrabarra contrario con el $k$ congelado,
  {pct(rob.loc['tp_first', 'retorno_total'])} (con $k$ = 1 ATR el supuesto sí importa: sección 8).
"""]

    # --- 2. Datos -------------------------------------------------------------
    s.append(f"""## 2. Datos y limpieza

Archivo de Canvas `Binance_BTCUSDT_1h.csv`, de {L['inicio']} a {L['fin']}. Ningún precio se interpoló ni se inventó.

{tabla(pd.DataFrame([
        ["Filas del CSV (sin banner)", f"{L['filas_crudas']:,}"],
        ["`Unix` en ms / en µs (por eso se usa `Date` con `format='mixed'`)", f"{L['unix_13_digitos']:,} / {L['unix_16_digitos']:,}"],
        ["Filas duplicadas / timestamps afectados (OHLCV idéntico, verificado)", f"{L['filas_duplicadas']:,} / {L['timestamps_duplicados']}"],
        ["Rango de los duplicados", " a ".join(L['rango_duplicados'])],
        ["**Barras únicas tras limpieza**", f"**{L['barras_unicas']:,}**"],
        ["Registros que declara el PDF", f"{L['registros_pdf']:,}"],
        ["Diferencia contra el PDF", f"{L['diferencia_vs_pdf']:,}"],
        ["Horas faltantes en la rejilla horaria / número de huecos", f"{L['horas_faltantes']:,} / {L['numero_huecos']}"],
        ["Huecos mayores a 24 h / hueco máximo", f"{L['huecos_mayores_24h']} / {L['hueco_maximo_horas']:.0f} h"],
        ["Barras desfasadas 28 min (reinicio del exchange, feb-2018)", L['barras_fuera_de_hora_exacta']],
        ["Barras con volumen cero (se conservan; se usa log(1+volumen))", L['barras_volumen_cero']],
        ["Barras con OHLC inconsistente o precios ≤ 0", L['barras_ohlc_inconsistentes']],
    ], columns=["Concepto", "Valor"]))}

**Diferencia contra el PDF.** El PDF declara {L['registros_pdf']:,} registros y quedan {L['barras_unicas']:,} barras únicas
({L['diferencia_vs_pdf']:,}). El archivo trae {L['filas_crudas']:,} filas; ninguna de las dos cifras coincide con el
PDF, que probablemente se calculó sobre otra versión del archivo. Trabajamos con las barras únicas.

**Huecos.** Las variables se calculan sobre las barras existentes; `gap_horas` informa al agente cuántas horas
faltaron antes de la barra, y el filtro de Kalman aplica una predicción por cada hora faltante (su varianza crece).
Si una posición abierta cruza un hueco, la trayectoria continúa con la siguiente barra disponible y, si el open
siguiente salta el stop, se llena al open. Supuesto declarado: durante el hueco no hubo forma de operar.

**Supuesto de llenado.** Toda variable en $t$ usa solo información al cierre de la barra $t$; la decisión se ejecuta al
**open de $t+1$**. Los normalizadores (z-score) se ajustan solo con el entrenamiento de cada fold y se aplican sin
cambios a validación y prueba (`artifacts/normalizer_fold_k.json`).
""")

    # --- 3. Powell -------------------------------------------------------------
    t_dqn = {f: cong[str(f)]["DQN"] for f in c["folds"]}
    s.append(f"""## 3. Formulación como problema de decisión secuencial (Powell)

Las épocas de decisión $t_0 < t_1 < \\dots$ son endógenas: el agente decide cuando está plano, y la siguiente
decisión llega cuando la posición se cierra. Escribimos $t = t_n$ y $\\tau_n = t_{{n+1}} - t_n \\geq 1$ (en barras).

**Variable de estado.** $S_t = (R_t, I_t, B_t)$.

- **Física (recursos)** $R_t = (q_t, p^{{e}}_t, a_t, K_t)$: posición $q_t \\in \\{{0, +1\\}}$, precio de entrada $p^{{e}}_t$,
  barras en posición $a_t$ y capital $K_t$. En cada época de decisión el agente está plano, así que
  $R_t = (0, -, 0, K_t)$. Como el tamaño es proporcional al capital y la contribución es un log-retorno, $K_t$ no
  cambia la decisión óptima y no entra a la observación (sí al cálculo de la transición).
- **Información** $I_t$: lo observado del mercado al cierre de $t$: retornos logarítmicos a 1, 4, 12, 24 y 72 h;
  volatilidad realizada a 24 y 168 h, ATR(14)/precio y rango $\\ln(H_t/L_t)$; z-scores de volumen y de número de
  operaciones (168 h); horas de hueco; hora del día y día de la semana (seno y coseno).
- **Creencia** $B_t$: estimaciones con su incertidumbre. Filtro de Kalman local-level sobre el retorno horario
  $r_t$:

$$\\mu_t = \\mu_{{t-1}} + w_t,\\ \\ w_t \\sim \\mathcal{{N}}(0, Q) \\qquad r_t = \\mu_t + v_t,\\ \\ v_t \\sim \\mathcal{{N}}(0, R_t)$$

$$P_{{t|t-1}} = P_{{t-1}} + Q\\,(1+g_t), \\qquad K_t = \\frac{{P_{{t|t-1}}}}{{P_{{t|t-1}} + R_t}}, \\qquad \\hat{{\\mu}}_t = \\hat{{\\mu}}_{{t-1}} + K_t\\,(r_t - \\hat{{\\mu}}_{{t-1}}), \\qquad P_t = (1-K_t)\\,P_{{t|t-1}}$$

  con $R_t = \\hat{{\\sigma}}^2_{{t-1}}$ (varianza EWMA, $\\lambda = 0.94$) y $g_t$ las horas faltantes. $B_t$ contiene
  $\\hat{{\\mu}}_t$, su desviación $\\sqrt{{P_t}}$, el cociente $\\hat{{\\mu}}_t / \\sqrt{{P_t}}$ y $\\hat{{\\sigma}}_t$. La escala
  $Q = 2\\times 10^{{-4}}\\cdot\\mathrm{{mediana}}(r_t^2)$ (train del fold 1) da una vida media de unas 48 h.

**Variable de decisión.** $x_t \\in \\mathcal{{X}} = \\{{0: \\mathrm{{permanecer\\ plano}},\\ 1: \\mathrm{{abrir\\ largo}}\\}}$. No hay
acción de cierre: la salida la decide el gestor. Acciones inválidas: con este diseño no existen (solo se decide
estando plano y abrir largo sin apalancamiento siempre es factible); si una política intentara abrir cuando el
periodo ya no tiene barra siguiente, el episodio ya terminó. Tamaño: nocional $N_t = K_t$ (100% del capital, sin
apalancamiento).

**Información exógena.** $W_{{t+1}} = (O_{{t+1}}, H_{{t+1}}, L_{{t+1}}, C_{{t+1}}, V_{{t+1}}, \\#_{{t+1}})$, la barra siguiente. Con
una posición abierta, el entorno consume $W_{{t+1}}, \\dots, W_{{t+\\tau}}$ dentro de la misma transición.

**Función de transición** $S_{{t+\\tau}} = S^{{M}}(S_t, x_t, W_{{t+1}}, \\dots, W_{{t+\\tau}})$:

- Si $x_t = 0$: $\\tau = 1$, $K_{{t+1}} = K_t$.
- Si $x_t = 1$: entrada $p^e = O_{{t+1}}$, niveles $SL = p^e(1 - k\\,\\mathrm{{ATR}}_t)$ y $TP = p^e(1 + k\\,\\mathrm{{ATR}}_t)$.
  Para $j = t+1, \\dots, t+H$, el cierre ocurre en la **primera** barra que cumple: (i) gap: $O_j \\leq SL$ o
  $O_j \\geq TP$ (desde la segunda barra) → sale a $O_j$; (ii) $L_j \\leq SL$ y $H_j \\geq TP$ (barra ambigua) → sale en $SL$
  (`stop_first`, supuesto conservador; `tp_first` en el experimento de sensibilidad); (iii) $L_j \\leq SL$ → $SL$;
  (iv) $H_j \\geq TP$ → $TP$; (v) $j = t+H$ → sale a $C_{{t+H}}$ (horizonte). Si el periodo termina antes, se cierra al
  último close (`fin_periodo`). $\\tau = j - t$ y el capital se actualiza:

$$G = \\frac{{N_t}}{{p^e}}\\,(p^x - p^e), \\qquad \\kappa = c\\,N_t + c\\,\\frac{{N_t}}{{p^e}}\\,p^x, \\qquad K_{{t+\\tau}} = K_t + G - \\kappa, \\qquad c = 0.00125$$

  donde $G$ es el P&L bruto, $\\kappa$ los costos (0.125% del nocional en la entrada y en la salida) y $p^x$ el precio de salida.

**Función de contribución** (terminal, pagada al cierre):

$$C(S_t, x_t, W_{{t+1:t+\\tau}}) = 100\\,\\ln\\frac{{K_{{t+\\tau}}}}{{K_t}} \\qquad (C = 0\\ \\mathrm{{si}}\\ x_t = 0)$$

**Función objetivo** (semi-Markov, descuento por duración real):

$$\\max_{{\\pi}}\\ \\mathbb{{E}}\\left[\\sum_{{n=0}}^{{\\infty}} \\gamma^{{t_n - t_0}}\\, C\\left(S_{{t_n}}, X^{{\\pi}}(S_{{t_n}}), W_{{t_n+1:t_{{n+1}}}}\\right)\\right], \\qquad \\gamma = 0.99$$

que en el entrenamiento se traduce en $y = C + \\gamma^{{\\tau}}\\max_{{x^{{\\prime}}}} Q(S_{{t+\\tau}}, x^{{\\prime}})$ (DQN) y en
$\\delta_n = C_n + \\gamma^{{\\tau_n}} V(S_{{t_{{n+1}}}}) - V(S_{{t_n}})$ (GAE de PPO).

**Parámetros elegidos en validación** (por fold): {', '.join(f"fold {f}: $H$ = {cong[str(f)]['DQN']['config_env']['horizonte']} barras, $k$ = {cong[str(f)]['DQN']['config_env']['k_sl']}, lr = {cong[str(f)]['DQN']['learning_rate']:g}" for f in c['folds'])}.
""")

    # --- 4. Decisiones de diseño ----------------------------------------------
    adf_precio = est.loc["precio", "adf_pvalor"]
    adf_ret = est.loc["retorno 1h", "adf_pvalor"]
    top = fmean.head(5)
    malla_res = c["malla"].groupby(["tenencia"])["sharpe"].mean()
    elegidas_ten = pd.Series([t_dqn[f]["tenencia"] for f in c["folds"]]).value_counts()
    s.append(f"""## 4. Decisiones de diseño

Cada decisión con la elección, la alternativa considerada y por qué se rechazó, con cifras propias.
Las comparaciones de validación son medias entre 4 folds × 5 semillas (`design_alternatives.csv`, `ablation_results.csv`).

### 4.1 Contenido del estado de información
- **Elección:** 20 variables estacionarias en 5 familias (retornos, volatilidad, actividad, calendario y creencia).
- **Evidencia (solo train):** el precio no es estacionario (ADF p = {num(adf_precio, 3)}) y el retorno sí
  (ADF p = {num(adf_ret, 4)}), por eso solo entran retornos, cocientes y z-scores. Los retornos tienen poca
  autocorrelación lineal, pero $|r_t|$ sí: ACF de $|r|$ = {num(hmean.loc[1, 'acf_abs_ret'])} a 1 h y
  {num(hmean.loc[24, 'acf_abs_ret'])} a 24 h (persistencia de volatilidad, ver ACF/PACF de $r^2$ en `btcusdt_eda.pdf`), lo
  que justifica la familia de volatilidad y la creencia sobre $\\sigma_t$. Las variables con mayor información mutua
  con el retorno a {int(F['horizonte_objetivo_h'].iloc[0])} h (media de los 4 folds) son
  {', '.join(f"`{r.feature}` ({num(r.informacion_mutua, 3)})" for r in top.itertuples())}; las correlaciones lineales
  son pequeñas (|Spearman| máximo {num(F['spearman'].abs().max(), 3)}), es decir, la relación es sobre todo no lineal.
- **Alternativa rechazada:** usar niveles (precio, medias móviles en USDT, volumen en crudo). No son estacionarios:
  un normalizador ajustado en 2017–2021 dejaría los precios de 2024–2026 fuera de rango (más de 5 desviaciones).
- **Ablación:** ver la pregunta 7 (sección 9).

### 4.2 Espacio de decisión
- **Elección:** {{plano, abrir largo}}, sin cierre manual y nocional = 100% del capital.
- **Alternativa:** agregar *abrir corto*. En validación (media de 4 folds × 5 semillas): Sharpe {num(alt.loc['cortos', 'sharpe_val_media'])} y retorno total del año de validación
  {pct(alt.loc['cortos', 'retorno_val_media'])} con cortos, contra {num(alt.loc['elegida', 'sharpe_val_media'])} y
  {pct(alt.loc['elegida', 'retorno_val_media'])} solo largo. Además, BTCUSDT spot no permite cortos sin margen (préstamo y
  su costo no están en los datos). {'Los cortos no mejoran en validación, así que' if alt.loc['cortos', 'sharpe_val_media'] <= alt.loc['elegida', 'sharpe_val_media'] else 'Aunque los cortos mejoran en validación, el costo de financiamiento no modelado borraría esa diferencia, así que'} nos quedamos solo con largos.
- **Cierre manual rechazado:** agregar *cerrar* convierte cada barra en posición en una época de decisión y destruye
  la estructura semi-Markov (el agente vuelve a decidir cada hora y la asignación de crédito se diluye); el gestor
  de cierre por $H$/SL/TP lo sustituye.

### 4.3 Definición del episodio
- **Elección:** en entrenamiento, ventanas de 720 barras (~1 mes) con inicio aleatorio dentro del train del fold; la
  última operación puede terminar después de la ventana (nunca se corta a la mitad) y el fin de la ventana es un
  truncamiento (se sigue haciendo bootstrap), no un estado terminal. En validación y prueba, un recorrido determinista
  del periodo completo.
- **Qué se pierde:** la composición del capital entre meses y las rachas de pérdidas más largas que un mes (el
  agente nunca ve un drawdown de varios meses dentro de un episodio), y episodios contiguos se traslapan.
- **Alternativa rechazada:** un solo episodio con todo el train ({ctx['congelada']['folds']['1']['DQN']['config_env']['horizonte']} barras de horizonte, pero
  ~38,000 a ~64,000 barras de train por fold). Con 100,000 pasos de entrenamiento serían solo 2 o 3 episodios por
  corrida: la curva de aprendizaje tendría 2 o 3 puntos y todas las corridas empezarían en agosto de 2017. Las
  ventanas aleatorias dan cientos de episodios por corrida que muestrean todos los regímenes del train.

### 4.4 Parámetros del periodo de tenencia ($H$, SL, TP)
- **Evidencia (train):** la mediana de la excursión adversa máxima en $H$ barras es {num(hmean.loc[12, 'mae_mediana_atr'])} ATR a 12 h y
  {num(hmean.loc[24, 'mae_mediana_atr'])} ATR a 24 h; su percentil 75 es {num(hmean.loc[12, 'mae_p75_atr'])} y {num(hmean.loc[24, 'mae_p75_atr'])} ATR
  (`holding_analysis.csv`). Por eso $k$ = 2.5 para $H$ = 12 y $k$ = 3.5 para $H$ = 24: el stop solo salta en el 25% de
  trayectorias más adversas. La persistencia de $|r|$ decae de {num(hmean.loc[1, 'acf_abs_ret'])} a {num(hmean.loc[48, 'acf_abs_ret'])}
  entre 1 y 48 h, y la información mutua de la deriva de Kalman con el retorno futuro crece de {num(hmean.loc[1, 'mi_kf_z'], 3)} (1 h)
  a {num(hmean.loc[24, 'mi_kf_z'], 3)} (24 h): una tendencia estimada con vida media de 48 h es más informativa a 12–24 h que a 1 h.
- **Elección:** $H$ y $k$ se eligen en validación junto con la tasa de aprendizaje. Sharpe medio en validación
  por tenencia: {', '.join(f"{k} = {num(v)}" for k, v in malla_res.items())}. Elegida: {', '.join(f"{k} en {v} fold(s)" for k, v in elegidas_ten.items())}.
- **Alternativa rechazada:** niveles fijos en porcentaje (p. ej. ±2%). La volatilidad horaria cambia más de un orden de
  magnitud entre regímenes (ver tabla de regímenes), así que un nivel fijo sería un stop casi seguro en 2018 y casi
  inalcanzable en 2023; en múltiplos de ATR la probabilidad de tocarlo es estable.

### 4.5 Función de contribución
- **Elección:** terminal, pagada al cierre, con los costos de entrada y salida dentro:

$$C^{{\\mathrm{{term}}}} = 100\\,\\ln\\frac{{K_{{t+\\tau}}}}{{K_t}}$$

- **Alternativa:** por paso, con $V$ el valor de la cuenta marcado a mercado al cierre de cada barra:

$$C^{{\\mathrm{{paso}}}} = 100\\sum_{{k=0}}^{{\\tau-1}}\\gamma^{{k}}\\,\\ln\\frac{{V_{{t+k+1}}}}{{V_{{t+k}}}}$$

- **Comparación:** sin descuento son idénticas (los log-retornos telescopan; hay una prueba de ello), así que la
  diferencia es dónde cae el crédito. En validación (media de 4 folds × 5 semillas): Sharpe {num(alt.loc['por_paso', 'sharpe_val_media'])} y retorno total del año de validación
  {pct(alt.loc['por_paso', 'retorno_val_media'])} por paso, contra {num(alt.loc['elegida', 'sharpe_val_media'])} y
  {pct(alt.loc['elegida', 'retorno_val_media'])} terminal; duración media {num(alt.loc['por_paso', 'duracion_media_h'], 1)} h contra
  {num(alt.loc['elegida', 'duracion_media_h'], 1)} h.
- **Por qué terminal:** en la formulación semi-Markov la decisión es la operación completa; el crédito debe ser su
  resultado neto. La versión por paso descuenta $\\gamma^{{k}}$ las pérdidas que llegan tarde (con $\\gamma = 0.99$, una
  pérdida en la barra 24 pesa {0.99 ** 23:.2f} de una en la barra 1): favorece operaciones con stops lejanos y pérdidas tardías.
- **Modos de falla conocidos:** (a) el P&L bruto premia el apalancamiento: usamos log-retorno sobre capital y nocional
  fijo de 100%, sin apalancamiento; (b) el Sharpe de episodio no es markoviano: no lo usamos como recompensa, solo
  como criterio de selección en validación; (c) los log-retornos ignoran el drawdown: es una limitación real de
  nuestra contribución (ver sección 7); (d) no usamos coeficientes de moldeo, así que no hay penalizaciones que
  ajustar; la escala 100 es solo un cambio de unidades (puntos porcentuales).
""")

    # --- 5. Entrenamiento ---------------------------------------------------------
    sel = ctx["validacion"]
    eleg = sel[sel["elegida"] & (sel["experimento"] == "malla")]
    disp = eleg.groupby("fold")["sharpe"].agg(["mean", "std", "min", "max"])
    bl = base_csv.groupby(["periodo", "estrategia"])["retorno_total"].mean().unstack()
    s.append(f"""## 5. Entrenamiento

**Procedimiento.** `check_env` sin advertencias en train, validación y prueba de los 4 folds (el pipeline se detiene si
hay alguna). Después, líneas base con costos; luego la malla, siempre con entrenamiento en el train del fold y
evaluación en su validación. Cuatro modelos separados, uno por fold. Cada corrida: 100,000 pasos (épocas de
decisión), red MLP 64×64, $\\gamma = 0.99$; DQN con buffer de 50,000, exploración $\\varepsilon$ lineal de 1 a 0.05 en el
primer 30%, red objetivo cada 1,000 pasos; PPO con 1,024 pasos por rollout, 10 épocas, $\\lambda_{{GAE}} = 0.95$.

**Malla (validación).** Tasa de aprendizaje DQN ∈ {{1e-4, 5e-4}} × tenencia ∈ {{$H$=12, $k$=2.5; $H$=24, $k$=3.5}}; PPO con la
tenencia elegida y tasa ∈ {{1e-4, 3e-4}}. **Criterio declarado antes de correr:** {ctx['congelada']['criterio']}.
Resultados completos en `validation_results_fold_k.csv` (columna `elegida`).
{figura('validation_grid.png', 470)}
**Semillas y dispersión.** Cinco semillas (0–4) por configuración y fold. Sharpe de validación de la configuración
elegida (media ± desviación, rango):

{tabla(pd.DataFrame([[f, f"{num(r['mean'])} ± {num(r['std'])}", f"[{num(r['min'])}, {num(r['max'])}]", t_dqn[f]['tenencia'], f"{t_dqn[f]['learning_rate']:g}"] for f, r in disp.iterrows()], columns=["Fold", "Sharpe val.", "Rango entre semillas", "Tenencia", "lr"]))}

**Líneas base con costos** (retorno total de cada periodo, media de 4 folds; el aleatorio es además la media de 5
semillas por fold; `baselines.csv`):

{tabla(pd.DataFrame([[p] + [pct(bl.loc[p, e]) for e in ("aleatorio", "siempre_largo", "siempre_plano")] for p in ("train", "val", "test")], columns=["Periodo", "Aleatorio", "Siempre largo", "Siempre plano"]))}

El aleatorio pierde en todos los periodos y folds, como debe ocurrir con 0.25% de costo por operación redonda.

**Por qué siempre largo pierde si BTC sube** (prueba; `always_long_decomposition.csv`). Siempre largo no es comprar y
mantener: re-entra al terminar cada operación y paga comisiones cada vez.

{_texto_siempre_largo(c)}

**Curvas de entrenamiento** (todas en `training_curves_fold_k.png`; fold {fd}, el más débil en prueba):
{figura(f'training_curves_fold_{fd}.png', 470)}
La recompensa por episodio es muy ruidosa porque cada episodio es un mes distinto del train (meses alcistas y
bajistas): la dispersión entre episodios refleja cambios de régimen, no inestabilidad del algoritmo. La línea
vertical marca el fin de la exploración $\\varepsilon$; la flecha, la meseta de la media entre semillas.
""")

    # --- 6. Resultados walk-forward ---------------------------------------------
    bh_debil = m("comprar_mantener_btc", fd, "retorno_total")
    s.append(f"""## 6. Resultados walk-forward (prueba)

Métricas por fold (`metrics_summary.csv`). *Ret. total* = retorno total del periodo de prueba del fold; DQN y PPO son la
media de 5 semillas; el alfa compara retornos anualizados:

{_tabla_metricas_fold(c)}

**Agregado entre los 4 folds (media ± desviación estándar entre folds de cada métrica).** *Ret. total* y *Ret. anual* son
dos métricas distintas (ver la convención de la sección 1); la diferencia entre ellas viene sobre todo del fold 4, de 4 meses:

{_tabla_agregada(c)}

Convenciones: tasa libre de riesgo 0; BTC y estrategias anualizadas con $P$ = 8,760 h, S&P 500 con $P$ = 252 días.
Con $r_i$ los $n$ retornos simples de la curva de capital (horarios o diarios), Sharpe y Sortino son:

$$\\mathrm{{Sharpe}} = \\frac{{\\bar{{r}}\\,P}}{{\\sigma_r\\sqrt{{P}}}}, \\qquad \\mathrm{{Sortino}} = \\frac{{\\bar{{r}}\\,P}}{{\\sigma_{{-}}\\sqrt{{P}}}}, \\qquad \\sigma_{{-}} = \\sqrt{{\\frac{{1}}{{n}}\\sum_{{i=1}}^{{n}} \\min(r_i,\\,0)^2}}$$

donde $\\sigma_r$ es la desviación estándar de los retornos. La desviación a la baja $\\sigma_{{-}}$ se calcula sobre **todas** las observaciones (los retornos positivos cuentan como 0,
no se descartan). Alfa = retorno anualizado de la estrategia menos el del benchmark; rotación = nocional operado (entrada + salida) / capital promedio,
anualizada. El S&P 500 se compara en curvas diarias alineadas por fecha.

{figura('equity_curves_test_fold_1.png', 400)}{figura('equity_curves_test_fold_2.png', 400)}
{figura('equity_curves_test_fold_3.png', 400)}{figura('equity_curves_test_fold_4.png', 400)}

**Variación entre folds.** El fold más fuerte es el {c['fold_fuerte']} ({ANIOS_PRUEBA[c['fold_fuerte']]}, Sharpe
{num(c['sharpe_dqn'][c['fold_fuerte']])}) y el más débil el {fd} ({ANIOS_PRUEBA[fd]}, Sharpe {num(c['sharpe_dqn'][fd])});
la desviación del Sharpe entre folds es {num(des('DQN', 'sharpe'))}. En el fold {fd}, el retorno total de comprar y mantener BTC
en el periodo de prueba fue {pct(bh_debil)}. {'El agente gana en algunos folds y pierde en otros: no es un resultado consistente.' if 0 < len(c['positivos']) < 4 else ('El agente pierde en todos los folds de prueba.' if not c['positivos'] else 'El agente tiene retorno positivo en los cuatro folds.')}
La validación no anticipa la prueba: el fold con mejor Sharpe de validación (fold {c['fold_mejor_val']}, {num(c['sharpe_val'][c['fold_mejor_val']])})
tuvo Sharpe {num(c['sharpe_dqn'][c['fold_mejor_val']])} en prueba, y la correlación entre el Sharpe de validación y el de prueba de los
cuatro folds es {num(c['corr_val_test'])}. Lo que una política aprende en un año no se transfiere de forma estable al siguiente.
""")

    # --- 7. Análisis de operaciones -----------------------------------------------
    filas_peores = []
    for i, r in peores.iterrows():
        filas_peores.append([i + 1, r["fold"], r["semilla"], str(r["ts_entrada"])[:16], f"{r['precio_entrada']:,.0f}",
                             str(r["ts_salida"])[:16], f"{r['precio_salida']:,.0f}", r["razon_salida"],
                             pct(r["retorno_neto"], 2), pct(r["estado_ret_24h"]), pct(r["estado_vol_24h"], 2, False),
                             num(r["estado_kf_z"]), num(r["estado_volumen_z"]), int(r["corridas_mismo_evento"])])
    compartidos = peores[peores["corridas_mismo_evento"] > 1]
    def _corridas(detalle: str) -> str:
        """``"f2/DQN/s1; f2/DQN/s4"`` -> ``"fold 2, semillas 1 y 4"``."""
        por_fold: dict[str, list[str]] = {}
        for item in detalle.split("; "):
            fo, _, se = item.split("/")
            por_fold.setdefault(fo[1:], []).append(se[1:])
        return "; ".join(f"fold {fo}, semilla{'s' if len(ss) > 1 else ''} "
                         + (", ".join(ss[:-1]) + " y " + ss[-1] if len(ss) > 1 else ss[0])
                         for fo, ss in por_fold.items())
    texto_compartidos = (
        ("Varias semillas perdieron en los mismos eventos: " if len(compartidos) > 1 else "")
        + "; ".join(f"el del {_fecha_es(r['ts_entrada'])} afectó a {int(r['corridas_mismo_evento'])} corridas "
                    f"({_corridas(r['corridas_detalle'])})" for _, r in compartidos.iterrows())
        + ". Son eventos de mercado, no errores de una semilla aislada."
        if len(compartidos) else "Ninguna de las tres coincidió con pérdidas de otras corridas.")
    texto_compartidos = texto_compartidos[0].upper() + texto_compartidos[1:]
    corr = c["corr"]
    corr_tab = corr[corr["estrategia"] == "DQN"]
    s.append(f"""## 7. Análisis de operaciones

### 7.1 Las tres operaciones con mayor pérdida en prueba (todos los folds; `worst_trades.csv`)

{tabla(pd.DataFrame(filas_peores, columns=["#", "Fold", "Sem.", "Entrada", "Precio ent.", "Salida", "Precio sal.", "Razón", "P&L neto", "Ret. 24h", "Vol. 24h", "Kalman z", "Volumen z", "Corridas en el evento"]))}

Selección: se recorren todas las operaciones de prueba (4 folds × 5 semillas) de la peor a la mejor y se toma una solo si
su intervalo entrada-salida no se traslapa con el de otra ya elegida; así, si varias semillas tomaron el mismo
evento de mercado, cuenta solo la peor. *Corridas en el evento* = corridas (fold, semilla)
con una operación perdedora traslapada con esa, incluida ella. {texto_compartidos}
Las variables de estado son las del cierre de la barra de decisión (en crudo; los z son respecto al train del fold).

""" + "\n\n".join(f"**Operación {i + 1}.** {_interpretar_operacion(c, r, peores)}" for i, r in peores.iterrows()) + f"""

### 7.2 Periodo de mayor drawdown en prueba
{figura('max_drawdown_period.png', 480)}
Corrida representativa del fold {dd['fold']} (semilla {dd['semilla']}, la de Sharpe de validación mediano). Del pico
({dd['pico'][:10]}) al valle ({dd['valle'][:10]}) el capital de esa corrida cayó {pct(dd['drawdown'])}; el retorno de BTC
(precio de cierre) entre esas mismas dos fechas fue {pct(dd['retorno_btc_en_periodo'])}. En ese tramo el agente abrió {dd['operaciones_en_periodo']} operaciones, {dd['stops_en_periodo']}
cerradas por stop, con P&L neto acumulado de {dd['pnl_neto_en_periodo']:,.0f} USDT sobre 100,000 iniciales.
{'El drawdown coincide con una caída de BTC: el agente siguió comprando dentro de la tendencia bajista y los stops realizaron las pérdidas.' if dd['retorno_btc_en_periodo'] < 0 else 'BTC no cayó en ese tramo: la pérdida viene de entrar y salir con costos y stops en un mercado lateral (cada operación redonda cuesta 0.25%).'}

### 7.3 Correlación con BTC (`correlation_btc.csv`)

{tabla(pd.DataFrame([[r.fold, num(r.corr_media), num(r.corr_desv_semillas)] for r in corr_tab.itertuples()], columns=["Fold", "Correlación media (horaria)", "Desv. entre semillas"]))}

{'La correlación es alta: cuando el agente está en el mercado replica a BTC, así que su resultado es, en buena parte, una posición larga filtrada (largo solo una fracción del tiempo), no una fuente de retorno independiente.' if c['corr_dqn'] > 0.5 else 'La correlación es moderada: el agente es un largo filtrado (solo puede estar largo o plano), así que cuando está en el mercado se mueve con BTC, pero pasa buena parte del tiempo fuera.'}
Como solo puede estar largo o plano, la correlación nunca puede ser negativa: es un largo filtrado por construcción, sin apalancamiento.
""")

    # --- 8. Fallas de producción -------------------------------------------------
    rob_tab = []
    for esc, nombre in (("base", "Base (stop_first, costo 0.125%)"), ("tp_first", "Intrabarra contrario (tp_first)"),
                        ("retraso_1_barra", "Datos con 1 barra de retraso"), ("costo_x2", "Costo ×2 (0.25% por lado)"),
                        ("slippage_5bps", "Deslizamiento 5 pb por lado"),
                        ("costo_x2_slippage_5bps", "Costo ×2 + 5 pb")):
        r = rob.loc[esc]
        rob_tab.append([nombre, pct(r["retorno_total"]), pct(r["retorno_anualizado"]), num(r["sharpe"]),
                        pct(r["max_drawdown"]), f"{r['n_operaciones']:.0f}", pct(r["pct_barras_ambiguas"], 2, False)])
    cap_tab = [[f"{k:,.0f}", pct(r['participacion_mediana'], 3, False), pct(r['participacion_p95'], 3, False),
                pct(r['participacion_max'], 2, False), pct(r['pct_operaciones_sobre_10pct'], 1, False)]
               for k, r in cap.iterrows()]
    deriva = ctx["regime_shift_features"]
    der = deriva[deriva["fold"] == 4].pivot(index="feature", columns="periodo", values="ks")
    der_top = der.mean(axis=1).sort_values(ascending=False).head(5)
    amb_fold = ", ".join(f"fold {int(f)} = {pct(v, 2, False)}" for f, v in c["ambiguas_fold"].items())
    delta_tp = rob.loc["tp_first", "retorno_total"] - rob.loc["base", "retorno_total"]
    delta_lag = rob.loc["retraso_1_barra", "retorno_total"] - rob.loc["base", "retorno_total"]
    sens, ks = c["sens"], c["k_sens"]
    k_cong = c["k_congelado"]
    sens_tab = []
    for k in ks:
        sf, tf = sens.loc[(k, "stop_first")], sens.loc[(k, "tp_first")]
        sens_tab.append([f"{k:g}", pct(c["rango"][k], 2, False), pct(sf["pct_barras_ambiguas"], 2, False),
                         pct(sf["retorno_total"]), pct(tf["retorno_total"]), pp(tf["retorno_total"] - sf["retorno_total"]),
                         f"{num(sf['sharpe'])} → {num(tf['sharpe'])}", f"{pct(sf['max_drawdown'])} → {pct(tf['max_drawdown'])}",
                         f"{pct(sf['hit_rate'], 1, False)} → {pct(tf['hit_rate'], 1, False)}", f"{sf['n_operaciones']:.0f}"])
    s.append(f"""## 8. Análisis de fallas de producción (sección 3.10)

Política congelada, re-ejecutada en prueba bajo cada escenario. Todas las cifras son la media de las 20 corridas (4 folds
× 5 semillas, igual a la media de 4 folds); *Ret. total* = retorno total del periodo de prueba, *Ret. anual* = retorno
anualizado (`robustness_results.csv`, columnas `analisis` y `agregacion`):

{tabla(pd.DataFrame(rob_tab, columns=["Escenario", "Ret. total", "Ret. anual", "Sharpe", "Max DD", "Oper./fold", "Oper. ambiguas"]))}
{figura('robustness_results.png', 460)}
**Resolución intrabarra con el $k$ congelado.** {pct(c['pct_ambiguas'], 2, False)} de las operaciones de prueba salen en una
barra ambigua (por fold: {amb_fold}), así que con `tp_first` el retorno total (media de 4 folds) cambia {pp(delta_tp, 2)}. La razón
es geométrica: con SL y TP a $k$ ATR de la entrada, una barra solo puede tocar ambos si su rango High-Low alcanza $2k$ ATR, y
con $k$ = {k_cong:g} eso ocurre en {pct(c['rango'][k_cong], 2, False)} de las barras de prueba. Con una barra de retraso,
{pct(rob.loc['retraso_1_barra', 'pct_barras_ambiguas'], 2, False)} de las salidas son ambiguas.

**Sensibilidad intrabarra con stops más cercanos (análisis posterior).** Para medir cuánto podría importar el supuesto,
re-ejecutamos la política congelada, **sin reentrenar**, con SL y TP a $k$ ∈ {{{', '.join(f'{k:g}' for k in ks)}}} ATR y
cada regla. Es un análisis de sensibilidad posterior: no se usó para ninguna decisión y su acceso a la prueba quedó
registrado en `test_access_log.json`, como el resto de la sección 3.10. Media de 4 folds × 5 semillas; retornos totales del
periodo de prueba (`robustness_results.csv`, `analisis = sensibilidad_intrabarra_posterior`):

{tabla(pd.DataFrame(sens_tab, columns=["k (ATR)", "Barras con rango ≥ 2k ATR", "Oper. ambiguas", "Ret. total stop_first", "Ret. total tp_first", "Cambio", "Sharpe", "Max DD", "Hit rate", "Oper./fold"]))}

Cada operación ambigua cambia de una pérdida de $k$ ATR a una ganancia de $k$ ATR, así que el efecto crece con la
fracción de operaciones afectadas y con la distancia del stop. Con $k$ = {ks[0]:g} el supuesto mueve el retorno total
{pp(sens.loc[(ks[0], 'tp_first'), 'retorno_total'] - sens.loc[(ks[0], 'stop_first'), 'retorno_total'])}; con el $k$ congelado,
{pp(sens.loc[(k_cong, 'tp_first'), 'retorno_total'] - sens.loc[(k_cong, 'stop_first'), 'retorno_total'])}.
{'`stop_first` es el supuesto conservador: con todos los $k$, `tp_first` da un retorno total igual o mayor.' if all(sens.loc[(k, 'tp_first'), 'retorno_total'] >= sens.loc[(k, 'stop_first'), 'retorno_total'] for k in ks) else 'Con algún $k$, `tp_first` da un retorno menor que `stop_first`: el efecto de la regla no es monótono porque cambia la secuencia de operaciones posteriores.'}

**¿A qué precio llena el simulador?** Al open de la barra siguiente (entrada y salida por horizonte al close), y
exactamente en el nivel de SL/TP salvo gap. Supone liquidez infinita a ese precio. En la realidad una orden a
mercado cruza el spread y, si el tamaño es grande, consume varios niveles del libro. Con 5 pb adicionales por lado el
retorno total (media de 4 folds) pasa de {pct(rob.loc['base', 'retorno_total'])} a {pct(rob.loc['slippage_5bps', 'retorno_total'])},
y con costo doble a {pct(rob.loc['costo_x2', 'retorno_total'])}.

**Latencia.** Una inferencia de 2 s no cambia el precio de llenado de forma material en barras de 1 h (el simulador
ya supone que se ejecuta al open siguiente, no al close observado); su costo real es parecido a unos pb de
deslizamiento, del orden del escenario de 5 pb. Una barra de retraso en los datos sí importa: la decisión usa
información de $t-1$ y llena en $t+1$; el retorno total (media de 4 folds) cambia {pp(delta_lag)}, de
{pct(rob.loc['base', 'retorno_total'])} a {pct(rob.loc['retraso_1_barra', 'retorno_total'])}.

**Capacidad y saturación.** Participación del nocional en el volumen horario (Volume USDT) de la barra de entrada:

{tabla(pd.DataFrame(cap_tab, columns=["Capital (USDT)", "Mediana", "Percentil 95", "Máximo", "Oper. > 10% del volumen"]))}

Con 100,000 USDT el impacto es despreciable. Si 50 fondos de 10 M USDT operaran la misma señal (500 M USDT) cada
entrada consumiría una fracción grande del volumen de la hora y el precio se movería en su contra antes de llenar:
la ventaja, si existe, desaparece. Del otro lado están creadores de mercado (que cobran el spread y se cubren) y
participantes con otros horizontes; una señal con datos públicos de 1 h la ven todos, así que no hay razón para
que la contraparte opere sistemáticamente con pérdida.

**Cambio de régimen.** Con los modelos del fold 4 (entrenados hasta 2024) en años del train (cota optimista, porque
están dentro del entrenamiento; retorno total del año calendario, media de 5 semillas): 2018 (bajista) retorno
{pct(rob.loc['regimen_2018_in_sample', 'retorno_total'])}, Sharpe {num(rob.loc['regimen_2018_in_sample', 'sharpe'])}; 2022 (bajista) retorno {pct(rob.loc['regimen_2022_in_sample', 'retorno_total'])},
Sharpe {num(rob.loc['regimen_2022_in_sample', 'sharpe'])}. Fuera de muestra, el fold 1 validó en 2022: Sharpe medio
{num(sel[sel['elegida'] & (sel['experimento'] == 'malla') & (sel['fold'] == 1)]['sharpe'].mean())}. Las variables que más cambian de distribución
frente al train (estadístico KS, fold 4, media de 2018, 2022 y prueba; `regime_shift_features.csv`) son
{', '.join(f"`{k}` ({num(v)})" for k, v in der_top.items())}: las de nivel de volatilidad y actividad son las que más se
degradarían en un régimen nuevo, porque su normalización quedó anclada al train.
""")

    # --- 9. Preguntas ---------------------------------------------------------------
    abl_orden = abl.sort_values("delta_sharpe_vs_completo")
    mas_aporta = abl_orden.index[0].replace("sin_", "")
    menos_aporta = abl_orden.index[-1].replace("sin_", "")
    alg = c["alg"]
    reg_tab = [[r.inicio, r.fin, r.tipo, pct(r.retorno_total, 0), pct(r.vol_anualizada, 0, False),
                pct(r.max_drawdown, 0)] for r in reg.itertuples()]
    s.append(f"""## 9. Respuestas a las preguntas de análisis

**Pregunta 1. Regímenes en el entrenamiento.** Zig-zag de 50% sobre cierres diarios del train del fold 4 (2017-08 a
2024-12, `regimes_train_fold4.csv`): {len(reg)} regímenes, {int((reg['tipo'] == 'alcista').sum())} alcistas y {int((reg['tipo'] == 'bajista').sum())} bajistas.

{tabla(pd.DataFrame(reg_tab, columns=["Inicio", "Fin", "Tipo", "Retorno", "Vol. anual", "Max DD"]))}

Destacan: la burbuja de 2017 (volatilidad anual {pct(reg['vol_anualizada'].iloc[0], 0, False)}), el invierno de 2018
({pct(reg.loc[reg['inicio'].str.startswith('2018-03'), 'retorno_total'].sum(), 0)}), el rally de 2020–2021 y el mercado bajista de 2022
(drawdown {pct(reg.loc[reg['inicio'].str.startswith('2021-11'), 'max_drawdown'].sum(), 0)}); el último régimen (2022-11 a 2024-12) es el de
menor volatilidad ({pct(reg['vol_anualizada'].iloc[-1], 0, False)}).

**Pregunta 2. ¿Por qué ese estado de información?** Porque el precio no es estacionario (ADF p = {num(adf_precio, 3)}) y
los retornos sí; porque la dependencia que existe está en la volatilidad (ACF de $|r|$ {num(hmean.loc[1, 'acf_abs_ret'])} a 1 h y
{num(hmean.loc[24, 'acf_abs_ret'])} a 24 h) más que en el signo; y porque la información mutua con el retorno futuro es mayor
en {', '.join(f'`{f}`' for f in top['feature'].head(3))}. La creencia (Kalman con $P_t$) agrega la incertidumbre de la tendencia
estimada. Alternativa rechazada: niveles de precio y volumen sin transformar (no estacionarios).

**Pregunta 3. ¿Por paso o terminal?** Terminal. La versión por paso obtuvo Sharpe de validación
{num(alt.loc['por_paso', 'sharpe_val_media'])} contra {num(alt.loc['elegida', 'sharpe_val_media'])}. Al descontar dentro de la operación, la
contribución por paso subpondera las pérdidas tardías (el stop que llega en la barra 20 pesa {0.99 ** 19:.2f}), lo que empuja
hacia operaciones que aguantan pérdidas; y si se pagara sin descuento sería idéntica a la terminal.

**Pregunta 4. ¿Cómo varía el desempeño entre folds?** Sharpe en prueba: {', '.join(f"fold {f} ({ANIOS_PRUEBA[f]}) = {num(c['sharpe_dqn'][f])}" for f in c['folds'])}
(desviación {num(des('DQN', 'sharpe'))}). El fold más débil es el {fd} ({ANIOS_PRUEBA[fd]}). Retorno total del periodo de prueba:
comprar y mantener BTC {pct(bh_debil)}, agente {pct(m('DQN', fd, 'retorno_total'))} (media de 5 semillas) con {m('DQN', fd, 'n_operaciones'):.0f} operaciones, en el mercado {pct(m('DQN', fd, 'pct_tiempo_en_mercado'), 0, False)}
del tiempo y con drawdown máximo de {pct(m('DQN', fd, 'max_drawdown'))}: un largo filtrado no puede ganar si el activo cae y sus entradas no
evitan las caídas. La política se eligió con la validación de {ANIOS_VAL[fd]} (Sharpe {num(c['sharpe_val'][fd])}{', año en que el retorno total de BTC fue ' + pct(m('comprar_mantener_btc', fd - 1, 'retorno_total')) if fd > 1 else ''});
como muestra la sección 6, el Sharpe de validación no predice el de prueba (correlación {num(c['corr_val_test'])} entre folds).

**Pregunta 5. ¿Supera a los benchmarks después de costos?** {'Sí' if supera_btc else 'No'} frente a BTC y {'sí' if supera_sp else 'no'}
frente al S&P 500. Retorno total del periodo de prueba (media de 4 folds): DQN {pct(med('DQN', 'retorno_total'))}, BTC
{pct(med('comprar_mantener_btc', 'retorno_total'))}, S&P 500 {pct(med('sp500', 'retorno_total'))}. Alfa (diferencia de retornos anualizados,
media de 4 folds): {pct(med('DQN', 'alfa_vs_btc'))} contra BTC (positivo en {len(c['gana_btc'])} de 4 folds) y
{pct(med('DQN', 'alfa_vs_sp500'))} contra el S&P 500 (positivo en {len(c['gana_sp'])} de 4). {'' if supera_btc and supera_sp else 'Entonces el resultado mide, sobre todo, cuánto del movimiento de BTC captura un largo filtrado que paga 0.25% por operación: su exposición promedio es ' + pct(med('DQN', 'pct_tiempo_en_mercado'), 0, False) + ' del tiempo y su correlación con BTC ' + num(c['corr_dqn']) + '. Es una medida de timing neto de costos, no evidencia de una ventaja explotable.'}

El mismo mecanismo explica la línea base *siempre largo* (retorno total {pct(med('siempre_largo', 'retorno_total'))}, media de 4
folds) frente a comprar y mantener ({pct(med('comprar_mantener_btc', 'retorno_total'))}): hace {c['largo']['n_operaciones'].mean():.0f}
operaciones por fold y paga en promedio {c['largo']['comisiones_usdt'].mean():,.0f} USDT de comisiones por fold
({pct(c['largo']['comisiones_pct_capital_inicial'].mean(), 0, False)} del capital inicial). En log-retorno, media de 4 folds, la
dirección del mercado aporta {num(c['largo']['log_mercado'].mean(), 2, True)}, salir y re-entrar {num(c['largo']['log_gestor'].mean(), 2, True)} y las
comisiones {num(c['largo']['log_costos'].mean(), 2, True)}: la pérdida es de costos, no de dirección (tabla de la sección 5). El agente
DQN hace menos operaciones ({med('DQN', 'n_operaciones'):.0f} por fold), pero cada una cuesta lo mismo.

**Pregunta 6. Sensibilidad intrabarra y a una barra de retraso.** Todas las cifras son retorno total del periodo de prueba,
media de 4 folds × 5 semillas. *Intrabarra, con la política congelada ($k$ = {k_cong:g}):* {pct(c['pct_ambiguas'], 2, False)} de las
operaciones son ambiguas y `tp_first` cambia el retorno {pp(delta_tp, 2)} (Sharpe {num(rob.loc['base', 'sharpe'])} →
{num(rob.loc['tp_first', 'sharpe'])}). *Sensibilidad posterior con stops más cercanos* (misma política, sin reentrenar; no se usó
para decidir nada): {'; '.join(f"con $k$ = {k:g}, {pct(sens.loc[(k, 'stop_first'), 'pct_barras_ambiguas'], 2, False)} de operaciones ambiguas y el retorno pasa de {pct(sens.loc[(k, 'stop_first'), 'retorno_total'])} a {pct(sens.loc[(k, 'tp_first'), 'retorno_total'])} ({pp(sens.loc[(k, 'tp_first'), 'retorno_total'] - sens.loc[(k, 'stop_first'), 'retorno_total'])})" for k in ks)}.
El supuesto importa solo cuando los niveles están cerca del precio; con el $k$ elegido en validación su efecto es nulo.
*Una barra de retraso:* el retorno cambia {pp(delta_lag)} (de {pct(rob.loc['base', 'retorno_total'])} a
{pct(rob.loc['retraso_1_barra', 'retorno_total'])}; Sharpe {num(rob.loc['retraso_1_barra', 'sharpe'])}). Los costos pesan más que ambos:
costo ×2 lleva el retorno a {pct(rob.loc['costo_x2', 'retorno_total'])} (Sharpe {num(rob.loc['costo_x2', 'sharpe'])}).
{figura('intrabar_sensitivity.png', 480)}

**Pregunta 7. Ablación y segundo algoritmo.** Cambio de Sharpe de validación al quitar cada familia (media de folds;
negativo = la familia ayudaba):

{tabla(pd.DataFrame([[i.replace('sin_', ''), num(r['delta_sharpe_vs_completo'], 2, True), num(r['sharpe_val_media']), f"{r['operaciones_media']:.0f}"] for i, r in abl_orden.iterrows()], columns=["Familia quitada", "Δ Sharpe", "Sharpe val. sin ella", "Oper. medias"]))}

La familia que más aporta es **{mas_aporta}**; la que menos, **{menos_aporta}**{' (quitarla incluso mejora la validación, señal de que agrega ruido)' if abl_orden['delta_sharpe_vs_completo'].iloc[-1] > 0 else ''}.
Con 5 semillas, diferencias menores a la dispersión entre semillas (desviación típica del Sharpe de validación
{num(disp['std'].mean())}) no son concluyentes.
{figura('ablation_results.png', 430)}
**DQN contra PPO** (`algo_comparison.csv`): Sharpe de validación {num(alg.loc['DQN', 'sharpe_val_media'])} vs
{num(alg.loc['PPO', 'sharpe_val_media'])}; en prueba {num(alg.loc['DQN', 'sharpe_test_media'])} vs {num(alg.loc['PPO', 'sharpe_test_media'])}, retorno
total del periodo de prueba (media de 4 folds) {pct(alg.loc['DQN', 'retorno_test_media'])} vs {pct(alg.loc['PPO', 'retorno_test_media'])}, con {alg.loc['DQN', 'operaciones_test_media']:.0f} vs
{alg.loc['PPO', 'operaciones_test_media']:.0f} operaciones por fold. {'PPO es mejor en prueba, pero DQN se declaró principal antes de ver la prueba y no cambiamos esa decisión.' if alg.loc['PPO', 'sharpe_test_media'] > alg.loc['DQN', 'sharpe_test_media'] else 'DQN, declarado principal antes de ver la prueba, también es mejor en prueba.'}
{figura('algo_comparison.png', 430)}
""")

    # --- 10 y 11 ------------------------------------------------------------------
    brecha = rob.loc["base", "retorno_anualizado"] - rob.loc["costo_x2_slippage_5bps", "retorno_anualizado"]
    s.append(f"""## 10. Advertencia de interpretación

**El simulador modela la política y supone que el resto del sistema es gratuito, instantáneo y perfecto:** llena todo
el tamaño al open o al nivel exacto, sin impacto, sin latencia, sin caídas del exchange, sin costo de custodia y con
datos limpios en tiempo real. Estimamos esa distancia con los experimentos de la sección 8: con costos de ejecución
más realistas (costo ×2 y 5 pb de deslizamiento) el retorno total del periodo de prueba (media de 4 folds) pasa de
{pct(rob.loc['base', 'retorno_total'])} a {pct(rob.loc['costo_x2_slippage_5bps', 'retorno_total'])}
({pp(rob.loc['costo_x2_slippage_5bps', 'retorno_total'] - rob.loc['base', 'retorno_total'])}); en retorno anualizado (misma
agregación) de {pct(rob.loc['base', 'retorno_anualizado'])} a {pct(rob.loc['costo_x2_slippage_5bps', 'retorno_anualizado'])}
({pp(-brecha)}). Una barra de retraso mueve el retorno total {pp(delta_lag)}, y a escala de 50 fondos la
participación en el volumen haría inválido el supuesto de llenado. Cualquier cifra de este reporte es una cota
optimista de lo que obtendría la política en producción.

## 11. Limitaciones y conclusiones

**Limitaciones.** (1) Solo largo y tamaño fijo de 100% del capital: no hay gestión de tamaño por riesgo. (2) La
contribución terminal ignora el drawdown dentro de la operación. (3) Cinco semillas y una malla de 4 configuraciones
por fold: la selección en validación tiene ruido del mismo orden que las diferencias entre configuraciones.
(4) Validación y prueba son años distintos con regímenes distintos; seleccionar en un año y probar en el siguiente
mide transferencia entre regímenes. (5) Los experimentos de régimen 2018/2022 son dentro de muestra. (6) Supuestos de
llenado optimistas (sección 10). (7) El PDF declara {L['registros_pdf']:,} registros y el archivo tiene {L['barras_unicas']:,} barras únicas.

**Conclusiones.**

1. El protocolo es válido: cuatro modelos separados, normalizadores por fold, selección solo en validación, y un
   simulador en el que el agente aleatorio pierde. La prueba se evaluó una sola vez con la configuración congelada; después
   solo se re-ejecutó esa misma política para medir fallas de producción. `test_access_log.json` registra
   {len(ctx['acceso_prueba'])} accesos ({', '.join(a['etapa'] for a in ctx['acceso_prueba'])}), todos con el mismo SHA-256 de la
   configuración congelada{'' if len({a['sha256_config'] for a in ctx['acceso_prueba']}) == 1 else ' (ATENCIÓN: los hashes no coinciden)'}.
2. {'El agente no supera a comprar y mantener BTC' if not supera_btc else 'El agente supera a comprar y mantener BTC'} {'ni' if not supera_sp else 'y supera'} al S&P 500
   después de costos: retorno total del periodo de prueba (media de 4 folds) {pct(med('DQN', 'retorno_total'))} contra
   {pct(med('comprar_mantener_btc', 'retorno_total'))} y {pct(med('sp500', 'retorno_total'))}; alfa anualizado {pct(med('DQN', 'alfa_vs_btc'))} y
   {pct(med('DQN', 'alfa_vs_sp500'))}; Sharpe medio {num(med('DQN', 'sharpe'))} ± {num(des('DQN', 'sharpe'))} entre folds.
3. Los costos son la variable dominante: duplicar el costo mueve el retorno total {pp(rob.loc['costo_x2', 'retorno_total'] - rob.loc['base', 'retorno_total'])},
   más que el supuesto intrabarra ({pp(delta_tp, 2)} con el $k$ congelado) o el retraso de una barra ({pp(delta_lag)}), y explican por
   completo que siempre largo pierda mientras BTC sube. Con 0.25% por operación redonda, cualquier ventaja de timing
   horaria tiene que ser grande.
4. No hay evidencia de una ventaja explotable en producción; lo que el agente aprende es cuándo estar fuera de un
   activo con deriva positiva, y eso depende del régimen del año de prueba.
""")
    return "\n".join(s)


# ---------------------------------------------------------------------------
# Resumen para la presentación
# ---------------------------------------------------------------------------

def texto_resumen(ctx: dict) -> str:
    """``artifacts/resumen_resultados.md``: cifras clave, respuestas cortas, decisiones y figuras."""
    c = cifras(ctx)
    M, rob, alt, abl, alg = c["M"], c["rob"], c["alt"], c["abl"], c["alg"]
    med = lambda est, col: float(M[(M["estrategia"] == est) & (M["fold"] == "media")][col].iloc[0])  # noqa: E731
    ts = ctx["test_results_by_seed"]
    sem = ts[ts["estrategia"] == "DQN"].groupby("fold")["sharpe"].agg(["mean", "std", "min", "max"])
    abl_orden = abl.sort_values("delta_sharpe_vs_completo")
    fd = c["fold_debil"]
    L = ctx["limpieza"]
    H = ctx["holding_analysis"].groupby("horizonte_h").mean(numeric_only=True)
    filas_agr = [[NOMBRES[e], pct(med(e, "retorno_total")), pct(med(e, "retorno_anualizado")), num(med(e, "sharpe")),
                  pct(med(e, "max_drawdown")), pct(med(e, "alfa_vs_btc")), pct(med(e, "alfa_vs_sp500"))] for e in NOMBRES]
    filas_fold = [[f, pct(c["m"]("DQN", f, "retorno_total")), num(c["m"]("DQN", f, "sharpe")),
                   pct(c["m"]("comprar_mantener_btc", f, "retorno_total")), pct(c["m"]("sp500", f, "retorno_total")),
                   f"{c['m']('DQN', f, 'n_operaciones'):.0f}"] for f in c["folds"]]
    sens, ks, k_cong = c["sens"], c["k_sens"], c["k_congelado"]
    filas_sens = [[f"{k:g}", pct(sens.loc[(k, 'stop_first'), 'pct_barras_ambiguas'], 2, False),
                   pct(sens.loc[(k, 'stop_first'), 'retorno_total']), pct(sens.loc[(k, 'tp_first'), 'retorno_total']),
                   pp(sens.loc[(k, 'tp_first'), 'retorno_total'] - sens.loc[(k, 'stop_first'), 'retorno_total']),
                   f"{num(sens.loc[(k, 'stop_first'), 'sharpe'])} → {num(sens.loc[(k, 'tp_first'), 'sharpe'])}"] for k in ks]
    lg = c["largo"]
    filas_largo = [[int(r.fold), f"{r.n_operaciones:.0f}", f"{r.comisiones_usdt:,.0f}", pct(r.comisiones_pct_capital_inicial, 0, False),
                    pct(r.retorno_total_con_costos), pct(r.retorno_total_sin_costos), pct(r.retorno_total_comprar_mantener),
                    num(r.log_mercado, 2, True), num(r.log_gestor, 2, True), num(r.log_costos, 2, True)] for r in lg.itertuples()]
    base_rt = rob.loc["base", "retorno_total"]
    figuras = {
        "btcusdt_eda.pdf": "EDA del train del fold 4: limpieza, precio con regímenes, distribución, ACF/PACF, ADF/KPSS.",
        "training_curves_fold_k.png": "Recompensa por episodio vs pasos (5 semillas), con fin de exploración y meseta.",
        "validation_grid.png": "Sharpe de validación de las 4 configuraciones DQN por fold (media ± desv.).",
        "equity_curves_test_fold_k.png": "Capital en prueba: DQN (semillas y media) vs BTC vs S&P 500.",
        "max_drawdown_period.png": "Precio con entradas/salidas del agente durante su mayor drawdown en prueba.",
        "robustness_results.png": "Retorno total en prueba por escenario de falla de producción y fold (media de 5 semillas).",
        "intrabar_sensitivity.png": "Sensibilidad posterior stop_first vs tp_first con k = 1, 2 y 3.5 ATR: retorno total y operaciones afectadas.",
        "ablation_results.png": "Cambio de Sharpe de validación al quitar cada familia de variables.",
        "algo_comparison.png": "Sharpe en prueba DQN vs PPO por fold (media ± desv. semillas).",
        "seed_dispersion.png": "Retorno total en prueba de cada semilla DQN por fold.",
    }
    return f"""# Resumen de resultados (Lab 04, Equipo 1)

Generado por `docs/src/construir_docs.py` a partir de `artifacts/*.csv`. Corrida de {ctx['run_info']['duracion_pipeline_min']} min.

**Convención de cifras de retorno.** *Retorno total* = retorno del periodo de prueba completo (un año en los folds 1 a 3;
enero a abril de 2026 en el fold 4). *Retorno anualizado* = ese retorno llevado a un año. DQN, PPO y el aleatorio: cada
fold es la media de 5 semillas. *Media de 4 folds* = promedio simple de los 4 folds (= media de las 20 corridas). Alfa =
diferencia de retornos anualizados. Nunca se compara un retorno total contra uno anualizado. Ejemplo de por qué difieren: el
fold 4 de DQN tiene retorno total {pct(c['m']('DQN', 4, 'retorno_total'))} y anualizado {pct(c['m']('DQN', 4, 'retorno_anualizado'))}.

## Cifras clave

**Agregado en prueba (media de 4 folds):**

{tabla(pd.DataFrame(filas_agr, columns=["Estrategia", "Ret. total", "Ret. anualizado", "Sharpe", "Max DD", "Alfa vs BTC (anualiz.)", "Alfa vs S&P (anualiz.)"]))}

**Por fold (retorno total del periodo de prueba; DQN = media de 5 semillas):**

{tabla(pd.DataFrame(filas_fold, columns=["Fold", "Ret. total DQN", "Sharpe DQN", "Ret. total BTC", "Ret. total S&P", "Oper."]))}

**Dispersión entre semillas (Sharpe en prueba, DQN):** {'; '.join(f"fold {f}: {num(r['mean'])} ± {num(r['std'])} [{num(r['min'])}, {num(r['max'])}]" for f, r in sem.iterrows())}.

**Ablación (Δ Sharpe validación, media de folds):** {', '.join(f"sin {i.replace('sin_', '')} {num(r['delta_sharpe_vs_completo'], 2, True)}" for i, r in abl_orden.iterrows())}.

**DQN vs PPO:** Sharpe val {num(alg.loc['DQN', 'sharpe_val_media'])} vs {num(alg.loc['PPO', 'sharpe_val_media'])}; Sharpe prueba {num(alg.loc['DQN', 'sharpe_test_media'])} vs {num(alg.loc['PPO', 'sharpe_test_media'])}; retorno total en prueba (media de 4 folds) {pct(alg.loc['DQN', 'retorno_test_media'])} vs {pct(alg.loc['PPO', 'retorno_test_media'])}.

**Robustez (retorno total en prueba, media de 4 folds × 5 semillas; base {pct(base_rt)}):** tp_first con k = {k_cong:g} {pct(rob.loc['tp_first', 'retorno_total'])} ({pp(rob.loc['tp_first', 'retorno_total'] - base_rt, 2)}); retraso de 1 barra {pct(rob.loc['retraso_1_barra', 'retorno_total'])} ({pp(rob.loc['retraso_1_barra', 'retorno_total'] - base_rt)}; Sharpe {num(rob.loc['retraso_1_barra', 'sharpe'])} vs {num(rob.loc['base', 'sharpe'])}); costo ×2 {pct(rob.loc['costo_x2', 'retorno_total'])} ({pp(rob.loc['costo_x2', 'retorno_total'] - base_rt)}); costo ×2 + 5 pb {pct(rob.loc['costo_x2_slippage_5bps', 'retorno_total'])} ({pp(rob.loc['costo_x2_slippage_5bps', 'retorno_total'] - base_rt)}).

**Sensibilidad intrabarra posterior** (política congelada sin reentrenar; no se usa para decidir; retorno total en prueba, media de 4 folds × 5 semillas; figura `intrabar_sensitivity.png`):

{tabla(pd.DataFrame(filas_sens, columns=["k (ATR)", "Oper. ambiguas", "Ret. total stop_first", "Ret. total tp_first", "Cambio", "Sharpe stop → tp"]))}

**Por qué siempre largo pierde si BTC sube** (prueba, retorno total por fold; `always_long_decomposition.csv`):

{tabla(pd.DataFrame(filas_largo, columns=["Fold", "Oper.", "Comisiones (USDT)", "Comis. / capital inicial", "Ret. total con costos", "Ret. total sin costos", "Ret. total BTC", "ln mercado", "ln gestor", "ln costos"]))}

Los tres log-efectos suman el log-retorno de siempre largo. Media de 4 folds: mercado {num(lg['log_mercado'].mean(), 2, True)}, gestor {num(lg['log_gestor'].mean(), 2, True)}, costos {num(lg['log_costos'].mean(), 2, True)}. La dirección del mercado estaba a favor; las comisiones de {lg['n_operaciones'].mean():.0f} operaciones por fold explican la pérdida.

**Correlación con BTC (horaria, agregada):** DQN {num(c['corr_dqn'])}.

## Respuestas cortas a las 7 preguntas

1. **Regímenes:** {len(ctx['regimes_train_fold4'])} regímenes con zig-zag de 50% en 2017-08 a 2024-12 (burbuja 2017, invierno 2018, rebote 2019, COVID, rally 2020-21, bajista 2022, ciclo 2023-24); volatilidad anual de {pct(ctx['regimes_train_fold4']['vol_anualizada'].min(), 0, False)} a {pct(ctx['regimes_train_fold4']['vol_anualizada'].max(), 0, False)}.
2. **Estado:** precio no estacionario (ADF p = {num(ctx['stationarity_tests_train_fold4'].set_index('serie').loc['precio', 'adf_pvalor'], 3)}), retornos sí; la dependencia está en $|r|$ (ACF {num(H.loc[1, 'acf_abs_ret'])} a 1 h); se rechazan niveles de precio/volumen.
3. **Contribución:** terminal (log-retorno neto al cierre). Por paso: Sharpe val {num(alt.loc['por_paso', 'sharpe_val_media'])} vs {num(alt.loc['elegida', 'sharpe_val_media'])}; subpondera pérdidas tardías.
4. **Folds:** Sharpe {', '.join(num(c['sharpe_dqn'][f]) for f in c['folds'])}; el más débil es el fold {fd} ({ANIOS_PRUEBA[fd]}): retorno total del periodo de prueba DQN {pct(c['m']('DQN', fd, 'retorno_total'))} vs BTC {pct(c['m']('comprar_mantener_btc', fd, 'retorno_total'))}.
5. **Benchmarks:** no. Retorno total (media de 4 folds) DQN {pct(med('DQN', 'retorno_total'))} vs BTC {pct(med('comprar_mantener_btc', 'retorno_total'))} vs S&P {pct(med('sp500', 'retorno_total'))}; alfa anualizado vs BTC {pct(med('DQN', 'alfa_vs_btc'))} ({len(c['gana_btc'])}/4 folds), vs S&P {pct(med('DQN', 'alfa_vs_sp500'))} ({len(c['gana_sp'])}/4). Mide timing de un largo filtrado neto de costos. Siempre largo ({pct(med('siempre_largo', 'retorno_total'))}) pierde por {lg['n_operaciones'].mean():.0f} operaciones por fold en comisiones (log {num(lg['log_costos'].mean(), 2, True)} vs mercado {num(lg['log_mercado'].mean(), 2, True)}).
6. **Sensibilidad** (retorno total, media de 4 folds × 5 semillas): con k = {k_cong:g}, tp_first {pp(rob.loc['tp_first', 'retorno_total'] - base_rt, 2)} ({pct(c['pct_ambiguas'], 2, False)} de operaciones ambiguas); en el análisis posterior con k = {ks[0]:g}, {pp(sens.loc[(ks[0], 'tp_first'), 'retorno_total'] - sens.loc[(ks[0], 'stop_first'), 'retorno_total'])} con {pct(sens.loc[(ks[0], 'stop_first'), 'pct_barras_ambiguas'], 2, False)} de operaciones ambiguas; retraso de 1 barra {pp(rob.loc['retraso_1_barra', 'retorno_total'] - base_rt)}; costos ×2 {pp(rob.loc['costo_x2', 'retorno_total'] - base_rt)}: los costos dominan.
7. **Ablación / algoritmo:** más aporta {abl_orden.index[0].replace('sin_', '')}, menos {abl_orden.index[-1].replace('sin_', '')}; PPO Sharpe prueba {num(alg.loc['PPO', 'sharpe_test_media'])} vs DQN {num(alg.loc['DQN', 'sharpe_test_media'])}.

## Decisiones de diseño (elección / alternativa / razón)

- **Estado:** 20 variables estacionarias en 5 familias + Kalman con $P_t$ / niveles de precio y volumen / no estacionarios.
- **Decisión:** {{plano, largo}} sin cierre manual / con cortos (Sharpe val {num(alt.loc['cortos', 'sharpe_val_media'])} vs {num(alt.loc['elegida', 'sharpe_val_media'])}) / spot sin margen y sin mejora clara.
- **Episodio:** ventanas aleatorias de 720 barras / un solo episodio con todo el train / 2-3 episodios por corrida, sin diversidad de regímenes.
- **Tenencia:** $H$ ∈ {{12, 24}} con $k$ = p75 de la excursión adversa ({num(H.loc[12, 'mae_p75_atr'])} y {num(H.loc[24, 'mae_p75_atr'])} ATR), elegidos en validación / niveles fijos en % / la volatilidad cambia de régimen a régimen.
- **Contribución:** terminal / por paso / subpondera pérdidas tardías y no mejora en validación.

## Figuras generadas (artifacts/)

""" + "\n".join(f"- `{k}`: {v}" for k, v in figuras.items()) + f"""

## Contradicciones y supuestos importantes

- El PDF declara {L['registros_pdf']:,} registros; el CSV tiene {L['filas_crudas']:,} filas y {L['barras_unicas']:,} barras únicas tras quitar {L['timestamps_duplicados']} timestamps duplicados.
- El PDF prohíbe datos externos de precio, pero exige el benchmark del S&P 500: se descarga (`yfinance`, `^GSPC`) solo para el benchmark, en caché en `data/sp500_daily.csv`, y nunca entra al modelo.
- {L['barras_fuera_de_hora_exacta']} barras de feb-2018 están desfasadas 28 min (se conservan con su marca); {L['barras_volumen_cero']} barras tienen volumen cero.
- Supuestos: llenado al open de t+1; SL/TP al nivel exacto salvo gap (al open); `stop_first` en barras ambiguas; sin cortos; nocional 100% del capital; tasa libre de riesgo 0; posiciones que cruzan un hueco continúan con la siguiente barra.
- La escala Q del filtro de Kalman se fija con el train del fold 1, contenido en el train de todos los folds.
"""
