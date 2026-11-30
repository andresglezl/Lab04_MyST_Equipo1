"""Punto de entrada único del Laboratorio 04 (Equipo 1).

Uso:
    python main.py            # corrida completa (resultados finales)
    python main.py --quick    # prueba de humo: 1 semilla y pocos pasos

Etapas: datos -> EDA -> análisis de features -> check_env -> líneas base ->
malla de hiperparámetros (validación) -> alternativas, ablación y PPO
(validación) -> congelado de la configuración -> prueba (una sola vez) ->
robustez -> figuras -> reporte y walkthrough -> lista de verificación.

La carpeta ``code/`` se llama igual que el módulo ``code`` de la biblioteca
estándar. Para evitar el choque, nunca se hace ``import code``: se agrega la
carpeta al inicio de ``sys.path`` y sus módulos se importan por nombre
(``import data``, ``import env``...), que no existen en la biblioteca estándar.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "code"))
sys.path.insert(0, str(RAIZ / "docs" / "src"))

import pandas as pd  # noqa: E402
from stable_baselines3.common.env_checker import check_env  # noqa: E402

import construir_docs  # noqa: E402
import data  # noqa: E402
import evaluate  # noqa: E402
import plots  # noqa: E402
import train  # noqa: E402
from env import EntornoTrading  # noqa: E402

A = RAIZ / "artifacts"
RUTA_CONGELADA = A / "config_congelada.json"
ALGORITMO_PRINCIPAL = "DQN"
FOLDS = [1, 2, 3, 4]

#: Artefactos exigidos por el PDF (sección 3.8) más los que pide este proyecto.
EXIGIDOS = (["btcusdt_eda.pdf", "metrics_summary.csv", "baselines.csv", "ablation_results.csv",
             "algo_comparison.csv", "worst_trades.csv", "max_drawdown_period.png", "correlation_btc.csv",
             "robustness_results.csv", "intrabar_sensitivity.png", "always_long_decomposition.csv",
             "resumen_resultados.md", "config_congelada.json", "test_access_log.json"]
            + [f"{p}_fold_{k}.{e}" for k in FOLDS for p, e in
               (("feature_analysis", "csv"), ("training_curves", "png"), ("validation_results", "csv"),
                ("equity_curves_test", "png"), ("trade_log", "csv"), ("normalizer", "json"))])


def etapa(texto: str) -> None:
    """Imprime el avance con la hora."""
    print(f"[{datetime.now():%H:%M:%S}] {texto}", flush=True)


def etapa_datos():
    """Carga y limpia el CSV, calcula features y prepara cada fold (con su normalizador)."""
    df, resumen = data.cargar_datos()
    (A / "data_cleaning_summary.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    features = data.calcular_features(df, data.varianza_referencia_kalman(df))
    datos = {f: data.preparar_fold(df, features, f) for f in FOLDS}
    etapa(f"  {resumen['barras_unicas']} barras únicas ({resumen['diferencia_vs_pdf']} vs PDF), "
          f"{resumen['horas_faltantes']} horas faltantes")
    return df, resumen, features, datos


def etapa_analisis(df, resumen, features, datos, horizonte: int) -> None:
    """EDA (train del fold 4), análisis de features y de horizonte (train de cada fold)."""
    fin4 = data.indices_fold(df, 4)["train"][1]
    regimenes = data.identificar_regimenes(df, fin4)
    regimenes.to_csv(A / "regimes_train_fold4.csv", index=False)
    plots.generar_eda(df, features, resumen, regimenes, fin4, A / "btcusdt_eda.pdf").to_csv(
        A / "stationarity_tests_train_fold4.csv", index=False)
    horizonte_tabla = []
    for f in FOLDS:
        data.analisis_features(df, features, f, horizonte).to_csv(A / f"feature_analysis_fold_{f}.csv", index=False)
        horizonte_tabla.append(data.analisis_horizonte(df, features, f))
    pd.concat(horizonte_tabla).to_csv(A / "holding_analysis.csv", index=False)


def etapa_check_env(datos) -> None:
    """``check_env`` en train/val/test de cada fold; cualquier advertencia detiene el pipeline."""
    for f in FOLDS:
        for periodo in ("train", "val", "test"):
            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter("always")
                check_env(EntornoTrading(datos[f], periodo), warn=True)
            if avisos:
                raise RuntimeError(f"check_env emitió advertencias en fold {f} {periodo}: {avisos[0].message}")
    etapa("  check_env sin advertencias en los 4 folds")


def etapa_lineas_base(datos) -> pd.DataFrame:
    """Líneas base en train y validación. Si el aleatorio gana, el simulador está mal: se detiene."""
    tabla = pd.DataFrame([fila for f in FOLDS for p in ("train", "val") for fila in evaluate.lineas_base(datos[f], p)])
    aleatorio = tabla[tabla["estrategia"] == "aleatorio"].groupby(["fold", "periodo"])["retorno_total"].mean()
    if (aleatorio > 0).any():
        raise RuntimeError(f"El agente aleatorio gana dinero; revisar el simulador:\n{aleatorio}")
    etapa(f"  aleatorio pierde en todos los periodos (peor caso {aleatorio.max():+.1%})")
    return tabla


def etapa_validacion(datos, semillas, pasos, procesos):
    """Malla DQN, selección, y luego alternativas, ablación y PPO. Todo en validación."""
    res_malla, curvas_malla = train.correr_corridas(train.specs_malla(FOLDS, semillas, pasos), datos, procesos)
    elegidas = train.seleccionar(res_malla, ["tenencia", "learning_rate"])
    etapa("  DQN elegido: " + ", ".join(f"f{f}={e['tenencia']}/lr={e['learning_rate']:g}" for f, e in elegidas.items()))
    res_resto, curvas_resto = train.correr_corridas(
        train.specs_con_elegida(elegidas, semillas, pasos, data.FAMILIAS), datos, procesos)
    elegidas_ppo = train.seleccionar(res_resto[res_resto["experimento"] == "ppo"], ["learning_rate"])
    resultados = pd.concat([res_malla, res_resto], ignore_index=True)
    curvas = pd.concat([curvas_malla, curvas_resto], ignore_index=True)

    resultados["elegida"] = False
    for f, e in elegidas.items():
        resultados.loc[(resultados["fold"] == f) & (resultados["experimento"] == "malla")
                       & (resultados["tenencia"] == e["tenencia"])
                       & (resultados["learning_rate"] == e["learning_rate"]), "elegida"] = True
        resultados.loc[(resultados["fold"] == f) & (resultados["experimento"] == "ppo")
                       & (resultados["learning_rate"] == elegidas_ppo[f]["learning_rate"]), "elegida"] = True
    resultados["criterio_seleccion"] = train.CRITERIO
    for f in FOLDS:
        resultados[(resultados["fold"] == f) & (resultados["experimento"] != "ablacion")].to_csv(
            A / f"validation_results_fold_{f}.csv", index=False)
        curvas[curvas["fold"] == f].to_csv(A / f"training_curves_fold_{f}.csv", index=False)
    return resultados, curvas, elegidas, elegidas_ppo


def tabla_ablacion(resultados: pd.DataFrame) -> pd.DataFrame:
    """``ablation_results.csv``: variable quitada contra el modelo completo, por fold y agregado."""
    completo = resultados[resultados["elegida"] & (resultados["experimento"] == "malla")].assign(variante="completo")
    bloque = pd.concat([completo, resultados[resultados["experimento"] == "ablacion"]])
    tabla = (bloque.groupby(["fold", "variante"])
             .agg(sharpe_val_media=("sharpe", "mean"), sharpe_val_desv=("sharpe", "std"),
                  retorno_val_media=("retorno_total", "mean"), operaciones_media=("n_operaciones", "mean"))
             .reset_index())
    base = tabla[tabla["variante"] == "completo"].set_index("fold")["sharpe_val_media"]
    tabla["delta_sharpe_vs_completo"] = tabla["sharpe_val_media"] - tabla["fold"].map(base)
    agregado = (tabla.groupby("variante").mean(numeric_only=True).reset_index()
                .assign(fold="agregado").drop(columns=["sharpe_val_desv"]))
    agregado["sharpe_val_desv"] = tabla.groupby("variante")["sharpe_val_media"].std().to_numpy()
    return pd.concat([tabla, agregado], ignore_index=True)


def tabla_alternativas(resultados: pd.DataFrame) -> pd.DataFrame:
    """``design_alternatives.csv``: contribución por paso y cortos contra la elegida (validación)."""
    completo = resultados[resultados["elegida"] & (resultados["experimento"] == "malla")].assign(variante="elegida")
    bloque = pd.concat([completo, resultados[resultados["experimento"] == "alternativa"]])
    return (bloque.groupby(["fold", "variante"])
            .agg(sharpe_val_media=("sharpe", "mean"), sharpe_val_desv=("sharpe", "std"),
                 retorno_val_media=("retorno_total", "mean"), max_dd_media=("max_drawdown", "mean"),
                 operaciones_media=("n_operaciones", "mean"), duracion_media_h=("duracion_promedio_h", "mean"),
                 pct_tiempo_mercado=("pct_tiempo_en_mercado", "mean"))
            .reset_index())


def congelar(elegidas: dict, elegidas_ppo: dict, rapido: bool) -> None:
    """Escribe ``config_congelada.json``: lo ÚNICO que lee la etapa de prueba."""
    folds = {}
    for f in FOLDS:
        e, p = elegidas[f], elegidas_ppo[f]
        folds[str(f)] = {
            "DQN": {"tenencia": e["tenencia"], "learning_rate": e["learning_rate"],
                    "config_env": train.TENENCIAS[e["tenencia"]], "sharpe_val_medio": e["sharpe_val_medio"],
                    "semilla_representativa": e["semilla_representativa"], "modelos": e["modelos"]},
            "PPO": {"tenencia": e["tenencia"], "learning_rate": p["learning_rate"],
                    "config_env": train.TENENCIAS[e["tenencia"]], "sharpe_val_medio": p["sharpe_val_medio"],
                    "semilla_representativa": p["semilla_representativa"], "modelos": p["modelos"]},
        }
    contenido = {"fecha": datetime.now().isoformat(timespec="seconds"), "modo_rapido": rapido,
                 "criterio": train.CRITERIO, "algoritmo_principal": ALGORITMO_PRINCIPAL, "folds": folds}
    RUTA_CONGELADA.write_text(json.dumps(contenido, indent=2, default=str), encoding="utf-8")
    # Cada congelado abre una bitácora de accesos nueva: solo registra los de esta corrida.
    (A / "test_access_log.json").write_text("[]", encoding="utf-8")


def etapa_prueba(datos, features, base_trainval, resultados):
    """Prueba (una vez), métricas, bitácoras, análisis de operaciones y figuras de prueba."""
    sp = evaluate.cargar_sp500()
    prueba = evaluate.evaluar_prueba(RUTA_CONGELADA, datos, features, sp, train.CLASES)
    pd.concat([base_trainval, prueba["lineas_base_test"]], ignore_index=True).to_csv(A / "baselines.csv", index=False)
    evaluate.tabla_metricas(prueba).to_csv(A / "metrics_summary.csv", index=False)
    por_semilla = prueba["por_semilla"]
    por_semilla.to_csv(A / "test_results_by_seed.csv", index=False)

    for f in FOLDS:
        bit = prueba["bitacoras"][prueba["bitacoras"]["fold"] == f]
        bit.to_csv(A / f"trade_log_fold_{f}.csv", index=False)
        curvas = {s: c for (fo, alg, s), c in prueba["curvas"].items() if fo == f and alg == ALGORITMO_PRINCIPAL}
        b = prueba["benchmarks"][f]
        plots.curvas_capital_prueba(f, curvas, b["comprar_mantener_btc"], b["sp500"],
                                    A / f"equity_curves_test_fold_{f}.png")
    evaluate.peores_operaciones(prueba["bitacoras"]).to_csv(A / "worst_trades.csv", index=False)
    prueba["siempre_largo"].to_csv(A / "always_long_decomposition.csv", index=False)

    # Correlación con BTC: por fold (media entre semillas) y agregada (todas las corridas).
    corr = (por_semilla.groupby(["estrategia", "fold"])["corr_btc"].agg(["mean", "std"]).reset_index()
            .rename(columns={"mean": "corr_media", "std": "corr_desv_semillas"}))
    agregada = por_semilla.groupby("estrategia")["corr_btc"].agg(["mean", "std"]).reset_index().rename(
        columns={"mean": "corr_media", "std": "corr_desv_semillas"}).assign(fold="agregado")
    pd.concat([corr, agregada], ignore_index=True).to_csv(A / "correlation_btc.csv", index=False)

    # DQN contra PPO: validación (de la malla congelada) y prueba.
    val = (resultados[resultados["elegida"]].assign(estrategia=lambda d: d["algoritmo"])
           .groupby(["estrategia", "fold"])["sharpe"].agg(sharpe_val_media="mean", sharpe_val_desv="std"))
    tst = por_semilla.groupby(["estrategia", "fold"]).agg(
        sharpe_test_media=("sharpe", "mean"), sharpe_test_desv=("sharpe", "std"),
        retorno_test_media=("retorno_total", "mean"), retorno_test_desv=("retorno_total", "std"),
        max_dd_test_media=("max_drawdown", "mean"), operaciones_test_media=("n_operaciones", "mean"))
    algos = val.join(tst).reset_index()
    agregado_alg = algos.groupby("estrategia").mean(numeric_only=True).reset_index().assign(fold="agregado")
    pd.concat([algos, agregado_alg], ignore_index=True).to_csv(A / "algo_comparison.csv", index=False)

    # Mayor drawdown: entre las corridas representativas de cada fold, la más profunda.
    candidatos = []
    for f in FOLDS:
        s = prueba["congelada"]["folds"][str(f)][ALGORITMO_PRINCIPAL]["semilla_representativa"]
        curva = prueba["curvas"][(f, ALGORITMO_PRINCIPAL, s)]
        candidatos.append((evaluate.periodo_mayor_drawdown(curva), f, s, curva))
    (pico, valle, profundidad), f, s, curva = min(candidatos, key=lambda c: c[0][2])
    bit = prueba["bitacoras"]
    plots.grafica_max_drawdown(curva, bit[(bit["fold"] == f) & (bit["semilla"] == s)], datos[f], pico, valle,
                               f, s, A / "max_drawdown_period.png")
    precio = pd.Series(datos[f]["close"], index=pd.DatetimeIndex(datos[f]["timestamp"]))
    dentro = bit[(bit["fold"] == f) & (bit["semilla"] == s) & (pd.to_datetime(bit["ts_entrada"]) >= pico)
                 & (pd.to_datetime(bit["ts_entrada"]) <= valle)]
    info = {"fold": f, "semilla": s, "pico": str(pico), "valle": str(valle), "drawdown": profundidad,
            "retorno_btc_en_periodo": float(precio.loc[valle] / precio.loc[pico] - 1),
            "operaciones_en_periodo": int(len(dentro)), "stops_en_periodo": int((dentro["razon_salida"] == "stop").sum()),
            "pnl_neto_en_periodo": float(dentro["pnl_neto"].sum())}
    (A / "max_drawdown_period.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return prueba


def etapa_robustez(prueba, datos) -> None:
    """Fallas de producción, sensibilidad intrabarra posterior y deriva de variables por régimen."""
    fallas = evaluate.experimentos_robustez(prueba, datos, train.CLASES)
    sensibilidad = evaluate.sensibilidad_intrabarra(prueba, datos, train.CLASES)
    pd.concat([fallas, sensibilidad], ignore_index=True).to_csv(A / "robustness_results.csv", index=False)
    medias = sensibilidad[sensibilidad["fold"] == "media_folds_semillas"]
    plots.sensibilidad_intrabarra(medias, sensibilidad[sensibilidad["escenario"] == "rango_ambiguo"],
                                  A / "intrabar_sensitivity.png")
    resumen = fallas[(fallas["analisis"] == "fallas_produccion_3.10") & (fallas["periodo"] == "test")
                     & (fallas["fold"] != "media_folds_semillas")]
    resumen = resumen.groupby(["escenario", "fold"], sort=False)["retorno_total"].mean().reset_index()
    resumen["retorno_total"] *= 100
    plots.barras_por_grupo(resumen, "retorno_total", "escenario", "fold",
                           "Robustez de la política congelada en prueba (media de semillas)",
                           "Retorno total en prueba (%)", A / "robustness_results.png")
    ts = pd.Series(datos[4]["timestamp"])
    periodos = {str(a): (int(ts[ts.dt.year == a].index[0]), int(ts[ts.dt.year == a].index[-1])) for a in (2018, 2022)}
    deriva = [data.deriva_features(datos[f], {**({} if f != 4 else periodos), "test": datos[f]["periodos"]["test"]})
              for f in FOLDS]
    pd.concat(deriva, ignore_index=True).to_csv(A / "regime_shift_features.csv", index=False)


def etapa_figuras(resultados, curvas, elegidas, prueba, pasos) -> None:
    """Curvas de entrenamiento y figuras de validación, ablación, algoritmos y semillas."""
    for f in FOLDS:
        e = elegidas[f]
        sel = curvas[(curvas["fold"] == f) & (curvas["experimento"] == "malla")
                     & curvas["nombre"].str.contains(f"_{e['tenencia']}_lr{e['learning_rate']:g}_")]
        plots.curvas_entrenamiento(sel, f, train.HIPER_FIJOS["DQN"]["exploration_fraction"], pasos,
                                   A / f"training_curves_fold_{f}.png")
    malla = (resultados[resultados["experimento"] == "malla"]
             .assign(config=lambda d: d["tenencia"] + " lr=" + d["learning_rate"].map("{:g}".format))
             .groupby(["fold", "config"])["sharpe"].agg(["mean", "std"]).reset_index())
    plots.barras_por_grupo(malla, "mean", "fold", "config", "Malla DQN en validación (media ± desv. entre semillas)",
                           "Sharpe en validación", A / "validation_grid.png", error="std")
    abl = pd.read_csv(A / "ablation_results.csv")
    abl = abl[abl["variante"] != "completo"]
    plots.barras_por_grupo(abl, "delta_sharpe_vs_completo", "fold", "variante",
                           "Ablación por familia: cambio de Sharpe en validación", "Δ Sharpe vs modelo completo",
                           A / "ablation_results.png")
    alg = pd.read_csv(A / "algo_comparison.csv")
    plots.barras_por_grupo(alg, "sharpe_test_media", "fold", "estrategia", "DQN contra PPO en prueba",
                           "Sharpe en prueba (media ± desv. semillas)", A / "algo_comparison.png",
                           error="sharpe_test_desv")
    semillas = prueba["por_semilla"]
    semillas = semillas[semillas["estrategia"] == ALGORITMO_PRINCIPAL].assign(retorno=lambda d: 100 * d["retorno_total"])
    plots.barras_por_grupo(semillas, "retorno", "fold", "semilla", "Dispersión entre semillas en prueba (DQN)",
                           "Retorno total en prueba (%)", A / "seed_dispersion.png")


def lista_verificacion() -> bool:
    """Imprime qué artefactos exigidos existen."""
    faltan = [n for n in EXIGIDOS if not (A / n).exists()]
    faltan += [d for d in ("docs/reporte.pdf", "docs/walkthrough.pdf") if not (RAIZ / d).exists()]
    for n in EXIGIDOS:
        print(f"  [{'x' if (A / n).exists() else ' '}] artifacts/{n}")
    for d in ("docs/reporte.pdf", "docs/walkthrough.pdf"):
        print(f"  [{'x' if (RAIZ / d).exists() else ' '}] {d}")
    print(f"  metadatos de corridas: {len(list((A / 'run_metadata').glob('*.json')))} archivos")
    return not faltan


def main() -> None:
    """Ejecuta el pipeline completo con semillas fijas."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="prueba de humo (1 semilla, pocos pasos)")
    parser.add_argument("--procesos", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()
    semillas, pasos = ([0], 3_000) if args.quick else (train.SEMILLAS, train.PASOS)
    train.fijar_semillas(0)
    A.mkdir(exist_ok=True)
    inicio = time.time()

    etapa("1/9 Datos, limpieza y features")
    df, resumen, features, datos = etapa_datos()
    etapa("2/9 EDA y análisis de features (solo entrenamiento)")
    etapa_analisis(df, resumen, features, datos, horizonte=max(t["horizonte"] for t in train.TENENCIAS.values()))
    etapa("3/9 check_env")
    etapa_check_env(datos)
    etapa("4/9 Líneas base (train y validación)")
    base_trainval = etapa_lineas_base(datos)
    etapa(f"5/9 Malla, alternativas, ablación y PPO en validación ({len(semillas)} semillas, {pasos} pasos)")
    resultados, curvas, elegidas, elegidas_ppo = etapa_validacion(datos, semillas, pasos, args.procesos)
    tabla_ablacion(resultados).to_csv(A / "ablation_results.csv", index=False)
    tabla_alternativas(resultados).to_csv(A / "design_alternatives.csv", index=False)
    congelar(elegidas, elegidas_ppo, args.quick)
    etapa("6/9 Prueba (única vez, con config_congelada.json)")
    prueba = etapa_prueba(datos, features, base_trainval, resultados)
    etapa("7/9 Robustez y fallas de producción")
    etapa_robustez(prueba, datos)
    etapa("8/9 Figuras, resumen y documentos")
    etapa_figuras(resultados, curvas, elegidas, prueba, pasos)
    duracion = time.time() - inicio
    construir_docs.construir(duracion_pipeline_s=duracion, rapido=args.quick)
    etapa(f"9/9 Lista de verificación (pipeline en {duracion / 60:.1f} min)")
    completo = lista_verificacion()
    etapa("Listo." if completo else "Faltan artefactos (ver lista).")


if __name__ == "__main__":
    main()
