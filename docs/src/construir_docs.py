"""Genera ``docs/reporte.pdf``, ``docs/walkthrough.pdf`` y ``artifacts/resumen_resultados.md``.

Todas las cifras se leen de ``artifacts/`` (CSV y JSON producidos por el
pipeline); ningún número del reporte está escrito a mano. Se llama desde
``main.py`` al final de la corrida, o de forma independiente con
``python docs/src/construir_docs.py`` si los artefactos ya existen.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
A = RAIZ / "artifacts"
DOCS = RAIZ / "docs"
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "code"))
sys.path.insert(0, str(SRC))

import md_a_pdf  # noqa: E402
from reporte import texto_reporte, texto_resumen  # noqa: E402
from walkthrough import texto_walkthrough  # noqa: E402


def _json(nombre: str) -> dict:
    return json.loads((A / nombre).read_text(encoding="utf-8"))


def cargar_contexto() -> dict:
    """Lee todos los artefactos que usan los documentos."""
    csv = {n: pd.read_csv(A / f"{n}.csv") for n in (
        "metrics_summary", "baselines", "ablation_results", "algo_comparison", "worst_trades",
        "correlation_btc", "robustness_results", "design_alternatives", "holding_analysis",
        "always_long_decomposition", "regimes_train_fold4", "stationarity_tests_train_fold4", "test_results_by_seed",
        "regime_shift_features")}
    csv["validacion"] = pd.concat([pd.read_csv(A / f"validation_results_fold_{k}.csv") for k in range(1, 5)])
    csv["features"] = pd.concat([pd.read_csv(A / f"feature_analysis_fold_{k}.csv") for k in range(1, 5)])
    csv["bitacoras"] = pd.concat([pd.read_csv(A / f"trade_log_fold_{k}.csv") for k in range(1, 5)])
    return {**csv, "limpieza": _json("data_cleaning_summary.json"), "congelada": _json("config_congelada.json"),
            "drawdown": _json("max_drawdown_period.json"), "acceso_prueba": _json("test_access_log.json"),
            "run_info": _json("run_info.json"), "n_corridas": len(list((A / "run_metadata").glob("*.json")))}


def construir(duracion_pipeline_s: float | None = None, rapido: bool = False) -> None:
    """Escribe las fuentes Markdown y los PDF a partir de los artefactos."""
    if duracion_pipeline_s is not None:
        (A / "run_info.json").write_text(json.dumps(
            {"duracion_pipeline_min": round(duracion_pipeline_s / 60, 1), "modo_rapido": rapido}, indent=2),
            encoding="utf-8")
    ctx = cargar_contexto()
    documentos = {
        "reporte": (texto_reporte(ctx), "Lab 04 MyST - Reporte ejecutivo - Equipo 1"),
        "walkthrough": (texto_walkthrough(ctx), "Lab 04 MyST - Recorrido del código - Equipo 1"),
    }
    for nombre, (texto, titulo) in documentos.items():
        (SRC / f"{nombre}.md").write_text(texto, encoding="utf-8")
        paginas = md_a_pdf.convertir(texto, DOCS / f"{nombre}.pdf", [A], titulo)
        print(f"  docs/{nombre}.pdf: {paginas} páginas")
    (A / "resumen_resultados.md").write_text(texto_resumen(ctx), encoding="utf-8")


if __name__ == "__main__":
    construir()
