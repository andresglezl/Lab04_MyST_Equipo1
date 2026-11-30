# Lab 04 MyST: agente de RL para operar BTCUSDT

Microestructuras y Sistemas de Trading, ITESO. **Equipo 1.**

| Integrantes |
|---|
| Ernesto Andrés González Lomelí |
| Rogelio Adrián Arroyo Valencia |

**Nivel de alcance:** completo (todos los requisitos de los lineamientos del Lab 04).

Un agente de Stable-Baselines3 (DQN, con PPO como segundo algoritmo) opera BTCUSDT horario dentro de un
gestor de posiciones **semi-Markov**: decide solo cuando está plano y cada posición se cierra por
horizonte, stop-loss o take-profit. El descuento entre decisiones es $\gamma^{\tau}$, donde $\tau$ es la
duración real de la transición. Se evalúa con walk-forward de 4 folds contra comprar y mantener BTC y
contra indexar al S&P 500, con 0.125% de costo por lado.

- Reporte ejecutivo: [`docs/reporte.pdf`](docs/reporte.pdf)
- Recorrido del código: [`docs/walkthrough.pdf`](docs/walkthrough.pdf)
- Presentación: [`docs/presentacion.pdf`](docs/presentacion.pdf)
- Resumen de cifras para la presentación: [`artifacts/resumen_resultados.md`](artifacts/resumen_resultados.md)

## Instalación

Requiere Python 3.12 (desarrollado con 3.12.4). Todo corre en CPU.

**Windows (PowerShell o cmd).** La ruta del proyecto puede tener espacios, así que va entre comillas:

```bat
cd "C:\ruta\a\Lab04_MyST_Equipo1"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
cd "/ruta/a/Lab04_MyST_Equipo1"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducción

```bash
python main.py
```

Es el **único** punto de entrada. Con semillas fijas ejecuta, en orden: datos → EDA → análisis de
features → `check_env` → líneas base → malla de hiperparámetros (validación) → alternativas de diseño,
ablación y PPO (validación) → congelado de la configuración → prueba (una sola vez) → robustez →
métricas, figuras y bitácoras → `docs/reporte.pdf` y `docs/walkthrough.pdf` → lista de verificación.

- **Duración:** la corrida completa tardó entre **45 y 119 minutos** en un Intel i7-12650H (10 núcleos, 8 procesos), según la carga y el modo de energía de la máquina (la duración de la última corrida queda en `artifacts/run_info.json`).
  Son 260 entrenamientos de 100,000 pasos (4 folds × 5 semillas × 13 configuraciones) repartidos en
  procesos paralelos. Con menos núcleos tarda proporcionalmente más; `--procesos N` fija cuántos se usan.
- **Prueba de humo:** `python main.py --quick` (1 semilla, 3,000 pasos, unos 3 minutos). Sirve para
  verificar que todo corre; **los resultados finales salen de la corrida completa**.

## Pruebas

```bash
pytest
```

| Prueba | Qué verifica |
|---|---|
| `tests/test_check_env.py` | El entorno pasa `check_env` de SB3 sin ninguna advertencia (train, val y test). |
| `tests/test_causalidad.py` | La observación calculada con datos hasta `i` es idéntica a la calculada con la serie completa. |
| `tests/test_operacion_referencia.py` | Operaciones calculadas a mano (stop, take-profit, horizonte, barra ambigua, gap y `fin_periodo`): razón de salida, duración y P&L exactos. |
| `tests/test_identidad_contable.py` | Capital final = capital inicial + suma del P&L neto de la bitácora (también sobre las bitácoras exportadas); la descomposición de siempre largo (mercado + gestor + costos) suma su log-retorno. |
| `tests/test_metricas.py` | Sortino con desviación a la baja sobre todas las observaciones; las peores operaciones no se traslapan en el tiempo. |
| `tests/test_descuento_semi_markov.py` | El target de DQN y el GAE de PPO usan $\gamma^{\tau}$. |

## Datos

- `data/Binance_BTCUSDT_1h.csv`: archivo de Canvas (Lab 04). Debe estar en `data/` con ese nombre.
  La limpieza (banner, orden descendente, `Unix` mixto ms/µs, 506 marcas duplicadas, 1,114 horas
  faltantes) está en `code/data.py:cargar_datos` y su resumen en `artifacts/data_cleaning_summary.json`.
- `data/sp500_daily.csv`: precios diarios de `^GSPC`. Se descargan con `yfinance` la primera vez y se
  guardan en caché, así que las corridas siguientes no necesitan internet. **Se usan solo para el
  benchmark de indexar al S&P 500, nunca como variable del modelo** (el PDF prohíbe datos externos
  de precio como insumo).

## Estructura

```
main.py              punto de entrada único
code/data.py         carga, limpieza, features causales, normalización, análisis de train
code/env.py          entorno Gymnasium semi-Markov (gestor de posiciones)
code/reward.py       funciones de contribución (terminal y por paso)
code/train.py        buffers semi-Markov, DQN/PPO, malla, selección y corridas en paralelo
code/evaluate.py     ejecución de políticas, métricas, benchmarks, bitácoras, prueba y robustez
code/plots.py        EDA en PDF y figuras
docs/src/            fuentes de los PDF (generadas desde los CSV) y el convertidor Markdown→PDF
artifacts/           todos los artefactos exigidos (CSV, PNG, PDF, JSON)
tests/               pruebas con pytest
```

La carpeta `code/` choca de nombre con el módulo `code` de la biblioteca estándar. `main.py` y
`tests/conftest.py` agregan `code/` al inicio de `sys.path` y los módulos se importan por su nombre
(`import data`, `import env`, ...); nunca se hace `import code`.

Los modelos entrenados (`artifacts/models/`, unos 32 MB en total) sí se versionan para poder repetir la
evaluación en prueba sin reentrenar.

## Uso de asistencia de IA

Usamos asistentes de IA (Claude) en estas partes del proyecto:

- **Código (Claude Code en VS Code):** escribió el código a partir de un encargo que preparamos con los
  lineamientos del Lab 04: datos, entorno, buffers semi-Markov, entrenamiento, evaluación, figuras, pruebas
  y el generador de `docs/reporte.pdf` y `docs/walkthrough.pdf`.
- **Revisión y presentación (Claude en el chat):** nos ayudó a preparar ese encargo, revisó el proyecto
  contra los lineamientos, propuso ajustes (Sortino, registro de accesos a prueba, peores operaciones) y
  armó la presentación y el guion de la exposición.

Nosotros definimos las reglas del trabajo, revisamos los resultados, decidimos qué ajustes aplicar,
corregimos el guion y nos preparamos para explicar cualquier parte del código, como piden los
lineamientos.
