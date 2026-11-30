"""Texto del recorrido del código (``docs/walkthrough.pdf``).

Las pocas cifras que aparecen (conteos de limpieza, número de corridas,
duración) se leen de los artefactos; el resto describe el código.
"""

from __future__ import annotations


def texto_walkthrough(ctx: dict) -> str:
    """Markdown completo del walkthrough."""
    r = ctx["limpieza"]
    return f"""# Recorrido del código: Lab 04 MyST, Equipo 1

Ernesto Andrés González Lomelí · Rogelio Adrián Arroyo Valencia

Este documento explica cómo está organizado el código, qué hace cada archivo y las decisiones de
implementación que no son evidentes al leerlo. Al final hay una tabla **requisito del PDF → archivo:función**
para ubicar rápido cualquier punto en el código.

## 1. Estructura y flujo de `main.py`

```
main.py                 punto de entrada único (etapas 1 a 9)
code/data.py            carga, limpieza, features causales, folds, normalizador, análisis de train
code/env.py             EntornoTrading (Gymnasium) y simular_operacion (gestor semi-Markov)
code/reward.py          contribución terminal y por paso
code/train.py           buffers semi-Markov, DQN/PPO, malla, selección, corridas en paralelo
code/evaluate.py        ejecución de políticas, métricas, benchmarks, prueba única, robustez
code/plots.py           EDA (PDF) y figuras PNG
docs/src/               construir_docs.py, reporte.py, walkthrough.py, md_a_pdf.py
tests/                  pruebas con pytest (6 archivos, ver README)
```

`python main.py` ejecuta estas etapas en orden; cada una imprime su avance con la hora:

| Etapa | Función en `main.py` | Qué produce |
|---|---|---|
| 1. Datos | `etapa_datos` | DataFrame limpio, features, `normalizer_fold_k.json`, `data_cleaning_summary.json` |
| 2. Análisis | `etapa_analisis` | `btcusdt_eda.pdf`, `feature_analysis_fold_k.csv`, `holding_analysis.csv`, regímenes |
| 3. check_env | `etapa_check_env` | Detiene el pipeline si hay cualquier advertencia |
| 4. Líneas base | `etapa_lineas_base` | Train/val; **se detiene si el aleatorio gana dinero** |
| 5. Validación | `etapa_validacion`, `tabla_ablacion`, `tabla_alternativas` | `validation_results_fold_k.csv`, `ablation_results.csv`, `design_alternatives.csv` |
| Congelado | `congelar` | `config_congelada.json` (única entrada de la etapa 6) |
| 6. Prueba | `etapa_prueba` | Bitácoras, `metrics_summary.csv`, curvas de capital, peores operaciones, correlación, `always_long_decomposition.csv` |
| 7. Robustez | `etapa_robustez` | `robustness_results.csv` (fallas 3.10 y sensibilidad intrabarra posterior), `intrabar_sensitivity.png`, `regime_shift_features.csv` |
| 8. Figuras y docs | `etapa_figuras`, `construir_docs.construir` | PNG, `reporte.pdf`, `walkthrough.pdf`, `resumen_resultados.md` |
| 9. Verificación | `lista_verificacion` | Lista de artefactos exigidos presentes |

`train.fijar_semillas(0)` fija `random`, `numpy` y `torch` al inicio; además cada corrida vuelve a fijar
su propia semilla (`entrenar_corrida`), así que el resultado no depende del orden en que los procesos
terminan.

## 2. Responsabilidad de cada archivo

### `code/data.py`
- `cargar_datos`: lee el CSV con `skiprows=1` (banner), usa `Date` con `format="mixed"` (la columna
  `Unix` mezcla {r['unix_13_digitos']:,} marcas en ms con {r['unix_16_digitos']:,} en µs), verifica que los
  {r['timestamps_duplicados']} timestamps duplicados tengan OHLCV idéntico antes de descartarlos, ordena ascendente y
  reporta huecos, barras desfasadas, volumen cero y consistencia OHLC. No interpola nada.
- `calcular_features`: 20 variables en 5 familias (`FAMILIAS`). Todas son causales: ventanas rodantes hacia
  atrás, EWMA con `adjust=False` y una recursión de Kalman hacia adelante.
- `filtro_kalman_deriva`: filtro local-level sobre el retorno horario. Es el estado de creencia: produce la
  deriva estimada $\\hat{{\\mu}}_t$ **y su varianza** $P_t$. $R_t$ es la varianza EWMA hasta $t-1$, por eso
  $P_t$ cambia con la volatilidad; en un hueco de $g$ horas se aplican $g$ predicciones extra y $P_t$ crece.
- `indices_fold`, `ajustar_normalizador`, `aplicar_normalizador`, `preparar_fold`: índices de cada periodo
  y un z-score por fold ajustado **solo** con el train, recortado a ±5 y guardado en JSON.
- `analisis_features`, `analisis_horizonte`, `pruebas_estacionariedad`, `identificar_regimenes`,
  `deriva_features`: evidencia empírica para las decisiones de diseño, siempre con datos de entrenamiento
  (la deriva compara el train contra periodos de régimen y de prueba, sin ajustar nada con ellos).

### `code/env.py`
- `simular_operacion`: función pura que recorre las barras de una posición hasta el primer evento de
  cierre. Es lo que verifica `test_operacion_referencia.py`.
- `EntornoTrading`: entorno Gymnasium. `step(0)` avanza una barra ($\\tau=1$, contribución 0);
  `step(1)` (o `2` con cortos) llama a `_operar`, que llena al open de $t+1$, simula, contabiliza y
  regresa la contribución y `info` con $\\tau$, razón de salida, precios y P&L.

### `code/reward.py`
`contribucion_terminal` (log-retorno neto al cierre, la principal) y `contribucion_por_paso` (log-retornos
por barra descontados $\\gamma^k$, la alternativa). Con $\\gamma=1$ son idénticas, y hay una prueba para eso.

### `code/train.py`
Buffers y algoritmos semi-Markov (sección 3), `entrenar_corrida` (una corrida: entrena, guarda curva y
metadatos), la malla (`TENENCIAS`, `TASAS`, `SEMILLAS`, `PASOS`, `CRITERIO`), `specs_*` (qué corridas hacer),
`correr_corridas` (las reparte en procesos) y `seleccionar` (criterio de selección en validación).

### `code/evaluate.py`
`ejecutar_politica` recorre un periodo completo con cualquier política (modelo, aleatoria o constante).
`metricas_*` calcula las métricas exigidas; `curva_comprar_mantener` y `curva_sp500`, los benchmarks.
`evaluar_prueba` es la **única** función que evalúa los modelos en prueba para reportar su desempeño.
`experimentos_robustez` (escenarios de la sección 3.10) y `sensibilidad_intrabarra` (stop_first vs tp_first con
$k$ = 1, 2 y el congelado) re-ejecutan esa misma política congelada solo para medir; `descomponer_siempre_largo`
separa el resultado de siempre largo en mercado, gestor y costos.

### `code/plots.py`
`generar_eda` (PDF de varias páginas con `PdfPages`), curvas de entrenamiento con anotaciones, curvas de
capital, la gráfica del mayor drawdown y una función genérica de barras agrupadas.

## 3. Decisiones de implementación no evidentes

### 3.1 La carpeta `code/` y el módulo `code` de Python
La biblioteca estándar tiene un módulo llamado `code`. Si se hiciera `import code.data`, Python podría
resolver `code` como el módulo estándar y fallar. Por eso **nunca se importa el paquete `code`**:
`main.py` y `tests/conftest.py` insertan la carpeta `code/` al inicio de `sys.path` y los módulos se
importan por su nombre (`import data`, `import env`, `import train`...), que no existen en la biblioteca
estándar. Los procesos trabajadores heredan ese `sys.path` porque `multiprocessing` (método *spawn* en
Windows) copia el `sys.path` del proceso padre.

### 3.2 Buffer semi-Markov
Cada transición guardada es (estado en la apertura, acción, recompensa al cierre, estado al cierre, $\\tau$).

**DQN.** `ReplayBufferSemiMarkov.add` guarda `info["tau"]` en `self.taus` en la misma posición que la
transición; `_get_samples` regresa las muestras de SB3 con `discounts` $=\\gamma^{{\\tau}}$. El `DQN.train` de
SB3 2.9 ya calcula su target como

$$y = r + (1-d)\\cdot \\mathrm{{discounts}}\\cdot \\max_{{a^{{\\prime}}}} Q_{{\\mathrm{{target}}}}(s^{{\\prime}},a^{{\\prime}})$$

(ese campo existe para el *n-step replay*), así que no hace falta reescribir el algoritmo: `DQNSemiMarkov`
solo conecta el buffer con el mismo $\\gamma$ del agente. Los episodios truncados (fin de la ventana de un
mes) no se tratan como terminales: SB3 usa `TimeLimit.truncated` para seguir haciendo *bootstrap*.

**PPO.** `RolloutBufferSemiMarkov.compute_returns_and_advantage` es el GAE de SB3 con $\\gamma$ cambiado por
$\\gamma^{{\\tau_t}}$ en cada paso:

$$\\delta_t = r_t + \\gamma^{{\\tau_t}} V(s_{{t+1}}) - V(s_t), \\qquad \\hat{{A}}_t = \\delta_t + \\gamma^{{\\tau_t}}\\lambda\\,\\hat{{A}}_{{t+1}}$$

El rollout de SB3 no pasa `info` al buffer, así que `CallbackTau` (que SB3 llama después de `env.step` y
antes de `rollout_buffer.add`) escribe $\\tau$ en `buffer.taus[buffer.pos]`. El mismo callback corrige el
*bootstrap* que SB3 agrega al truncar un episodio ($\\gamma V$) para que sea $\\gamma^{{\\tau}} V$.
`PPOSemiMarkov.learn` agrega el callback siempre, y el buffer falla con un `assert` si algún $\\tau$ no se
registró. `test_descuento_semi_markov.py` verifica ambos descuentos con números conocidos.

### 3.3 Resolución intrabarra y precios de llenado
Con solo OHLC no se sabe el orden dentro de la barra. `simular_operacion` aplica, por barra: (1) gap en el
open más allá de un nivel → llena al open (peor caso para el stop); (2) si High-Low toca SL y TP →
gana `intrabar` (`"stop_first"` por defecto, conservador); (3) si toca uno → llena exactamente en el nivel;
(4) al cumplir $H$ barras → sale al close (`horizon`); si el periodo de datos termina antes, sale al último close
(`fin_periodo`). Cada operación guarda `barra_ambigua` para cuantificar el
efecto, y la etapa de robustez repite la prueba con `"tp_first"`. Como con el $k$ congelado casi ninguna barra
toca ambos niveles, `evaluate.sensibilidad_intrabarra` repite ambas reglas con stops más cercanos ($k$ = 1, 2 y el
congelado) sobre la misma política, sin reentrenar (análisis posterior, solo mide), y `pct_barras_rango_ambiguo`
cuenta qué fracción de barras tiene rango para tocar SL y TP a la vez.

### 3.4 Huecos en los datos
Faltan {r['horas_faltantes']:,} horas en {r['numero_huecos']} huecos (el mayor de {r['hueco_maximo_horas']:.0f} h). No se interpolan
precios: las features se calculan sobre las barras existentes (una ventana de 24 barras puede abarcar más
de 24 horas), `gap_horas` informa al agente del hueco, el filtro de Kalman infla su incertidumbre, y una
posición abierta que cruza un hueco continúa con la siguiente barra disponible (si el siguiente open salta
el stop, se llena al open). $H$ se cuenta en barras.

### 3.5 Normalizadores congelados y causalidad
`ajustar_normalizador` usa solo las filas de entrenamiento del fold y `aplicar_normalizador` aplica esos
mismos parámetros a validación y prueba (no se usa `VecNormalize`). La única constante del cálculo de
features que se ajusta con datos es la escala de $Q$ del filtro de Kalman, que sale del train del fold 1
(2017-08 a 2021-12), contenido en el train de los cuatro folds. `test_causalidad.py` recalcula las
features con datos hasta $i$ para índices al azar (incluidos validación y prueba) y exige igualdad exacta.

### 3.6 Cómo se garantiza que la prueba se toca una sola vez
1. La malla, las alternativas, la ablación y PPO se evalúan con `ejecutar_politica(..., "val", ...)` dentro
   de `train.ejecutar_corrida`; `train.py` nunca usa el periodo `"test"`.
2. `main.congelar` escribe `config_congelada.json` con la configuración elegida y las rutas de los modelos, y reinicia
   `test_access_log.json` (lista vacía), así que la bitácora registra solo los accesos de esa corrida.
3. `evaluate.evaluar_prueba` solo lee ese JSON. Cada función que lee el periodo de prueba (`evaluar_prueba`,
   `experimentos_robustez` y `sensibilidad_intrabarra`) agrega una entrada a `test_access_log.json` con la fecha,
   la etapa, para qué se usó y el SHA-256 del JSON congelado: si los hashes coinciden, nada cambió entre accesos.
   No hay reentrenamiento ni selección después de este punto: robustez, peores operaciones, drawdown y la
   sensibilidad intrabarra posterior usan la misma política congelada y no alimentan ninguna decisión.

### 3.7 Paralelismo
Las {ctx['n_corridas']} corridas de entrenamiento son independientes, así que `correr_corridas` las reparte con
`ProcessPoolExecutor`. Cada proceso usa un hilo de PyTorch (`_iniciar_trabajador`) y recibe los datos una
sola vez. Como cada corrida fija su semilla al empezar, el resultado es el mismo con 1 o con 8 procesos.

### 3.8 Generación de los PDF
No hay LaTeX en la máquina de desarrollo. `docs/src/construir_docs.py` arma el Markdown del reporte con las
cifras leídas de `artifacts/*.csv` y `md_a_pdf.py` lo convierte a PDF: cada fórmula se rasteriza con el motor
`mathtext` de matplotlib y el HTML se compone con PyMuPDF. Las fuentes generadas quedan en
`docs/src/reporte.md` y `docs/src/walkthrough.md`.

## 4. Requisito del PDF → archivo:función

| Requisito (sección del PDF) | Dónde está |
|---|---|
| Carga y limpieza de datos (3.1) | `code/data.py:cargar_datos` |
| Variables causales (3.1) | `code/data.py:calcular_features`, `filtro_kalman_deriva` |
| Normalizador por fold solo con train (3.1) | `code/data.py:ajustar_normalizador`, `aplicar_normalizador`, `preparar_fold` |
| Estado: físico / información / creencia (3.2) | `code/env.py:EntornoTrading` (atributos `capital`, `t`) y `data.FAMILIAS` |
| Decisión y acciones inválidas (3.2) | `code/env.py:EntornoTrading.__init__` (`action_space`), `step` |
| Información exógena $W_{{t+1}}$ (3.2) | `code/env.py:simular_operacion` (barras OHLC siguientes) |
| Transición con lógica de cierre (3.2, 3.3) | `code/env.py:EntornoTrading.step`, `_operar`, `simular_operacion` |
| Resolución intrabarra `stop_first`/`tp_first` (3.3) | `code/env.py:simular_operacion` (parámetro `intrabar`) |
| Cuantificación del supuesto intrabarra (3.3) | `code/evaluate.py:sensibilidad_intrabarra`, `pct_barras_rango_ambiguo` |
| Buffer semi-Markov con $\\tau$ (3.3) | `code/train.py:ReplayBufferSemiMarkov`, `RolloutBufferSemiMarkov`, `CallbackTau` |
| Contribución con costos 0.125% (3.4) | `code/reward.py`, costos en `code/env.py:EntornoTrading._operar` |
| Definición de episodio (3.2) | `code/env.py:EntornoTrading.reset` (`largo_episodio`, `episodios_aleatorios`) |
| `check_env` antes de entrenar (3.5) | `main.py:etapa_check_env` |
| Líneas base aleatorio/largo/plano (3.5) | `code/evaluate.py:lineas_base`, `main.py:etapa_lineas_base` |
| Por qué siempre largo pierde (costos vs dirección) | `code/evaluate.py:descomponer_siempre_largo` |
| Varias semillas y dispersión (3.5) | `code/train.py:SEMILLAS`, `artifacts/test_results_by_seed.csv` |
| Malla y criterio de selección (3.5) | `code/train.py:specs_malla`, `CRITERIO`, `seleccionar` |
| Walk-forward de 4 folds, un modelo por fold (3.6) | `code/data.py:FOLDS`, `indices_fold`; `train.spec_corrida` (campo `fold`) |
| Prueba tocada una vez (3.6) | `main.py:congelar`, `code/evaluate.py:evaluar_prueba`, `registrar_acceso_prueba` |
| Benchmarks BTC y S&P 500 (3.7) | `code/evaluate.py:curva_comprar_mantener`, `cargar_sp500`, `curva_sp500` |
| Métricas exigidas (3.7) | `code/evaluate.py:metricas_curva`, `metricas_estrategia`, `tabla_metricas` |
| EDA y regímenes (3.8, P1) | `code/plots.py:generar_eda`, `code/data.py:identificar_regimenes` |
| Feature analysis por fold (3.8, P2) | `code/data.py:analisis_features` |
| Curvas de entrenamiento (3.8) | `code/plots.py:curvas_entrenamiento` |
| Bitácora de operaciones (3.8) | `code/env.py:_operar` (registro), `code/evaluate.py:bitacora_con_estado` |
| Peores operaciones, drawdown, correlación (3.9) | `code/evaluate.py:peores_operaciones`, `periodo_mayor_drawdown`, `correlacion_con_btc` |
| Fallas de producción (3.10) | `code/evaluate.py:ESCENARIOS`, `experimentos_robustez`, `participacion_volumen` |
| Cambio de régimen (3.10) | `code/evaluate.py:experimentos_robustez` (2018/2022), `code/data.py:deriva_features` |
| Ablación por familia (P7) | `code/train.py:specs_con_elegida`, `main.py:tabla_ablacion` |
| Segundo algoritmo (P7) | `code/train.py:PPOSemiMarkov`, `main.py:etapa_prueba` (`algo_comparison.csv`) |
| Pruebas obligatorias (3.11) | `tests/test_check_env.py`, `test_causalidad.py`, `test_operacion_referencia.py`, `test_identidad_contable.py` |
| Metadatos y versiones por corrida (2.2) | `code/train.py:entrenar_corrida`, `versiones`, `guardar_metadatos` |
"""
