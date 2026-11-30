# Resumen de resultados (Lab 04, Equipo 1)

Generado por `docs/src/construir_docs.py` a partir de `artifacts/*.csv`. Corrida de 45.2 min.

**Convención de cifras de retorno.** *Retorno total* = retorno del periodo de prueba completo (un año en los folds 1 a 3;
enero a abril de 2026 en el fold 4). *Retorno anualizado* = ese retorno llevado a un año. DQN, PPO y el aleatorio: cada
fold es la media de 5 semillas. *Media de 4 folds* = promedio simple de los 4 folds (= media de las 20 corridas). Alfa =
diferencia de retornos anualizados. Nunca se compara un retorno total contra uno anualizado. Ejemplo de por qué difieren: el
fold 4 de DQN tiene retorno total -22.7% y anualizado -57.6%.

## Cifras clave

**Agregado en prueba (media de 4 folds):**

| Estrategia | Ret. total | Ret. anualizado | Sharpe | Max DD | Alfa vs BTC (anualiz.) | Alfa vs S&P (anualiz.) |
|---|---|---|---|---|---|---|
| DQN (principal) | -10.0% | -19.4% | -0.81 | -34.2% | -78.2% | -38.4% |
| PPO | -24.1% | -32.6% | -1.18 | -38.6% | -91.4% | -51.7% |
| Comprar y mantener BTC | +64.6% | +58.9% | 0.94 | -31.1% | +0.0% | +39.8% |
| S&P 500 | +16.7% | +19.1% | 1.31 | -11.7% | -39.8% | +0.0% |
| Aleatorio | -50.5% | -61.9% | -2.05 | -59.4% | -120.7% | -81.0% |
| Siempre largo | -56.0% | -67.5% | -2.27 | -63.1% | -126.3% | -86.5% |
| Siempre plano | +0.0% | +0.0% | 0.00 | +0.0% | -58.9% | -19.1% |

**Por fold (retorno total del periodo de prueba; DQN = media de 5 semillas):**

| Fold | Ret. total DQN | Sharpe DQN | Ret. total BTC | Ret. total S&P | Oper. |
|---|---|---|---|---|---|
| 1 | -8.8% | -0.25 | +155.0% | +23.5% | 205 |
| 2 | +28.6% | 0.94 | +120.8% | +23.6% | 195 |
| 3 | -37.2% | -1.76 | -6.6% | +15.7% | 168 |
| 4 | -22.7% | -2.15 | -10.6% | +3.9% | 80 |

**Dispersión entre semillas (Sharpe en prueba, DQN):** fold 1: -0.25 ± 0.67 [-0.89, 0.64]; fold 2: 0.94 ± 0.56 [0.53, 1.68]; fold 3: -1.76 ± 0.58 [-2.26, -0.89]; fold 4: -2.15 ± 0.95 [-3.24, -1.24].

**Ablación (Δ Sharpe validación, media de folds):** sin retornos -0.65, sin creencia -0.28, sin actividad -0.19, sin volatilidad -0.12, sin calendario +0.08.

**DQN vs PPO:** Sharpe val -0.38 vs -1.10; Sharpe prueba -0.81 vs -1.18; retorno total en prueba (media de 4 folds) -10.0% vs -24.1%.

**Robustez (retorno total en prueba, media de 4 folds × 5 semillas; base -10.0%):** tp_first con k = 3.5 -10.0% (+0.00 pp); retraso de 1 barra -15.0% (-5.0 pp; Sharpe -0.97 vs -0.81); costo ×2 -39.5% (-29.5 pp); costo ×2 + 5 pb -48.2% (-38.2 pp).

**Sensibilidad intrabarra posterior** (política congelada sin reentrenar; no se usa para decidir; retorno total en prueba, media de 4 folds × 5 semillas; figura `intrabar_sensitivity.png`):

| k (ATR) | Oper. ambiguas | Ret. total stop_first | Ret. total tp_first | Cambio | Sharpe stop → tp |
|---|---|---|---|---|---|
| 1 | 2.18% | -49.6% | -45.0% | +4.6 pp | -5.74 → -5.05 |
| 2 | 0.36% | -27.3% | -24.8% | +2.5 pp | -2.10 → -1.98 |
| 3.5 | 0.00% | -10.0% | -10.0% | +0.0 pp | -0.81 → -0.81 |

**Por qué siempre largo pierde si BTC sube** (prueba, retorno total por fold; `always_long_decomposition.csv`):

| Fold | Oper. | Comisiones (USDT) | Comis. / capital inicial | Ret. total con costos | Ret. total sin costos | Ret. total BTC | ln mercado | ln gestor | ln costos |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 531 | 105,251 | 105% | -46.3% | +102.8% | +155.0% | +0.94 | -0.23 | -1.33 |
| 2 | 532 | 79,829 | 80% | -67.2% | +24.2% | +120.8% | +0.79 | -0.57 | -1.33 |
| 3 | 488 | 73,163 | 73% | -73.9% | -11.5% | -6.6% | -0.07 | -0.05 | -1.22 |
| 4 | 144 | 26,895 | 27% | -36.4% | -8.8% | -10.6% | -0.11 | +0.02 | -0.36 |

Los tres log-efectos suman el log-retorno de siempre largo. Media de 4 folds: mercado +0.39, gestor -0.21, costos -1.06. La dirección del mercado estaba a favor; las comisiones de 424 operaciones por fold explican la pérdida.

**Correlación con BTC (horaria, agregada):** DQN 0.63.

## Respuestas cortas a las 7 preguntas

1. **Regímenes:** 11 regímenes con zig-zag de 50% en 2017-08 a 2024-12 (burbuja 2017, invierno 2018, rebote 2019, COVID, rally 2020-21, bajista 2022, ciclo 2023-24); volatilidad anual de 47% a 198%.
2. **Estado:** precio no estacionario (ADF p = 0.983), retornos sí; la dependencia está en $|r|$ (ACF 0.31 a 1 h); se rechazan niveles de precio/volumen.
3. **Contribución:** terminal (log-retorno neto al cierre). Por paso: Sharpe val -0.47 vs -0.38; subpondera pérdidas tardías.
4. **Folds:** Sharpe -0.25, 0.94, -1.76, -2.15; el más débil es el fold 4 (2026 (ene-abr)): retorno total del periodo de prueba DQN -22.7% vs BTC -10.6%.
5. **Benchmarks:** no. Retorno total (media de 4 folds) DQN -10.0% vs BTC +64.6% vs S&P +16.7%; alfa anualizado vs BTC -78.2% (0/4 folds), vs S&P -38.4% (1/4). Mide timing de un largo filtrado neto de costos. Siempre largo (-56.0%) pierde por 424 operaciones por fold en comisiones (log -1.06 vs mercado +0.39).
6. **Sensibilidad** (retorno total, media de 4 folds × 5 semillas): con k = 3.5, tp_first +0.00 pp (0.00% de operaciones ambiguas); en el análisis posterior con k = 1, +4.6 pp con 2.18% de operaciones ambiguas; retraso de 1 barra -5.0 pp; costos ×2 -29.5 pp: los costos dominan.
7. **Ablación / algoritmo:** más aporta retornos, menos calendario; PPO Sharpe prueba -1.18 vs DQN -0.81.

## Decisiones de diseño (elección / alternativa / razón)

- **Estado:** 20 variables estacionarias en 5 familias + Kalman con $P_t$ / niveles de precio y volumen / no estacionarios.
- **Decisión:** {plano, largo} sin cierre manual / con cortos (Sharpe val -0.98 vs -0.38) / spot sin margen y sin mejora clara.
- **Episodio:** ventanas aleatorias de 720 barras / un solo episodio con todo el train / 2-3 episodios por corrida, sin diversidad de regímenes.
- **Tenencia:** $H$ ∈ {12, 24} con $k$ = p75 de la excursión adversa (2.49 y 3.65 ATR), elegidos en validación / niveles fijos en % / la volatilidad cambia de régimen a régimen.
- **Contribución:** terminal / por paso / subpondera pérdidas tardías y no mejora en validación.

## Figuras generadas (artifacts/)

- `btcusdt_eda.pdf`: EDA del train del fold 4: limpieza, precio con regímenes, distribución, ACF/PACF, ADF/KPSS.
- `training_curves_fold_k.png`: Recompensa por episodio vs pasos (5 semillas), con fin de exploración y meseta.
- `validation_grid.png`: Sharpe de validación de las 4 configuraciones DQN por fold (media ± desv.).
- `equity_curves_test_fold_k.png`: Capital en prueba: DQN (semillas y media) vs BTC vs S&P 500.
- `max_drawdown_period.png`: Precio con entradas/salidas del agente durante su mayor drawdown en prueba.
- `robustness_results.png`: Retorno total en prueba por escenario de falla de producción y fold (media de 5 semillas).
- `intrabar_sensitivity.png`: Sensibilidad posterior stop_first vs tp_first con k = 1, 2 y 3.5 ATR: retorno total y operaciones afectadas.
- `ablation_results.png`: Cambio de Sharpe de validación al quitar cada familia de variables.
- `algo_comparison.png`: Sharpe en prueba DQN vs PPO por fold (media ± desv. semillas).
- `seed_dispersion.png`: Retorno total en prueba de cada semilla DQN por fold.

## Contradicciones y supuestos importantes

- El PDF declara 75,558 registros; el CSV tiene 75,588 filas y 75,082 barras únicas tras quitar 506 timestamps duplicados.
- El PDF prohíbe datos externos de precio, pero exige el benchmark del S&P 500: se descarga (`yfinance`, `^GSPC`) solo para el benchmark, en caché en `data/sp500_daily.csv`, y nunca entra al modelo.
- 43 barras de feb-2018 están desfasadas 28 min (se conservan con su marca); 4 barras tienen volumen cero.
- Supuestos: llenado al open de t+1; SL/TP al nivel exacto salvo gap (al open); `stop_first` en barras ambiguas; sin cortos; nocional 100% del capital; tasa libre de riesgo 0; posiciones que cruzan un hueco continúan con la siguiente barra.
- La escala Q del filtro de Kalman se fija con el train del fold 1, contenido en el train de todos los folds.
