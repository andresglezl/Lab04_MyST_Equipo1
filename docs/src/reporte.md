# Agente de RL para trading de BTCUSDT
## Laboratorio 04 · Microestructuras y Sistemas de Trading · ITESO

**Equipo 1:** Ernesto Andrés González Lomelí · Rogelio Adrián Arroyo Valencia
**Alcance:** completo · **Corrida:** `python main.py` (45.2 min, 260 entrenamientos,
configuración congelada el 2026-11-27)

## 1. Resumen ejecutivo

Formulamos la operación de BTCUSDT horario como un problema de decisión secuencial semi-Markov en el marco de
Powell: un gestor de posiciones que solo decide cuando está plano, abre una posición larga al open siguiente y la
cierra por horizonte, stop-loss o take-profit. El agente es DQN de Stable-Baselines3 con descuento $\gamma^{\tau}$;
PPO es el segundo algoritmo. Se entrenaron cuatro modelos (uno por fold walk-forward), cinco semillas cada uno.

**El agente no supera a comprar y mantener BTC y no supera a indexar al S&P 500 después de costos.** Retorno total del periodo de prueba, media de 4 folds: DQN -10.0% ± 28.3%, BTC +64.6% ± 85.7%, S&P 500 +16.7% ± 9.3%. En retorno anualizado (media de 4 folds): DQN -19.4%, BTC +58.9%, S&P 500 +19.1%; el alfa (diferencia de retornos anualizados, media de 4 folds) es -78.2% contra BTC y -38.4% contra el S&P 500.

**Convención de cifras de retorno (todo el reporte).** *Retorno total* = retorno del periodo de prueba completo (un año calendario en los folds 1 a 3; enero a abril de 2026 en el fold 4). *Retorno anualizado* = el mismo retorno llevado a un año. Cada fold de DQN, PPO y del agente aleatorio es la media de sus 5 semillas, y *media de 4 folds* es el promedio simple de los cuatro folds (equivale a la media de las 20 corridas fold × semilla). Las dos métricas no se comparan entre sí: el fold 4 dura 4 meses, así que su retorno total de -22.7% se anualiza a -57.6%, y por eso la media anualizada de DQN (-19.4%) es más negativa que la media del retorno total (-10.0%).

- **Consistencia entre folds:** retorno total positivo en 1 de 4 folds; alfa positivo contra BTC en
  0 de 4 y contra el S&P 500 en 1 de 4. Sharpe por fold:
  fold 1 = -0.25, fold 2 = 0.94, fold 3 = -1.76, fold 4 = -2.15.
- **Exposición:** el agente está en el mercado 41% del tiempo, con
  162 operaciones por fold en promedio y correlación horaria con BTC de 0.63.
- **Líneas base con costos** (retorno total, media de 4 folds): aleatorio -50.5%,
  siempre largo -56.0%: el simulador no regala dinero. Siempre largo pierde mientras
  BTC gana +64.6% porque paga comisiones en 424
  operaciones por fold (sección 5).
- **Distancia a producción** (retorno total, media de 4 folds; escenario base -10.0%):
  costo ×2 y 5 pb de deslizamiento, -48.2%; una barra de retraso en los
  datos, -15.0%; supuesto intrabarra contrario con el $k$ congelado,
  -10.0% (con $k$ = 1 ATR el supuesto sí importa: sección 8).

## 2. Datos y limpieza

Archivo de Canvas `Binance_BTCUSDT_1h.csv`, de 2017-08-17 04:00:00 a 2026-04-26 23:00:00. Ningún precio se interpoló ni se inventó.

| Concepto | Valor |
|---|---|
| Filas del CSV (sin banner) | 75,588 |
| `Unix` en ms / en µs (por eso se usa `Date` con `format='mixed'`) | 74,916 / 672 |
| Filas duplicadas / timestamps afectados (OHLCV idéntico, verificado) | 1,012 / 506 |
| Rango de los duplicados | 2025-02-12 01:00:00 a 2025-03-11 23:00:00 |
| **Barras únicas tras limpieza** | **75,082** |
| Registros que declara el PDF | 75,558 |
| Diferencia contra el PDF | -476 |
| Horas faltantes en la rejilla horaria / número de huecos | 1,114 / 376 |
| Huecos mayores a 24 h / hueco máximo | 12 / 146 h |
| Barras desfasadas 28 min (reinicio del exchange, feb-2018) | 43 |
| Barras con volumen cero (se conservan; se usa log(1+volumen)) | 4 |
| Barras con OHLC inconsistente o precios ≤ 0 | 0 |

**Diferencia contra el PDF.** El PDF declara 75,558 registros y quedan 75,082 barras únicas
(-476). El archivo trae 75,588 filas; ninguna de las dos cifras coincide con el
PDF, que probablemente se calculó sobre otra versión del archivo. Trabajamos con las barras únicas.

**Huecos.** Las variables se calculan sobre las barras existentes; `gap_horas` informa al agente cuántas horas
faltaron antes de la barra, y el filtro de Kalman aplica una predicción por cada hora faltante (su varianza crece).
Si una posición abierta cruza un hueco, la trayectoria continúa con la siguiente barra disponible y, si el open
siguiente salta el stop, se llena al open. Supuesto declarado: durante el hueco no hubo forma de operar.

**Supuesto de llenado.** Toda variable en $t$ usa solo información al cierre de la barra $t$; la decisión se ejecuta al
**open de $t+1$**. Los normalizadores (z-score) se ajustan solo con el entrenamiento de cada fold y se aplican sin
cambios a validación y prueba (`artifacts/normalizer_fold_k.json`).

## 3. Formulación como problema de decisión secuencial (Powell)

Las épocas de decisión $t_0 < t_1 < \dots$ son endógenas: el agente decide cuando está plano, y la siguiente
decisión llega cuando la posición se cierra. Escribimos $t = t_n$ y $\tau_n = t_{n+1} - t_n \geq 1$ (en barras).

**Variable de estado.** $S_t = (R_t, I_t, B_t)$.

- **Física (recursos)** $R_t = (q_t, p^{e}_t, a_t, K_t)$: posición $q_t \in \{0, +1\}$, precio de entrada $p^{e}_t$,
  barras en posición $a_t$ y capital $K_t$. En cada época de decisión el agente está plano, así que
  $R_t = (0, -, 0, K_t)$. Como el tamaño es proporcional al capital y la contribución es un log-retorno, $K_t$ no
  cambia la decisión óptima y no entra a la observación (sí al cálculo de la transición).
- **Información** $I_t$: lo observado del mercado al cierre de $t$: retornos logarítmicos a 1, 4, 12, 24 y 72 h;
  volatilidad realizada a 24 y 168 h, ATR(14)/precio y rango $\ln(H_t/L_t)$; z-scores de volumen y de número de
  operaciones (168 h); horas de hueco; hora del día y día de la semana (seno y coseno).
- **Creencia** $B_t$: estimaciones con su incertidumbre. Filtro de Kalman local-level sobre el retorno horario
  $r_t$:

$$\mu_t = \mu_{t-1} + w_t,\ \ w_t \sim \mathcal{N}(0, Q) \qquad r_t = \mu_t + v_t,\ \ v_t \sim \mathcal{N}(0, R_t)$$

$$P_{t|t-1} = P_{t-1} + Q\,(1+g_t), \qquad K_t = \frac{P_{t|t-1}}{P_{t|t-1} + R_t}, \qquad \hat{\mu}_t = \hat{\mu}_{t-1} + K_t\,(r_t - \hat{\mu}_{t-1}), \qquad P_t = (1-K_t)\,P_{t|t-1}$$

  con $R_t = \hat{\sigma}^2_{t-1}$ (varianza EWMA, $\lambda = 0.94$) y $g_t$ las horas faltantes. $B_t$ contiene
  $\hat{\mu}_t$, su desviación $\sqrt{P_t}$, el cociente $\hat{\mu}_t / \sqrt{P_t}$ y $\hat{\sigma}_t$. La escala
  $Q = 2\times 10^{-4}\cdot\mathrm{mediana}(r_t^2)$ (train del fold 1) da una vida media de unas 48 h.

**Variable de decisión.** $x_t \in \mathcal{X} = \{0: \mathrm{permanecer\ plano},\ 1: \mathrm{abrir\ largo}\}$. No hay
acción de cierre: la salida la decide el gestor. Acciones inválidas: con este diseño no existen (solo se decide
estando plano y abrir largo sin apalancamiento siempre es factible); si una política intentara abrir cuando el
periodo ya no tiene barra siguiente, el episodio ya terminó. Tamaño: nocional $N_t = K_t$ (100% del capital, sin
apalancamiento).

**Información exógena.** $W_{t+1} = (O_{t+1}, H_{t+1}, L_{t+1}, C_{t+1}, V_{t+1}, \#_{t+1})$, la barra siguiente. Con
una posición abierta, el entorno consume $W_{t+1}, \dots, W_{t+\tau}$ dentro de la misma transición.

**Función de transición** $S_{t+\tau} = S^{M}(S_t, x_t, W_{t+1}, \dots, W_{t+\tau})$:

- Si $x_t = 0$: $\tau = 1$, $K_{t+1} = K_t$.
- Si $x_t = 1$: entrada $p^e = O_{t+1}$, niveles $SL = p^e(1 - k\,\mathrm{ATR}_t)$ y $TP = p^e(1 + k\,\mathrm{ATR}_t)$.
  Para $j = t+1, \dots, t+H$, el cierre ocurre en la **primera** barra que cumple: (i) gap: $O_j \leq SL$ o
  $O_j \geq TP$ (desde la segunda barra) → sale a $O_j$; (ii) $L_j \leq SL$ y $H_j \geq TP$ (barra ambigua) → sale en $SL$
  (`stop_first`, supuesto conservador; `tp_first` en el experimento de sensibilidad); (iii) $L_j \leq SL$ → $SL$;
  (iv) $H_j \geq TP$ → $TP$; (v) $j = t+H$ → sale a $C_{t+H}$ (horizonte). Si el periodo termina antes, se cierra al
  último close (`fin_periodo`). $\tau = j - t$ y el capital se actualiza:

$$G = \frac{N_t}{p^e}\,(p^x - p^e), \qquad \kappa = c\,N_t + c\,\frac{N_t}{p^e}\,p^x, \qquad K_{t+\tau} = K_t + G - \kappa, \qquad c = 0.00125$$

  donde $G$ es el P&L bruto, $\kappa$ los costos (0.125% del nocional en la entrada y en la salida) y $p^x$ el precio de salida.

**Función de contribución** (terminal, pagada al cierre):

$$C(S_t, x_t, W_{t+1:t+\tau}) = 100\,\ln\frac{K_{t+\tau}}{K_t} \qquad (C = 0\ \mathrm{si}\ x_t = 0)$$

**Función objetivo** (semi-Markov, descuento por duración real):

$$\max_{\pi}\ \mathbb{E}\left[\sum_{n=0}^{\infty} \gamma^{t_n - t_0}\, C\left(S_{t_n}, X^{\pi}(S_{t_n}), W_{t_n+1:t_{n+1}}\right)\right], \qquad \gamma = 0.99$$

que en el entrenamiento se traduce en $y = C + \gamma^{\tau}\max_{x^{\prime}} Q(S_{t+\tau}, x^{\prime})$ (DQN) y en
$\delta_n = C_n + \gamma^{\tau_n} V(S_{t_{n+1}}) - V(S_{t_n})$ (GAE de PPO).

**Parámetros elegidos en validación** (por fold): fold 1: $H$ = 24 barras, $k$ = 3.5, lr = 0.0001, fold 2: $H$ = 24 barras, $k$ = 3.5, lr = 0.0001, fold 3: $H$ = 24 barras, $k$ = 3.5, lr = 0.0001, fold 4: $H$ = 24 barras, $k$ = 3.5, lr = 0.0005.

## 4. Decisiones de diseño

Cada decisión con la elección, la alternativa considerada y por qué se rechazó, con cifras propias.
Las comparaciones de validación son medias entre 4 folds × 5 semillas (`design_alternatives.csv`, `ablation_results.csv`).

### 4.1 Contenido del estado de información
- **Elección:** 20 variables estacionarias en 5 familias (retornos, volatilidad, actividad, calendario y creencia).
- **Evidencia (solo train):** el precio no es estacionario (ADF p = 0.983) y el retorno sí
  (ADF p = 0.0000), por eso solo entran retornos, cocientes y z-scores. Los retornos tienen poca
  autocorrelación lineal, pero $|r_t|$ sí: ACF de $|r|$ = 0.31 a 1 h y
  0.21 a 24 h (persistencia de volatilidad, ver ACF/PACF de $r^2$ en `btcusdt_eda.pdf`), lo
  que justifica la familia de volatilidad y la creencia sobre $\sigma_t$. Las variables con mayor información mutua
  con el retorno a 24 h (media de los 4 folds) son
  `vol_168h` (0.159), `kf_std` (0.142), `vol_24h` (0.101), `atr_14_rel` (0.093), `ewma_vol` (0.071); las correlaciones lineales
  son pequeñas (|Spearman| máximo 0.050), es decir, la relación es sobre todo no lineal.
- **Alternativa rechazada:** usar niveles (precio, medias móviles en USDT, volumen en crudo). No son estacionarios:
  un normalizador ajustado en 2017–2021 dejaría los precios de 2024–2026 fuera de rango (más de 5 desviaciones).
- **Ablación:** ver la pregunta 7 (sección 9).

### 4.2 Espacio de decisión
- **Elección:** {plano, abrir largo}, sin cierre manual y nocional = 100% del capital.
- **Alternativa:** agregar *abrir corto*. En validación (media de 4 folds × 5 semillas): Sharpe -0.98 y retorno total del año de validación
  -31.6% con cortos, contra -0.38 y
  -11.6% solo largo. Además, BTCUSDT spot no permite cortos sin margen (préstamo y
  su costo no están en los datos). Los cortos no mejoran en validación, así que nos quedamos solo con largos.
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
- **Alternativa rechazada:** un solo episodio con todo el train (24 barras de horizonte, pero
  ~38,000 a ~64,000 barras de train por fold). Con 100,000 pasos de entrenamiento serían solo 2 o 3 episodios por
  corrida: la curva de aprendizaje tendría 2 o 3 puntos y todas las corridas empezarían en agosto de 2017. Las
  ventanas aleatorias dan cientos de episodios por corrida que muestrean todos los regímenes del train.

### 4.4 Parámetros del periodo de tenencia ($H$, SL, TP)
- **Evidencia (train):** la mediana de la excursión adversa máxima en $H$ barras es 1.35 ATR a 12 h y
  1.94 ATR a 24 h; su percentil 75 es 2.49 y 3.65 ATR
  (`holding_analysis.csv`). Por eso $k$ = 2.5 para $H$ = 12 y $k$ = 3.5 para $H$ = 24: el stop solo salta en el 25% de
  trayectorias más adversas. La persistencia de $|r|$ decae de 0.31 a 0.19
  entre 1 y 48 h, y la información mutua de la deriva de Kalman con el retorno futuro crece de 0.016 (1 h)
  a 0.031 (24 h): una tendencia estimada con vida media de 48 h es más informativa a 12–24 h que a 1 h.
- **Elección:** $H$ y $k$ se eligen en validación junto con la tasa de aprendizaje. Sharpe medio en validación
  por tenencia: H12_k2.5 = -1.83, H24_k3.5 = -0.53. Elegida: H24_k3.5 en 4 fold(s).
- **Alternativa rechazada:** niveles fijos en porcentaje (p. ej. ±2%). La volatilidad horaria cambia más de un orden de
  magnitud entre regímenes (ver tabla de regímenes), así que un nivel fijo sería un stop casi seguro en 2018 y casi
  inalcanzable en 2023; en múltiplos de ATR la probabilidad de tocarlo es estable.

### 4.5 Función de contribución
- **Elección:** terminal, pagada al cierre, con los costos de entrada y salida dentro:

$$C^{\mathrm{term}} = 100\,\ln\frac{K_{t+\tau}}{K_t}$$

- **Alternativa:** por paso, con $V$ el valor de la cuenta marcado a mercado al cierre de cada barra:

$$C^{\mathrm{paso}} = 100\sum_{k=0}^{\tau-1}\gamma^{k}\,\ln\frac{V_{t+k+1}}{V_{t+k}}$$

- **Comparación:** sin descuento son idénticas (los log-retornos telescopan; hay una prueba de ello), así que la
  diferencia es dónde cae el crédito. En validación (media de 4 folds × 5 semillas): Sharpe -0.47 y retorno total del año de validación
  -14.8% por paso, contra -0.38 y
  -11.6% terminal; duración media 17.1 h contra
  17.3 h.
- **Por qué terminal:** en la formulación semi-Markov la decisión es la operación completa; el crédito debe ser su
  resultado neto. La versión por paso descuenta $\gamma^{k}$ las pérdidas que llegan tarde (con $\gamma = 0.99$, una
  pérdida en la barra 24 pesa 0.79 de una en la barra 1): favorece operaciones con stops lejanos y pérdidas tardías.
- **Modos de falla conocidos:** (a) el P&L bruto premia el apalancamiento: usamos log-retorno sobre capital y nocional
  fijo de 100%, sin apalancamiento; (b) el Sharpe de episodio no es markoviano: no lo usamos como recompensa, solo
  como criterio de selección en validación; (c) los log-retornos ignoran el drawdown: es una limitación real de
  nuestra contribución (ver sección 7); (d) no usamos coeficientes de moldeo, así que no hay penalizaciones que
  ajustar; la escala 100 es solo un cambio de unidades (puntos porcentuales).

## 5. Entrenamiento

**Procedimiento.** `check_env` sin advertencias en train, validación y prueba de los 4 folds (el pipeline se detiene si
hay alguna). Después, líneas base con costos; luego la malla, siempre con entrenamiento en el train del fold y
evaluación en su validación. Cuatro modelos separados, uno por fold. Cada corrida: 100,000 pasos (épocas de
decisión), red MLP 64×64, $\gamma = 0.99$; DQN con buffer de 50,000, exploración $\varepsilon$ lineal de 1 a 0.05 en el
primer 30%, red objetivo cada 1,000 pasos; PPO con 1,024 pasos por rollout, 10 épocas, $\lambda_{GAE} = 0.95$.

**Malla (validación).** Tasa de aprendizaje DQN ∈ {1e-4, 5e-4} × tenencia ∈ {$H$=12, $k$=2.5; $H$=24, $k$=3.5}; PPO con la
tenencia elegida y tasa ∈ {1e-4, 3e-4}. **Criterio declarado antes de correr:** max Sharpe medio en validación entre semillas (desempate: retorno total medio).
Resultados completos en `validation_results_fold_k.csv` (columna `elegida`).

<p class="figura"><img src="validation_grid.png" width="470"></p>

**Semillas y dispersión.** Cinco semillas (0–4) por configuración y fold. Sharpe de validación de la configuración
elegida (media ± desviación, rango):

| Fold | Sharpe val. | Rango entre semillas | Tenencia | lr |
|---|---|---|---|---|
| 1 | -1.49 ± 1.20 | [-3.05, 0.11] | H24_k3.5 | 0.0001 |
| 2 | -0.05 ± 0.34 | [-0.50, 0.31] | H24_k3.5 | 0.0001 |
| 3 | 0.90 ± 0.64 | [0.12, 1.83] | H24_k3.5 | 0.0001 |
| 4 | -0.88 ± 0.43 | [-1.32, -0.32] | H24_k3.5 | 0.0005 |

**Líneas base con costos** (retorno total de cada periodo, media de 4 folds; el aleatorio es además la media de 5
semillas por fold; `baselines.csv`):

| Periodo | Aleatorio | Siempre largo | Siempre plano |
|---|---|---|---|
| train | -99.6% | -99.3% | +0.0% |
| val | -63.8% | -69.3% | +0.0% |
| test | -50.5% | -56.0% | +0.0% |

El aleatorio pierde en todos los periodos y folds, como debe ocurrir con 0.25% de costo por operación redonda.

**Por qué siempre largo pierde si BTC sube** (prueba; `always_long_decomposition.csv`). Siempre largo no es comprar y
mantener: re-entra al terminar cada operación y paga comisiones cada vez.

| Fold | Oper. | Comisiones (USDT) | Comis. / capital inicial | Ret. total con costos | Ret. total sin costos | Ret. total BTC | ln mercado | ln gestor | ln costos |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 531 | 105,251 | 105% | -46.3% | +102.8% | +155.0% | +0.94 | -0.23 | -1.33 |
| 2 | 532 | 79,829 | 80% | -67.2% | +24.2% | +120.8% | +0.79 | -0.57 | -1.33 |
| 3 | 488 | 73,163 | 73% | -73.9% | -11.5% | -6.6% | -0.07 | -0.05 | -1.22 |
| 4 | 144 | 26,895 | 27% | -36.4% | -8.8% | -10.6% | -0.11 | +0.02 | -0.36 |

Retornos totales del periodo de prueba de cada fold (capital inicial 100,000 USDT). Las tres últimas columnas descomponen el
log-retorno de siempre largo, que suma exactamente: $\ln(1+R) = $ mercado + gestor + costos. *Mercado* es comprar y
mantener BTC; *gestor*, el efecto de salir por SL/TP/horizonte y volver a entrar al open siguiente (misma política con
costo 0); *costos*, la diferencia entre correrla con 0.125% por lado y sin costo. Siempre largo hace en promedio
424 operaciones por fold (duran en promedio 18 h y
re-entra de inmediato al cerrar cada una) y paga cada vez 0.25% de ida y vuelta: en
promedio 71,284 USDT de comisiones por fold, 71% del
capital inicial. Media de 4 folds, en log-retorno: mercado +0.39, gestor
-0.21, costos -1.06 (el valor teórico
$n \cdot 2\ln(1-0.00125)$ = -1.06 coincide). **La dirección del mercado estaba a favor; las
comisiones explican la pérdida:** sin costos, la misma política habría hecho +26.7% de retorno
total (media de 4 folds) contra +64.6% de comprar y mantener.

**Curvas de entrenamiento** (todas en `training_curves_fold_k.png`; fold 4, el más débil en prueba):

<p class="figura"><img src="training_curves_fold_4.png" width="470"></p>

La recompensa por episodio es muy ruidosa porque cada episodio es un mes distinto del train (meses alcistas y
bajistas): la dispersión entre episodios refleja cambios de régimen, no inestabilidad del algoritmo. La línea
vertical marca el fin de la exploración $\varepsilon$; la flecha, la meseta de la media entre semillas.

## 6. Resultados walk-forward (prueba)

Métricas por fold (`metrics_summary.csv`). *Ret. total* = retorno total del periodo de prueba del fold; DQN y PPO son la
media de 5 semillas; el alfa compara retornos anualizados:

| Fold (prueba) | Estrategia | Ret. total | Sharpe | Max DD | Oper. | Hit | Alfa vs BTC | Alfa vs S&P |
|---|---|---|---|---|---|---|---|---|
| 1 (2023) | DQN (principal) | -8.8% | -0.25 | -33.6% | 205 | 48% | -163.8% | -32.5% |
| 1 (2023) | PPO | -9.9% | -0.32 | -36.2% | 238 | 47% | -164.9% | -33.6% |
| 1 (2023) | Comprar y mantener BTC | +155.0% | 2.41 | -21.7% | 1 | 100% | +0.0% | +131.3% |
| 1 (2023) | S&P 500 | +23.5% | 1.69 | -10.3% | 1 | 100% | -131.3% | +0.0% |
| 2 (2024) | DQN (principal) | +28.6% | 0.94 | -28.1% | 195 | 53% | -91.7% | +4.9% |
| 2 (2024) | PPO | -15.0% | -0.26 | -36.2% | 255 | 51% | -135.3% | -38.6% |
| 2 (2024) | Comprar y mantener BTC | +120.8% | 1.77 | -32.3% | 1 | 100% | +0.0% | +96.6% |
| 2 (2024) | S&P 500 | +23.6% | 1.74 | -8.5% | 1 | 100% | -96.6% | +0.0% |
| 3 (2025) | DQN (principal) | -37.2% | -1.76 | -43.7% | 168 | 45% | -32.4% | -55.4% |
| 3 (2025) | PPO | -50.7% | -2.05 | -54.2% | 290 | 47% | -46.4% | -69.3% |
| 3 (2025) | Comprar y mantener BTC | -6.6% | 0.07 | -34.8% | 1 | 0% | +0.0% | -22.9% |
| 3 (2025) | S&P 500 | +15.7% | 0.87 | -18.9% | 1 | 100% | +22.9% | +0.0% |
| 4 (2026 (ene-abr)) | DQN (principal) | -22.7% | -2.15 | -31.4% | 80 | 45% | -24.8% | -70.8% |
| 4 (2026 (ene-abr)) | PPO | -20.7% | -2.09 | -27.9% | 69 | 45% | -19.2% | -65.2% |
| 4 (2026 (ene-abr)) | Comprar y mantener BTC | -10.6% | -0.50 | -35.6% | 1 | 0% | +0.0% | -46.0% |
| 4 (2026 (ene-abr)) | S&P 500 | +3.9% | 0.93 | -9.1% | 1 | 100% | +46.0% | +0.0% |

**Agregado entre los 4 folds (media ± desviación estándar entre folds de cada métrica).** *Ret. total* y *Ret. anual* son
dos métricas distintas (ver la convención de la sección 1); la diferencia entre ellas viene sobre todo del fold 4, de 4 meses:

| Estrategia | Ret. total | Ret. anual | Vol. anual | Sharpe | Sortino | Max DD | Calmar | Hit rate | Dur. prom. (h) | Rotación anual (x) | Alfa vs BTC | Alfa vs S&P |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN (principal) | -10.0% ± 28.3% | -19.4% ± 37.8% | 30.9% ± 6.2% | -0.81 ± 1.42 | -1.06 ± 1.94 | -34.2% ± 6.7% | -0.44 ± 1.27 | 48% ± 4% | 17.6 ± 1.2 | 408.7 ± 69.7 | -78.2% ± 64.4% | -38.4% ± 32.9% |
| PPO | -24.1% ± 18.3% | -32.6% ± 23.4% | 34.0% ± 4.8% | -1.18 ± 1.02 | -1.61 ± 1.40 | -38.6% ± 11.1% | -0.81 ± 0.77 | 47% ± 2% | 18.3 ± 1.4 | 501.3 ± 62.5 | -91.4% ± 69.6% | -51.7% ± 18.2% |
| Comprar y mantener BTC | +64.6% ± 85.7% | +58.9% ± 92.7% | 48.3% ± 4.8% | 0.94 ± 1.38 | 1.35 ± 1.98 | -31.1% ± 6.4% | 2.43 ± 3.74 | 50% ± 58% | 7271.8 ± 2992.5 | 2.9 ± 3.0 | +0.0% ± 0.0% | +39.8% ± 87.4% |
| S&P 500 | +16.7% ± 9.3% | +19.1% ± 5.4% | 14.8% ± 2.8% | 1.31 ± 0.47 | 1.95 ± 0.70 | -11.7% ± 4.9% | 1.84 ± 0.87 | 100% ± 0% | 7218.0 ± 3004.3 | 3.0 ± 2.3 | -39.8% ± 87.4% | +0.0% ± 0.0% |
| Aleatorio | -50.5% ± 18.3% | -61.9% ± 18.8% | 45.4% ± 6.2% | -2.05 ± 0.92 | -2.78 ± 1.22 | -59.4% ± 13.8% | -1.09 ± 0.49 | 46% ± 2% | 17.9 ± 1.0 | 931.4 ± 54.1 | -120.7% ± 75.4% | -81.0% ± 14.4% |
| Siempre largo | -56.0% ± 17.6% | -67.5% ± 15.1% | 47.1% ± 6.1% | -2.27 ± 0.77 | -3.06 ± 1.02 | -63.1% ± 15.2% | -1.14 ± 0.48 | 46% ± 1% | 17.6 ± 1.3 | 999.4 ± 72.6 | -126.3% ± 79.3% | -86.5% ± 11.1% |
| Siempre plano | +0.0% ± 0.0% | +0.0% ± 0.0% | 0.0% ± 0.0% | 0.00 ± 0.00 | 0.00 ± 0.00 | +0.0% ± 0.0% | 0.00 ± 0.00 | n/d ± n/d | n/d ± n/d | 0.0 ± 0.0 | -58.9% ± 92.7% | -19.1% ± 5.4% |

Convenciones: tasa libre de riesgo 0; BTC y estrategias anualizadas con $P$ = 8,760 h, S&P 500 con $P$ = 252 días.
Con $r_i$ los $n$ retornos simples de la curva de capital (horarios o diarios), Sharpe y Sortino son:

$$\mathrm{Sharpe} = \frac{\bar{r}\,P}{\sigma_r\sqrt{P}}, \qquad \mathrm{Sortino} = \frac{\bar{r}\,P}{\sigma_{-}\sqrt{P}}, \qquad \sigma_{-} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} \min(r_i,\,0)^2}$$

donde $\sigma_r$ es la desviación estándar de los retornos. La desviación a la baja $\sigma_{-}$ se calcula sobre **todas** las observaciones (los retornos positivos cuentan como 0,
no se descartan). Alfa = retorno anualizado de la estrategia menos el del benchmark; rotación = nocional operado (entrada + salida) / capital promedio,
anualizada. El S&P 500 se compara en curvas diarias alineadas por fecha.


<p class="figura"><img src="equity_curves_test_fold_1.png" width="400"></p>

<p class="figura"><img src="equity_curves_test_fold_2.png" width="400"></p>


<p class="figura"><img src="equity_curves_test_fold_3.png" width="400"></p>

<p class="figura"><img src="equity_curves_test_fold_4.png" width="400"></p>


**Variación entre folds.** El fold más fuerte es el 2 (2024, Sharpe
0.94) y el más débil el 4 (2026 (ene-abr), Sharpe -2.15);
la desviación del Sharpe entre folds es 1.42. En el fold 4, el retorno total de comprar y mantener BTC
en el periodo de prueba fue -10.6%. El agente gana en algunos folds y pierde en otros: no es un resultado consistente.
La validación no anticipa la prueba: el fold con mejor Sharpe de validación (fold 3, 0.90)
tuvo Sharpe -1.76 en prueba, y la correlación entre el Sharpe de validación y el de prueba de los
cuatro folds es -0.13. Lo que una política aprende en un año no se transfiere de forma estable al siguiente.

## 7. Análisis de operaciones

### 7.1 Las tres operaciones con mayor pérdida en prueba (todos los folds; `worst_trades.csv`)

| # | Fold | Sem. | Entrada | Precio ent. | Salida | Precio sal. | Razón | P&L neto | Ret. 24h | Vol. 24h | Kalman z | Volumen z | Corridas en el evento |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 2 | 2024-03-05 19:00 | 63,988 | 2024-03-05 19:00 | 59,504 | stop | -7.25% | -4.0% | 1.15% | 1.80 | 1.19 | 3 |
| 2 | 2 | 1 | 2024-08-05 04:00 | 53,891 | 2024-08-05 06:00 | 50,229 | stop | -7.04% | -12.0% | 1.19% | -1.94 | 1.54 | 3 |
| 3 | 4 | 1 | 2026-02-05 16:00 | 67,489 | 2026-02-05 20:00 | 63,305 | stop | -6.44% | -9.7% | 0.87% | -2.42 | 2.91 | 3 |

Selección: se recorren todas las operaciones de prueba (4 folds × 5 semillas) de la peor a la mejor y se toma una solo si
su intervalo entrada-salida no se traslapa con el de otra ya elegida; así, si varias semillas tomaron el mismo
evento de mercado, cuenta solo la peor. *Corridas en el evento* = corridas (fold, semilla)
con una operación perdedora traslapada con esa, incluida ella. Varias semillas perdieron en los mismos eventos: el del 5-mar-2024 afectó a 3 corridas (fold 2, semillas 1, 2 y 4); el del 5-ago-2024 afectó a 3 corridas (fold 2, semillas 1, 2 y 4); el del 5-feb-2026 afectó a 3 corridas (fold 4, semillas 1, 2 y 4). Son eventos de mercado, no errores de una semilla aislada.
Las variables de estado son las del cierre de la barra de decisión (en crudo; los z son respecto al train del fold).

**Operación 1.** El agente compró en un retroceso dentro de una tendencia alcista: retorno 24 h -4.0% (z = -1.0) pero deriva de Kalman positiva (z = +1.5). Leyó la caída como una pausa de la tendencia. Salió por stop en el nivel planeado, a 7.0% de la entrada (volatilidad 24 h de 1.15% por hora, z = +0.8): con nocional de 100% del capital, esa es exactamente la pérdida que el gestor aceptaba por diseño, más costos. No fue un error aislado de una semilla: el mismo evento (5-mar-2024) también hizo perder a 2 corridas más; aquí se cuenta solo la peor. Qué cambiar: en la gestión de riesgo, fijar el riesgo por operación (nocional tal que la distancia al stop cueste, por ejemplo, 1% del capital) en lugar de 100% del capital; en el estado, una tendencia de más largo plazo (semanal) para distinguir un retroceso de un cambio de régimen; en la contribución, penalizar la excursión adversa máxima de la operación y no solo su resultado.

**Operación 2.** El agente compró después de una caída fuerte: retorno 24 h -12.0% (z = -2.9) y deriva de Kalman negativa (z = -1.7). Apostó a un rebote (reversión a la media) y la caída continuó. El volumen era anormalmente alto (z = +1.5 contra su media de una semana): señal de un evento de liquidación en curso, no de un movimiento normal. Salió por stop en el nivel planeado, a 6.8% de la entrada (volatilidad 24 h de 1.19% por hora, z = +0.9): con nocional de 100% del capital, esa es exactamente la pérdida que el gestor aceptaba por diseño, más costos. No fue un error aislado de una semilla: el mismo evento (5-ago-2024) también hizo perder a 2 corridas más; aquí se cuenta solo la peor. Qué cambiar: en la gestión de riesgo, fijar el riesgo por operación (nocional tal que la distancia al stop cueste, por ejemplo, 1% del capital) en lugar de 100% del capital; en el estado, una variable de estrés de corto plazo (volumen extremo o rango de la última hora) para no comprar durante una liquidación; en la contribución, penalizar la excursión adversa máxima de la operación y no solo su resultado.

**Operación 3.** El agente compró después de una caída fuerte: retorno 24 h -9.7% (z = -2.6) y deriva de Kalman negativa (z = -2.2). Apostó a un rebote (reversión a la media) y la caída continuó. El volumen era anormalmente alto (z = +2.9 contra su media de una semana): señal de un evento de liquidación en curso, no de un movimiento normal. Salió por stop en el nivel planeado, a 6.2% de la entrada (volatilidad 24 h de 0.87% por hora, z = +0.4): con nocional de 100% del capital, esa es exactamente la pérdida que el gestor aceptaba por diseño, más costos. No fue un error aislado de una semilla: el mismo evento (5-feb-2026) también hizo perder a 2 corridas más; aquí se cuenta solo la peor. Qué cambiar: en la gestión de riesgo, fijar el riesgo por operación (nocional tal que la distancia al stop cueste, por ejemplo, 1% del capital) en lugar de 100% del capital; en el estado, una variable de estrés de corto plazo (volumen extremo o rango de la última hora) para no comprar durante una liquidación; en la contribución, penalizar la excursión adversa máxima de la operación y no solo su resultado.

### 7.2 Periodo de mayor drawdown en prueba

<p class="figura"><img src="max_drawdown_period.png" width="480"></p>

Corrida representativa del fold 3 (semilla 3, la de Sharpe de validación mediano). Del pico
(2025-01-20) al valle (2025-12-31) el capital de esa corrida cayó -46.2%; el retorno de BTC
(precio de cierre) entre esas mismas dos fechas fue -18.8%. En ese tramo el agente abrió 138 operaciones, 40
cerradas por stop, con P&L neto acumulado de -41,943 USDT sobre 100,000 iniciales.
El drawdown coincide con una caída de BTC: el agente siguió comprando dentro de la tendencia bajista y los stops realizaron las pérdidas.

### 7.3 Correlación con BTC (`correlation_btc.csv`)

| Fold | Correlación media (horaria) | Desv. entre semillas |
|---|---|---|
| 1 | 0.62 | 0.08 |
| 2 | 0.59 | 0.08 |
| 3 | 0.56 | 0.09 |
| 4 | 0.74 | 0.08 |
| agregado | 0.63 | 0.10 |

La correlación es alta: cuando el agente está en el mercado replica a BTC, así que su resultado es, en buena parte, una posición larga filtrada (largo solo una fracción del tiempo), no una fuente de retorno independiente.
Como solo puede estar largo o plano, la correlación nunca puede ser negativa: es un largo filtrado por construcción, sin apalancamiento.

## 8. Análisis de fallas de producción (sección 3.10)

Política congelada, re-ejecutada en prueba bajo cada escenario. Todas las cifras son la media de las 20 corridas (4 folds
× 5 semillas, igual a la media de 4 folds); *Ret. total* = retorno total del periodo de prueba, *Ret. anual* = retorno
anualizado (`robustness_results.csv`, columnas `analisis` y `agregacion`):

| Escenario | Ret. total | Ret. anual | Sharpe | Max DD | Oper./fold | Oper. ambiguas |
|---|---|---|---|---|---|---|
| Base (stop_first, costo 0.125%) | -10.0% | -19.4% | -0.81 | -34.2% | 162 | 0.00% |
| Intrabarra contrario (tp_first) | -10.0% | -19.4% | -0.81 | -34.2% | 162 | 0.00% |
| Datos con 1 barra de retraso | -15.0% | -24.0% | -0.97 | -34.6% | 161 | 0.10% |
| Costo ×2 (0.25% por lado) | -39.5% | -50.6% | -2.50 | -48.7% | 162 | 0.00% |
| Deslizamiento 5 pb por lado | -23.6% | -34.4% | -1.56 | -40.1% | 161 | 0.00% |
| Costo ×2 + 5 pb | -48.2% | -59.4% | -3.23 | -54.4% | 161 | 0.00% |

<p class="figura"><img src="robustness_results.png" width="460"></p>

**Resolución intrabarra con el $k$ congelado.** 0.00% de las operaciones de prueba salen en una
barra ambigua (por fold: fold 1 = 0.00%, fold 2 = 0.00%, fold 3 = 0.00%, fold 4 = 0.00%), así que con `tp_first` el retorno total (media de 4 folds) cambia +0.00 pp. La razón
es geométrica: con SL y TP a $k$ ATR de la entrada, una barra solo puede tocar ambos si su rango High-Low alcanza $2k$ ATR, y
con $k$ = 3.5 eso ocurre en 0.09% de las barras de prueba. Con una barra de retraso,
0.10% de las salidas son ambiguas.

**Sensibilidad intrabarra con stops más cercanos (análisis posterior).** Para medir cuánto podría importar el supuesto,
re-ejecutamos la política congelada, **sin reentrenar**, con SL y TP a $k$ ∈ {1, 2, 3.5} ATR y
cada regla. Es un análisis de sensibilidad posterior: no se usó para ninguna decisión y su acceso a la prueba quedó
registrado en `test_access_log.json`, como el resto de la sección 3.10. Media de 4 folds × 5 semillas; retornos totales del
periodo de prueba (`robustness_results.csv`, `analisis = sensibilidad_intrabarra_posterior`):

| k (ATR) | Barras con rango ≥ 2k ATR | Oper. ambiguas | Ret. total stop_first | Ret. total tp_first | Cambio | Sharpe | Max DD | Hit rate | Oper./fold |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.10% | 2.18% | -49.6% | -45.0% | +4.6 pp | -5.74 → -5.05 | -50.5% → -46.3% | 49.2% → 51.4% | 327 |
| 2 | 0.81% | 0.36% | -27.3% | -24.8% | +2.5 pp | -2.10 → -1.98 | -37.1% → -36.4% | 49.8% → 50.1% | 211 |
| 3.5 | 0.09% | 0.00% | -10.0% | -10.0% | +0.0 pp | -0.81 → -0.81 | -34.2% → -34.2% | 47.9% → 47.9% | 162 |

Cada operación ambigua cambia de una pérdida de $k$ ATR a una ganancia de $k$ ATR, así que el efecto crece con la
fracción de operaciones afectadas y con la distancia del stop. Con $k$ = 1 el supuesto mueve el retorno total
+4.6 pp; con el $k$ congelado,
+0.0 pp.
`stop_first` es el supuesto conservador: con todos los $k$, `tp_first` da un retorno total igual o mayor.

**¿A qué precio llena el simulador?** Al open de la barra siguiente (entrada y salida por horizonte al close), y
exactamente en el nivel de SL/TP salvo gap. Supone liquidez infinita a ese precio. En la realidad una orden a
mercado cruza el spread y, si el tamaño es grande, consume varios niveles del libro. Con 5 pb adicionales por lado el
retorno total (media de 4 folds) pasa de -10.0% a -23.6%,
y con costo doble a -39.5%.

**Latencia.** Una inferencia de 2 s no cambia el precio de llenado de forma material en barras de 1 h (el simulador
ya supone que se ejecuta al open siguiente, no al close observado); su costo real es parecido a unos pb de
deslizamiento, del orden del escenario de 5 pb. Una barra de retraso en los datos sí importa: la decisión usa
información de $t-1$ y llena en $t+1$; el retorno total (media de 4 folds) cambia -5.0 pp, de
-10.0% a -15.0%.

**Capacidad y saturación.** Participación del nocional en el volumen horario (Volume USDT) de la barra de entrada:

| Capital (USDT) | Mediana | Percentil 95 | Máximo | Oper. > 10% del volumen |
|---|---|---|---|---|
| 100,000 | 0.118% | 0.549% | 1.87% | 0.0% |
| 1,000,000 | 1.180% | 5.488% | 18.70% | 0.7% |
| 10,000,000 | 11.803% | 54.884% | 187.00% | 55.5% |
| 100,000,000 | 118.033% | 548.835% | 1870.01% | 99.4% |
| 500,000,000 | 590.167% | 2744.175% | 9350.05% | 100.0% |

Con 100,000 USDT el impacto es despreciable. Si 50 fondos de 10 M USDT operaran la misma señal (500 M USDT) cada
entrada consumiría una fracción grande del volumen de la hora y el precio se movería en su contra antes de llenar:
la ventaja, si existe, desaparece. Del otro lado están creadores de mercado (que cobran el spread y se cubren) y
participantes con otros horizontes; una señal con datos públicos de 1 h la ven todos, así que no hay razón para
que la contraparte opere sistemáticamente con pérdida.

**Cambio de régimen.** Con los modelos del fold 4 (entrenados hasta 2024) en años del train (cota optimista, porque
están dentro del entrenamiento; retorno total del año calendario, media de 5 semillas): 2018 (bajista) retorno
+6.5%, Sharpe 0.32; 2022 (bajista) retorno +21.1%,
Sharpe 0.60. Fuera de muestra, el fold 1 validó en 2022: Sharpe medio
-1.49. Las variables que más cambian de distribución
frente al train (estadístico KS, fold 4, media de 2018, 2022 y prueba; `regime_shift_features.csv`) son
`vol_168h` (0.21), `kf_mu` (0.19), `kf_z` (0.19), `kf_std` (0.16), `atr_14_rel` (0.15): las de nivel de volatilidad y actividad son las que más se
degradarían en un régimen nuevo, porque su normalización quedó anclada al train.

## 9. Respuestas a las preguntas de análisis

**Pregunta 1. Regímenes en el entrenamiento.** Zig-zag de 50% sobre cierres diarios del train del fold 4 (2017-08 a
2024-12, `regimes_train_fold4.csv`): 11 regímenes, 6 alcistas y 5 bajistas.

| Inicio | Fin | Tipo | Retorno | Vol. anual | Max DD |
|---|---|---|---|---|---|
| 2017-08-17 | 2017-12-16 | alcista | +343% | 130% | -41% |
| 2017-12-16 | 2018-02-05 | bajista | -61% | 198% | -66% |
| 2018-02-05 | 2018-03-04 | alcista | +40% | 136% | -27% |
| 2018-03-04 | 2018-12-15 | bajista | -72% | 76% | -73% |
| 2018-12-15 | 2019-06-26 | alcista | +304% | 63% | -19% |
| 2019-06-26 | 2020-03-12 | bajista | -60% | 76% | -66% |
| 2020-03-12 | 2021-04-13 | alcista | +703% | 86% | -48% |
| 2021-04-13 | 2021-07-20 | bajista | -51% | 98% | -55% |
| 2021-07-20 | 2021-11-08 | alcista | +119% | 66% | -23% |
| 2021-11-08 | 2022-11-21 | bajista | -76% | 66% | -77% |
| 2022-11-21 | 2024-12-31 | alcista | +475% | 47% | -32% |

Destacan: la burbuja de 2017 (volatilidad anual 130%), el invierno de 2018
(-72%), el rally de 2020–2021 y el mercado bajista de 2022
(drawdown -77%); el último régimen (2022-11 a 2024-12) es el de
menor volatilidad (47%).

**Pregunta 2. ¿Por qué ese estado de información?** Porque el precio no es estacionario (ADF p = 0.983) y
los retornos sí; porque la dependencia que existe está en la volatilidad (ACF de $|r|$ 0.31 a 1 h y
0.21 a 24 h) más que en el signo; y porque la información mutua con el retorno futuro es mayor
en `vol_168h`, `kf_std`, `vol_24h`. La creencia (Kalman con $P_t$) agrega la incertidumbre de la tendencia
estimada. Alternativa rechazada: niveles de precio y volumen sin transformar (no estacionarios).

**Pregunta 3. ¿Por paso o terminal?** Terminal. La versión por paso obtuvo Sharpe de validación
-0.47 contra -0.38. Al descontar dentro de la operación, la
contribución por paso subpondera las pérdidas tardías (el stop que llega en la barra 20 pesa 0.83), lo que empuja
hacia operaciones que aguantan pérdidas; y si se pagara sin descuento sería idéntica a la terminal.

**Pregunta 4. ¿Cómo varía el desempeño entre folds?** Sharpe en prueba: fold 1 (2023) = -0.25, fold 2 (2024) = 0.94, fold 3 (2025) = -1.76, fold 4 (2026 (ene-abr)) = -2.15
(desviación 1.42). El fold más débil es el 4 (2026 (ene-abr)). Retorno total del periodo de prueba:
comprar y mantener BTC -10.6%, agente -22.7% (media de 5 semillas) con 80 operaciones, en el mercado 54%
del tiempo y con drawdown máximo de -31.4%: un largo filtrado no puede ganar si el activo cae y sus entradas no
evitan las caídas. La política se eligió con la validación de 2025 (Sharpe -0.88, año en que el retorno total de BTC fue -6.6%);
como muestra la sección 6, el Sharpe de validación no predice el de prueba (correlación -0.13 entre folds).

**Pregunta 5. ¿Supera a los benchmarks después de costos?** No frente a BTC y no
frente al S&P 500. Retorno total del periodo de prueba (media de 4 folds): DQN -10.0%, BTC
+64.6%, S&P 500 +16.7%. Alfa (diferencia de retornos anualizados,
media de 4 folds): -78.2% contra BTC (positivo en 0 de 4 folds) y
-38.4% contra el S&P 500 (positivo en 1 de 4). Entonces el resultado mide, sobre todo, cuánto del movimiento de BTC captura un largo filtrado que paga 0.25% por operación: su exposición promedio es 41% del tiempo y su correlación con BTC 0.63. Es una medida de timing neto de costos, no evidencia de una ventaja explotable.

El mismo mecanismo explica la línea base *siempre largo* (retorno total -56.0%, media de 4
folds) frente a comprar y mantener (+64.6%): hace 424
operaciones por fold y paga en promedio 71,284 USDT de comisiones por fold
(71% del capital inicial). En log-retorno, media de 4 folds, la
dirección del mercado aporta +0.39, salir y re-entrar -0.21 y las
comisiones -1.06: la pérdida es de costos, no de dirección (tabla de la sección 5). El agente
DQN hace menos operaciones (162 por fold), pero cada una cuesta lo mismo.

**Pregunta 6. Sensibilidad intrabarra y a una barra de retraso.** Todas las cifras son retorno total del periodo de prueba,
media de 4 folds × 5 semillas. *Intrabarra, con la política congelada ($k$ = 3.5):* 0.00% de las
operaciones son ambiguas y `tp_first` cambia el retorno +0.00 pp (Sharpe -0.81 →
-0.81). *Sensibilidad posterior con stops más cercanos* (misma política, sin reentrenar; no se usó
para decidir nada): con $k$ = 1, 2.18% de operaciones ambiguas y el retorno pasa de -49.6% a -45.0% (+4.6 pp); con $k$ = 2, 0.36% de operaciones ambiguas y el retorno pasa de -27.3% a -24.8% (+2.5 pp); con $k$ = 3.5, 0.00% de operaciones ambiguas y el retorno pasa de -10.0% a -10.0% (+0.0 pp).
El supuesto importa solo cuando los niveles están cerca del precio; con el $k$ elegido en validación su efecto es nulo.
*Una barra de retraso:* el retorno cambia -5.0 pp (de -10.0% a
-15.0%; Sharpe -0.97). Los costos pesan más que ambos:
costo ×2 lleva el retorno a -39.5% (Sharpe -2.50).

<p class="figura"><img src="intrabar_sensitivity.png" width="480"></p>


**Pregunta 7. Ablación y segundo algoritmo.** Cambio de Sharpe de validación al quitar cada familia (media de folds;
negativo = la familia ayudaba):

| Familia quitada | Δ Sharpe | Sharpe val. sin ella | Oper. medias |
|---|---|---|---|
| retornos | -0.65 | -1.04 | 188 |
| creencia | -0.28 | -0.67 | 234 |
| actividad | -0.19 | -0.57 | 184 |
| volatilidad | -0.12 | -0.50 | 194 |
| calendario | +0.08 | -0.30 | 169 |

La familia que más aporta es **retornos**; la que menos, **calendario** (quitarla incluso mejora la validación, señal de que agrega ruido).
Con 5 semillas, diferencias menores a la dispersión entre semillas (desviación típica del Sharpe de validación
0.65) no son concluyentes.

<p class="figura"><img src="ablation_results.png" width="430"></p>

**DQN contra PPO** (`algo_comparison.csv`): Sharpe de validación -0.38 vs
-1.10; en prueba -0.81 vs -1.18, retorno
total del periodo de prueba (media de 4 folds) -10.0% vs -24.1%, con 162 vs
213 operaciones por fold. DQN, declarado principal antes de ver la prueba, también es mejor en prueba.

<p class="figura"><img src="algo_comparison.png" width="430"></p>


## 10. Advertencia de interpretación

**El simulador modela la política y supone que el resto del sistema es gratuito, instantáneo y perfecto:** llena todo
el tamaño al open o al nivel exacto, sin impacto, sin latencia, sin caídas del exchange, sin costo de custodia y con
datos limpios en tiempo real. Estimamos esa distancia con los experimentos de la sección 8: con costos de ejecución
más realistas (costo ×2 y 5 pb de deslizamiento) el retorno total del periodo de prueba (media de 4 folds) pasa de
-10.0% a -48.2%
(-38.2 pp); en retorno anualizado (misma
agregación) de -19.4% a -59.4%
(-40.0 pp). Una barra de retraso mueve el retorno total -5.0 pp, y a escala de 50 fondos la
participación en el volumen haría inválido el supuesto de llenado. Cualquier cifra de este reporte es una cota
optimista de lo que obtendría la política en producción.

## 11. Limitaciones y conclusiones

**Limitaciones.** (1) Solo largo y tamaño fijo de 100% del capital: no hay gestión de tamaño por riesgo. (2) La
contribución terminal ignora el drawdown dentro de la operación. (3) Cinco semillas y una malla de 4 configuraciones
por fold: la selección en validación tiene ruido del mismo orden que las diferencias entre configuraciones.
(4) Validación y prueba son años distintos con regímenes distintos; seleccionar en un año y probar en el siguiente
mide transferencia entre regímenes. (5) Los experimentos de régimen 2018/2022 son dentro de muestra. (6) Supuestos de
llenado optimistas (sección 10). (7) El PDF declara 75,558 registros y el archivo tiene 75,082 barras únicas.

**Conclusiones.**

1. El protocolo es válido: cuatro modelos separados, normalizadores por fold, selección solo en validación, y un
   simulador en el que el agente aleatorio pierde. La prueba se evaluó una sola vez con la configuración congelada; después
   solo se re-ejecutó esa misma política para medir fallas de producción. `test_access_log.json` registra
   3 accesos (evaluacion_prueba, fallas_produccion_3.10, sensibilidad_intrabarra_posterior), todos con el mismo SHA-256 de la
   configuración congelada.
2. El agente no supera a comprar y mantener BTC ni al S&P 500
   después de costos: retorno total del periodo de prueba (media de 4 folds) -10.0% contra
   +64.6% y +16.7%; alfa anualizado -78.2% y
   -38.4%; Sharpe medio -0.81 ± 1.42 entre folds.
3. Los costos son la variable dominante: duplicar el costo mueve el retorno total -29.5 pp,
   más que el supuesto intrabarra (+0.00 pp con el $k$ congelado) o el retraso de una barra (-5.0 pp), y explican por
   completo que siempre largo pierda mientras BTC sube. Con 0.25% por operación redonda, cualquier ventaja de timing
   horaria tiene que ser grande.
4. No hay evidencia de una ventaja explotable en producción; lo que el agente aprende es cuándo estar fuera de un
   activo con deriva positiva, y eso depende del régimen del año de prueba.
