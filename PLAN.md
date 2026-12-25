# PLAN.md — Neuroevolución para trading de USD/JPY

> **Fuente única de verdad del proyecto.** Si algo en el código o en una conversación contradice este archivo, este archivo gana hasta que se actualice explícitamente (ver §11 Registro de decisiones).

- **Versión:** 1.18 (protocolo de la validación en TradingView)
- **Fecha:** 2026-12-25
- **Autor:** Marlon (con Claude como tutor y par de programación)

---

## 1. Objetivo

Evolucionar con un algoritmo genético (sin backpropagation) una red neuronal pequeña que **decida acciones de trading** (largo / corto / fuera) sobre USD/JPY en velas de 15–30 minutos, y averiguar con rigor si obtiene **ganancia neta después de costos en datos que nunca vio**.

Es un proyecto de aprendizaje y portafolio. El éxito se mide por la **calidad del método** (validación honesta, comparación con referencias, reproducibilidad). Un resultado negativo bien documentado ("la red pequeña no supera a las referencias") es un resultado válido.

### Pregunta de investigación

> ¿Puede un MLP pequeño (~250 pesos), evolucionado por neuroevolución y ejecutable dentro de Pine Script, generar ganancia neta fuera de muestra en USD/JPY M15/M30, superando a buy & hold, a un cruce de medias móviles y a redes con pesos aleatorios?

---

## 2. Reglas no negociables

1. **Nunca dinero real.** Solo datos históricos, Strategy Tester de TradingView y cuentas demo.
2. **Cero fuga de información futura (look-ahead).** La red decide con la vela *cerrada* `t` y la orden se ejecuta en la apertura de `t+1`.
3. **Costos siempre incluidos** (spread, deslizamiento y, más adelante, swap). Un resultado sin costos no cuenta.
4. **El conjunto de test está sellado** hasta la Fase 5.4. Se usa **una sola vez**.
5. **Todo experimento es reproducible:** semilla fija, configuración guardada, resultado registrado en `experiments/`.
6. **Credenciales fuera del repositorio** (`.env` en `.gitignore`).
7. **Toda feature debe poder recalcularse idéntica en Pine Script.** Si no se puede portar, no se usa en la Ruta A.

---

## 3. Decisiones tomadas

| Tema | Decisión | Nota |
|---|---|---|
| Ruta | **A primero, luego B** | A: red exportada a Pine Script. B: bot en Python contra API demo de un bróker |
| Mercado | **Forex USD/JPY** | |
| Temporalidad | **M30 principal, M15 como variante** | Se agrega **H1 como experimento de control** (§8) |
| Datos históricos | **Dukascopy** vía `dukascopy-python` | Gratis, con velas BID y ASK → spread real |
| Motor de la red | **NumPy puro** (solo forward pass) | Facilita la paridad con Pine Script |
| Validación | Walk-forward + validación + test sellado + forward test en vivo | |

---

## 4. Arquitectura

```
                 ┌─────────────── Python (entrenamiento) ───────────────┐
Dukascopy ──►  data.py ──► features.py ──► backtest.py ◄── network.py
(BID/ASK)       limpieza    entradas       simulador con     MLP NumPy
                                            costos              ▲
                                               │                │
                                           fitness.py ──► ga.py (población,
                                                              selección, mutación)
                                               │
                                          evaluate.py (walk-forward, referencias,
                                                       significancia)
                                               │
                                          export_pine.py ──► pine/neuroevo_usdjpy.pine
                 └──────────────────────────────────────────────────────┘
                                               │
              TradingView: Strategy Tester (histórico) + forward test en tiempo real (Ruta A)
                                               │
              Python + API demo del bróker: ejecución automática (Ruta B)
```

**Qué hace TradingView y qué no:** no tiene API pública para datos ni para órdenes, así que **no es el entorno de entrenamiento**. Se usa para (a) validar la estrategia exportada en el Strategy Tester con su propio feed de datos y (b) hacer forward test en tiempo real viendo la estrategia operar vela a vela.

---

## 5. Datos y particiones

- **Fuente:** Dukascopy, USD/JPY, velas **M15**, **BID y ASK** por separado. M30 y H1 se construyen agrupando M15 (v1.3).
- **Rango:** 2015-01-01 → 2026-11-30.
- **Hora de la vela:** marca su inicio. La vela M30 de las 10:00 se conoce completa a las 10:30.
- **Limpieza:** se quitan las velas registradas con el mercado cerrado (viernes 17:00 → domingo 17:00 NY). Los huecos **no se rellenan**: repetir el último precio hundiría el ATR. Una M30 o H1 incompleta se construye con las M15 que existan. Todo en UTC.
- **Precio de ejecución:** compra al ASK, venta al BID (el spread sale de los datos, no se inventa).

| Partición | Periodo | Uso |
|---|---|---|
| Desarrollo | 2015-01 → 2022-12 | Entrenamiento con walk-forward (varias ventanas) |
| Validación | 2023-01 → 2024-12 | Elegir modelos e hiperparámetros |
| **Test sellado** | 2025-01 → 2026-11 | Una sola evaluación final (Fase 5.4) |
| Forward test | Desde el despliegue en TradingView | Fuera de muestra real |

**Manejo del test sellado (v1.2):** el periodo 2025-01 → 2026-11 se descarga junto con el resto, pero se guarda aparte desde la descarga (`data/raw/sealed/` y `data/processed/sealed/`). Antes de la Fase 5.4 solo se le aplican controles automáticos de integridad (duplicados, ASK ≥ BID, huecos), que responden "pasa / no pasa" sin mostrar precios ni estadísticas. La exploración y el perfil de spread usan únicamente datos de desarrollo.

> USD/JPY tuvo una tendencia alcista muy fuerte entre 2021 y 2024. Buy & hold va a verse muy bien en ese periodo: por eso es una referencia obligatoria.

---

## 6. Diseño inicial (ajustable con experimentos)

### 6.1 Entradas de la red (16, todas normalizadas) (v1.6)

| # | Entrada | Factor | Por qué |
|---|---|---|---|
| 1–8 | Cambio de precio de cada una de las últimas 8 velas ÷ ATR(14) actual | × 1.5 | Movimiento reciente, independiente del nivel de precio |
| 9 | (Cierre − EMA20) ÷ ATR | ÷ 1.5 | Posición respecto a la tendencia corta |
| 10 | (Cierre − EMA50) ÷ ATR | ÷ 2.5 | Posición respecto a la tendencia media |
| 11 | ATR(14) ÷ ATR(100) − 1 | × 5 | Régimen de volatilidad |
| 12 | RSI(14) escalado a [−1, 1] | × 4 | Momento |
| 13–14 | sin / cos de la hora de Nueva York al cierre de la vela | – | Sesiones (Tokio, Londres, Nueva York) |
| 15 | Posición actual (−1, 0, 1) | – | La red sabe si ya está dentro |
| 16 | PnL no realizado ÷ ATR | ÷ 3 (inicial) | Contexto para salir |

- **Factores:** fijos, medidos en desarrollo (M30) para que todas las entradas varíen parecido (σ ≈ 1), porque el AG muta todos los pesos con el mismo σ. Son los mismos en M15 y H1.
- **Límite:** cada entrada se recorta a ±5.
- **Precio:** el medio entre BID y ASK. La Fase 6 confirma qué precio dibuja TradingView.
- **Calentamiento:** las primeras 700 velas no tienen entradas válidas. En validación se usa el final de desarrollo como historia.

Analogía con el Hill Climb: allá las 14 entradas describían el terreno que venía; aquí describen el "terreno" de precios que acaba de pasar.

### 6.2 Red (v1.13)

- MLP 16 → 12 (tanh) → 3 (argmax: largo / fuera / corto).
- 243 parámetros (16·12 + 12 + 12·3 + 3). El número de neuronas ocultas se configura con `n_hidden`; el ciclo 3 probó 4 (83 parámetros).
- **Evaluación (v1.2):** en cada vela se evalúa toda la población a la vez con `np.einsum`, pero las velas se recorren **una por una, en orden**. Las entradas 15 y 16 (posición y PnL no realizado) dependen de las decisiones anteriores de cada red, así que no se pueden calcular todas las velas de golpe. Las entradas 1–14 dependen solo del precio y la hora, y sí se precalculan una sola vez para toda la serie.

### 6.3 Algoritmo genético (punto de partida) (v1.8)

- Población 150; elitismo top-5; selección por torneo (k=3).
- Mutación gaussiana por peso, con σ de 0.1 a 0.02 bajando un porcentaje fijo por generación. Pesos iniciales con σ = 0.3.
- La élite se vuelve a calificar en cada generación, con las ventanas nuevas.
- Cruce uniforme opcional, apagado por defecto (experimento).
- 300 generaciones como base.
- **Ventanas aleatorias por generación:** cada generación evalúa a todos en las mismas K=4 ventanas de 3 meses, elegidas al azar dentro del periodo de desarrollo (equivale a la semilla de terreno por generación del Hill Climb). Así se evoluciona robustez y no memoria de una sola serie.

### 6.4 Fitness (v1.7)

```
F = media_k(R_neto_k) − κ · desv_k(R_neto_k) − λ · media_k(MaxDD_k) − P · media_k(max(0, 1 − operaciones_k / N_min))
```

- `R_neto`: retorno neto después de costos en la ventana k. Desde el ciclo 2 incluye el swap (v1.12).
- κ = 0.2, λ = 0.1, N_min = 20 operaciones por ventana, P = 10 %. No operar nada da F = −10 %.
- Con estos valores, F es positiva a partir de un Sharpe cercano a 0.5, el que pide la Puerta 1. Lectura: F muy negativo = opera demasiado; F ≈ 0 = solo aprendió a quedarse quieta; F > 0 = ganó lo suficiente para justificar el riesgo.
- Las K = 4 ventanas de una generación no se solapan.
- Se reporta además: Sharpe anualizado, profit factor, % de aciertos, número de operaciones y exposición.

### 6.5 Modelo de costos

- Spread: real (ASK − BID) de los datos.
- Deslizamiento: 0.2 pips por lado (configurable).
- Comisión: 0 (bróker con spread), configurable.
- Swap nocturno (v1.11): a las 17:00 NY, quien esté largo recibe (tasa de EE. UU. − tasa de Japón − 1 %) / 365 del capital por noche, y quien esté corto recibe (−diferencia − 1 %) / 365. El miércoles cuenta 3 noches. Tasas de FRED; el 1 % es la comisión anual del bróker. No es una entrada de la red. En la separación entre marea y habilidad, los intereses cuentan como marea.

### 6.6 Reglas de horario y spread (v1.5)

El spread se amplía mucho en el rollover diario (17:00 de Nueva York), en la apertura del domingo y en noticias fuertes. Estas reglas son **externas a la red**: la red decide y las reglas filtran la ejecución. Pine Script no tiene historial confiable de BID/ASK, así que el spread no puede ser una entrada de la red sin romper la paridad.

Todas las horas se calculan en `America/New_York`, para que el horario de verano se ajuste solo. En Colombia el rollover cae a las 16:00 (verano de EE. UU.) o a las 17:00 (invierno).

| # | Regla | Detalle | Python | Pine | Bot |
|---|---|---|---|---|---|
| R1 | **Ventana bloqueada** | Sin entradas nuevas de 16:45 a 18:15 NY todos los días, incluida la apertura del domingo (17:00 NY). Se puede entrar de nuevo desde las 18:15; en M30, la primera apertura permitida es la de las 18:30. Las salidas sí se permiten. | ✅ | ✅ | ✅ |
| R2 | **Filtro de spread: cancelar y reevaluar** | Si el spread en el momento de entrar supera `k × spread normal`, con k = 4 (3 hasta el ciclo 1), la entrada **se cancela**. En la vela siguiente la red vuelve a decidir con datos nuevos: no es una entrada tardía automática. El *spread normal* es la mediana de las M15 de esa misma hora y día de la semana en las **12 semanas anteriores**, sin incluir el día actual. Con menos de 6 de esos días disponibles, R2 no actúa. Solo aplica a entradas; las salidas siempre se ejecutan. | ✅ (spread en la apertura de t+1 = ASK − BID) | ❌ (no hay BID/ASK; se modela con deslizamiento) | ✅ (precio actual del bróker) |
| R3 | **Cierre antes del fin de semana** | Cerrar toda posición en la última vela que cierra antes de las 16:30 NY del viernes: se sale a las 16:00 en M30 y H1, y a las 16:15 en M15. Desde ahí no se permite entrar hasta que cierre el mercado. No detecta los cierres anticipados por festivos. | ✅ | ✅ | ✅ |
| R4 | **Mismas reglas en todas partes** | Los parámetros de R1–R3 viven en un solo archivo (`configs/session_rules.yaml`), y `export_pine.py` los copia al script de Pine. | ✅ | ✅ | ✅ |
| R5 | **Umbrales medidos, no supuestos** | La mediana y el percentil 95 por hora y día de la semana se miden con datos de **desarrollo** (2015–2022) en la Fase 1 y se guardan en `data/processed/spread_profile.parquet`. Ese perfil es descriptivo; R2 usa la mediana móvil, que en cada momento solo mira el pasado. | ✅ | — | ✅ |

**Experimento A/B de R2 (Fase 5.3):** mismo modelo y mismas semillas, con y sin R2, ambos con costos reales. Se conserva R2 solo si mejora el resultado neto o reduce el drawdown sin empeorar el retorno de forma significativa. Se evalúa además k ∈ {2, 3, 4}. El resultado se anota en §11.

**Resultado (v1.10, EXP-006):** R2 se queda y su límite pasa a k = 4 desde los entrenamientos del ciclo 2. Los experimentos EXP-000 a 008 usan k = 3: para repetirlos hay que volver al commit `de48765`.

---

## 7. Fases

Cada fase tiene: **conceptos a aprender → entregables → criterio de terminado.** Se avanza un módulo a la vez.

### Fase 0 — Entorno y repositorio
- **Conceptos:** entornos virtuales, estructura de paquetes en Python, git, pytest.
- **Entregables:** repo con la estructura de `CLAUDE.md`, `pyproject.toml` o `requirements.txt`, `.gitignore`, `.env.example`.
- **Terminado cuando:** `pytest` corre (aunque sea con un test vacío) y el primer commit está hecho.

### Fase 1 — Datos
- **Conceptos:** OHLC, BID/ASK, pips, spread, zonas horarias, huecos de fin de semana, formato Parquet.
- **Entregables:** `scripts/download_data.py`, `src/neuroevo/data.py`, datos en `data/processed/`, con el test sellado en un archivo aparte (§5). Notebook de exploración, solo con datos de desarrollo: distribución de retornos (colas pesadas), volatilidad por hora del día, autocorrelación.
- **Perfil de spread (R5), solo con datos de desarrollo:** mapa de calor del spread mediano y del percentil 95 por hora NY × día de la semana; zoom al rollover y a la apertura del domingo. Se guarda `spread_profile.parquet`.
- **Terminado cuando:** hay datos limpios M15 y M30 2015–2026 con tests que verifican que no hay velas duplicadas, que ASK ≥ BID y que los huecos son solo los esperados; y existe el perfil de spread.

### Fase 2 — Backtester y referencias
- **Conceptos:** simulación vela a vela, look-ahead bias, ejecución en t+1, equity curve, drawdown, Sharpe.
- **Entregables:** `backtest.py` con costos y reglas R1–R3 (§6.6), cada una activable o desactivable desde `configs/session_rules.yaml`; referencias: buy & hold, cruce de EMAs, agente aleatorio.
- **Terminado cuando:** tests a mano (una serie de 10 velas con resultado calculado en papel) pasan, hay un test por cada regla R1–R3, y las tres referencias tienen sus métricas en validación.

### Fase 3 — Features y red
- **Conceptos:** normalización, por qué ATR, codificación cíclica de la hora, forward pass vectorizado.
- **Entregables:** `features.py`, `network.py` (forward pass de una red y de una población completa en lote).
- **Terminado cuando:** las features no usan datos futuros (test que lo verifica) y el forward pass en lote coincide con el individual.

### Fase 4 — Algoritmo genético
- **Conceptos:** presión de selección, elitismo, torneo, mutación y su escala, cruce, diversidad, convergencia prematura.
- **Entregables:** `ga.py`, `fitness.py`, `scripts/train.py` con configuración en YAML, gráficas de fitness por generación.
- **Terminado cuando:** el AG mejora la fitness en desarrollo de forma reproducible con semilla fija.

### Fase 5 — Evaluación honesta
- 5.1 **Walk-forward** sobre desarrollo: entrenar en ventana i, evaluar en ventana i+1.
- 5.2 **Prueba contra el azar:** distribución de 1 000 redes con pesos aleatorios en validación. La red evolucionada debe superar el percentil 95.
  - **Diagnóstico adicional (v1.9):** comparar la red con 1 000 copias de sí misma cuyas decisiones se corren en el tiempo. Pregunta si sabe cuándo entrar. No cambia la Puerta 1, porque con 2 años tiene poca potencia. Solo es justa si la red opera con la misma volatilidad que sus copias.
- 5.3 Comparación con las referencias, experimento de control H1 (§8) y **experimento A/B del filtro de spread R2** (§6.6).
- ⛔ **Puerta 1** (§8): se decide solo con validación, antes de abrir el test.
- 5.4 **Abrir el test sellado** (una sola vez) con el modelo elegido y congelado, cuando se pase la Puerta 1 o se agoten sus 3 ciclos. Después de verlo no se modifica ni se reentrena el modelo.
  - **Protocolo (v1.14, EXP-012):** se examina la candidata de H1 (EXP-004, semilla 1) sin reentrenar, con las reglas de su validación (R2 con k = 3). El código y los criterios se suben a GitHub antes de abrir el test. `scripts/final_test.py` ensaya primero en validación y se niega a abrir el test dos veces o con cambios sin subir.
- **Terminado cuando:** existe `experiments/REPORTE_FASE5.md` con tablas, gráficas y conclusión, sea positiva o negativa.

### Fase 6 — Exportación a Pine Script
- **Conceptos:** Pine Script v6 (`strategy()`, `ta.*`, arrays y matrices), cálculo en cada vela, diferencias entre feeds de datos.
- **Entregables:** `export_pine.py`, que genera `pine/neuroevo_usdjpy.pine` con los pesos como literales, las features recalculadas con `ta.*` y las reglas R1 y R3 leídas de `session_rules.yaml` (zona horaria `America/New_York`). R2 no se puede portar a Pine: en el Strategy Tester se compensa con deslizamiento.
- **Detalles (v1.16):** se exporta la candidata de H1. Costo fijo de 0.6 pips por lado (medido en validación) y margen del 50 %: con el 100 % por defecto, Pine v6 dejaría de operar tras una pérdida mínima. El script no incluye swap. La cuenta de TradingView es gratis: unas 5000 velas de historia (10 meses en H1).
- **Prueba de paridad (v1.17):** `pine/neuroevo_paridad.pine` lleva dentro las respuestas de Python para noviembre de 2026, y TradingView muestra la comparación en una tabla, sin exportar datos. Criterios: error de la red < 0.000001 con las mismas entradas; error de las entradas de hora < 0.001; diferencia mediana de cada entrada de precio < 0.05; misma posición en ≥ 90 % de las velas. Los dos últimos dejan margen porque los precios de TradingView y Dukascopy no son idénticos.
- **Terminado cuando:** la paridad pasa en al menos 200 velas de muestra.

### Fase 7 — Validación en TradingView (Ruta A)
- Strategy Tester con comisión y deslizamiento configurados. TradingView hace backtest sobre un solo precio, así que el spread se modela como deslizamiento o comisión.
- **7.1 Cuentas (v1.18, EXP-015):** el script muestra una tabla de operaciones y ganancia por mes, y se compara con Python de febrero a noviembre de 2026. Son meses del test ya abierto: solo se revisa que ambos sumen igual. Tolerancias medidas en validación: total ≤ 15 operaciones y ≤ 622 pips de diferencia; en las operaciones con las mismas horas, diferencia media < 0.5 pips.
- **7.2 Forward test (v1.18):** 6 semanas fijas, del domingo 2026-12-27 al viernes 2027-02-05, sin parar antes ni alargar. Cuentan las operaciones que se abren después del inicio. La misma tabla las muestra por semana y Marlon guarda una captura cada fin de semana. Los números de las semanas pasadas no deben cambiar. No hace falta dejar el equipo encendido: la estrategia solo usa velas cerradas y TradingView la recalcula al abrir. El modelo no se cambia.
- **7.3 Reporte:** se descargan los precios de esas semanas, se simulan en Python y se comparan.
- **Predicciones (2026-12-25, antes de empezar):** Marlon, una ganancia pequeña. Claude, unas 50 operaciones, cerca del 50 % de aciertos y un resultado entre −$35 y +$62 por cada $1000.
- **Terminado cuando:** hay un reporte comparando backtest de Python, Strategy Tester y forward test.
- ⛔ **Puerta 2** (§8).

### Fase 8 — Ruta B: bot en Python con bróker demo
- **Primero verificar disponibilidad desde Colombia.** Opción principal: API v20 de OANDA en cuenta de práctica (`oandapyV20`). La API **no está disponible en todas las divisiones regionales de OANDA**; si no aplica, alternativa: cuenta demo de MetaTrader 5 con el paquete `MetaTrader5` (solo Windows).
- **Conceptos:** APIs REST, autenticación por token, bucle por cierre de vela, idempotencia, logs, kill-switch.
- **Entregables:** `src/neuroevo/live/` con conector, bucle, registro de operaciones y límites de riesgo (tamaño fijo, pérdida diaria máxima, apagado manual). Reglas R1–R3 activas: antes de cada entrada se consulta el BID/ASK actual y se compara con el spread normal de las 12 semanas anteriores (R2, si sobrevivió al A/B; por definir de dónde sale la historia inicial). Se registra el spread de cada operación para compararlo con el del backtest.
- **Terminado cuando:** el bot opera 2 semanas en demo sin intervención y sus resultados coinciden con lo que predice el backtester para esas mismas velas.

---

## 8. Puertas de decisión

**Puerta 1 (después de la Fase 5.3, antes de abrir el test)** — se pasa si, en **validación, después de costos**:
- R_neto > 0 y Sharpe > 0.5;
- supera a buy & hold, al cruce de EMAs y al percentil 95 de redes aleatorias;
- ≥ 100 operaciones.

Si **no** se pasa: iterar como máximo 3 ciclos (features, fitness, H1 en lugar de M30), usando solo desarrollo y validación. Cada ciclo se registra, porque elegir varias veces sobre la misma validación la vuelve optimista.

**Ciclos usados (v1.13): 3 de 3.**
- **Ciclo 1:** H1 en lugar de M30 (EXP-004, 005 y 007). Su candidata supera a buy & hold por 0.3 puntos sin contar el swap, pero el walk-forward falla. Con swap (EXP-008), buy & hold gana 28.1 % y la candidata 23.4 %: **no pasa la Puerta 1**. El test sigue sellado.
- **Ciclo 2:** entrenar solo con datos recientes, 2 años en lugar de 4 (EXP-009 y 010, walk-forward en H1 con los mismos exámenes). Los 2 años pierden en los 4 exámenes (nota media −2.9 % contra −1.0 %) y ningún grupo muestra habilidad. Termina **sin tocar la validación** y sin candidata nueva.
- **Ciclo 3:** red de 4 neuronas ocultas en lugar de 12 (EXP-011, walk-forward en H1). Mejora la nota en los 4 exámenes (media −0.4 % contra −1.0 %), casi todo por operar menos y pagar menos costos. Sin habilidad después de costos: termina **sin tocar la validación** y sin candidata nueva.
- **Ciclos agotados:** sigue la Fase 5.4 con una candidata ya existente.
- **Decidido (v1.14):** el modelo final no se reentrena con datos recientes.

**Confirmación en el test (Fase 5.4):** al pasar la puerta o agotar los 3 ciclos, se abre el test una sola vez con el modelo congelado y se miden los mismos criterios. El resultado es positivo solo si los cumple en validación **y** en test. No se itera después de ver el test.

**Resultado del test (v1.15, EXP-012):** la candidata gana 10.4 % contra 5.8 % de buy & hold y cumple los 6 criterios en el test. Como en validación no los cumplió, el resultado **no es positivo**. La ventaja es menor que el error de medida (+4.6 ± 11.6 puntos). Ver `experiments/REPORTE_FASE5.md`. El test ya no se vuelve a usar para medir resultados; noviembre de 2026 se usa solo para comparar decisiones en la prueba de paridad (v1.17).

Si el resultado es negativo, se documenta y se **continúa igual a las Fases 6–8 como ejercicio de ingeniería**, con expectativas explícitas.

**Experimento de control H1:** mismo pipeline en velas de 1 hora. En M15 y M30 el movimiento promedio por vela es pequeño comparado con el spread, así que los costos pesan más. H1 sirve para medir cuánto de lo que se gana o pierde viene de la temporalidad.

**Puerta 2 (después de la Fase 7)** — el forward test no se desvía del backtest más de lo que explicaría el azar. Se pasa si se cumplen las dos (v1.18, fijadas antes de empezar):
1. TradingView y Python tienen la misma posición en ≥ 90 % de las velas de esas semanas;
2. la ganancia sin swap queda entre −$41 y +$61 por cada $1000, el 90 % central de 6 semanas al azar de la validación (EXP-015).

Pasarla significa que el modelo se comporta como se esperaba, no que gane: 6 semanas son muy pocas para saberlo.

---

## 9. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Sobreajuste (el AG memoriza ruido) | Ventanas aleatorias por generación, walk-forward, test sellado, prueba contra redes aleatorias |
| Look-ahead bias | Ejecución en t+1, tests específicos, revisar cada feature |
| Costos subestimados | Spread real BID/ASK, deslizamiento, swap |
| Spread ampliado (rollover, apertura del domingo, noticias) | Reglas R1–R3 (§6.6) aplicadas igual en backtest, Pine y bot |
| Spread de Dukascopy distinto al del bróker demo | Registrar el spread real en la Fase 8 y recalibrar el perfil |
| Cambio de régimen (intervenciones del BoJ, tasas) | Evaluar por año y por régimen de volatilidad, no solo en total |
| Diferencia de feeds Dukascopy vs TradingView | Prueba de paridad con tolerancia, Fase 6 |
| API de bróker no disponible en Colombia | Verificar al inicio de la Fase 8; alternativa MT5 |
| Webhooks de TradingView (si se usan) | Requieren plan pago y 2FA; no son necesarios para la Ruta A |

---

## 10. Registro de progreso

> Actualizar al terminar cada módulo. Una línea por módulo.

| Fecha | Fase / módulo | Estado | Nota |
|---|---|---|---|
| 2026-12-17 | Plan v1.0 | ✅ | Decisiones: Ruta A→B, USD/JPY, M30/M15 (+H1 control) |
| 2026-12-17 | Plan v1.1 | ✅ | Reglas de horario y spread R1–R5 (§6.6) |
| 2026-12-22 | Plan v1.2 | ✅ | Puerta 1 solo con validación, test en archivo aparte, evaluación vela a vela |
| 2026-12-22 | Fase 0 — Entorno y repositorio | ✅ | Python 3.11, versiones fijas, paquete `neuroevo` instalable, 2 tests pasan |
| 2026-12-22 | Fase 1.1 — Descarga de datos | ✅ | M15 BID y ASK 2015-01 → 2026-11, 286 archivos mensuales (46 sellados, sin abrir). En desarrollo: 199 503 velas por lado, sin duplicados ni ASK < BID |
| 2026-12-22 | Fase 1.2 — Limpieza | ✅ | Tablas M15, M30 y H1 por partición. Las tres pasan el control de calidad. 27 velas con mercado cerrado quitadas; en días normales faltan 8 M15 en desarrollo y 6 en validación |
| 2026-12-22 | Fase 1.3 — Exploración | ✅ | Colas pesadas (49 velas M30 > 10σ; gaussiana: 0). Dirección ≈ caminata aleatoria (ρ₁ = 0.0008 ± 0.0088); la volatilidad sí tiene memoria (ρ₁ = 0.27). Pendiente para la Fase 3: evaluar hora de Nueva York en lugar de UTC en las entradas 13–14 |
| 2026-12-22 | Fase 1.4 — Perfil de spread | ✅ | Mediana de 0.3 pips en horas normales, 2.2 en el rollover y 5.8 en la apertura del domingo. En 2022 el spread mediano subió a 0.7 |
| 2026-12-22 | Fase 2.1 — Motor del backtester | ✅ | Ejecución en t+1, costos por lado, N agentes a la vez, tamaño fijo sin reinversión. Coincide con 10 velas a mano y con una contabilidad de caja independiente. Al azar en desarrollo (M30, 1 vela por operación): −0.91 ± 0.01 pips por operación, igual al costo medio |
| 2026-12-22 | Fase 2.2 — Reglas R1–R3 | ✅ | `configs/session_rules.yaml` y `rules.py`; frenan entradas, nunca salidas. Al azar en desarrollo (M30), el costo baja de 0.91 a 0.78 pips por operación; cancelan el 9.6 % de las entradas |
| 2026-12-22 | Fase 2.3 — Métricas y referencias | ✅ | EXP-000, validación M30: buy & hold +20.0 % (Sharpe 0.88 ± 0.70), EMA 20/50 +3.4 %, azar con sorteo diario −1.9 % de mediana y +17.4 % en el percentil 95. El 19 % de esos agentes al azar supera un Sharpe de 0.5 |
| 2026-12-22 | Fase 3.1 — Entradas de la red | ✅ | `features.py`; coincide con una segunda implementación vela a vela, como en Pine. σ entre 0.9 y 1.1 en M15, M30 y H1. El RSI y la distancia a la EMA20 son casi la misma entrada (correlación 0.98): primera candidata a reemplazo si se itera en la Fase 5. Pendiente para la Fase 4: revisar el factor de la entrada 16 |
| 2026-12-22 | Fase 3.2 — Red | ✅ | `network.py`: genoma de 243 números, pesos iniciales con σ = 0.3. El lote coincide exactamente con cada red por separado. Redes al azar en 4 ventanas de 3 meses de desarrollo: unas 830 operaciones y −6.5 % de mediana; ninguna de 150 gana en las 4 |
| 2026-12-22 | Fase 4.1 — Fitness | ✅ | `fitness.py`. En 150 redes al azar, la nota media tiene correlación de −0.93 con el número de operaciones: al principio la evolución seleccionará sobre todo redes que operan poco. 1.9 s por generación, sin paralelizar |
| 2026-12-22 | Fase 4.2 — Operadores genéticos | ✅ | `ga.py`. Al imitar redes maestras, la evolución acierta 78–83 % y la búsqueda al azar con igual esfuerzo 51–65 %. El cruce dio una mejora pequeña (1 a 3 puntos) en ese problema: vale la pena probarlo como experimento |
| 2026-12-22 | Fase 4.3 — Entrenamiento | ✅ | `scripts/train.py`, EXP-001 con 5 semillas (2 min cada una). La nota en desarrollo sube de −3.6 % a +0.6 % en promedio; en validación se estanca en −0.4 %: sobreajuste. Candidata (semilla 3): +10.6 % en validación contra +20.0 % de buy & hold |
| 2026-12-22 | Fase 5.1 — Walk-forward | ✅ | EXP-002: 4 exámenes anuales (2019–2022) × 5 semillas. Nota media +1.9 % al entrenar y −1.1 % en el examen; habilidad positiva solo en 2022. Sin indicios de habilidad con estos parámetros |
| 2026-12-22 | Fase 5.2 — Prueba contra el azar | ✅ | EXP-003, candidata en validación: percentil 99.6 frente a redes aleatorias (cumple el criterio) y 70.5 frente a sus copias corridas en el tiempo: no se detecta que sepa cuándo entrar |
| 2026-12-23 | Fase 5.3 — Control H1 y filtro R2 | ✅ | EXP-004 a 007. Walk-forward en H1 igual de malo que en M30 (nota −1.2 %, 0 de 4 años con habilidad). La candidata de H1 iguala a buy & hold en validación (+20.3 % contra +20.0 %, sin swap). R2 casi no influye. Puerta 1: M30 no pasa; H1 queda pendiente del swap |
| 2026-12-23 | Fase 5.3 — Swap y Puerta 1 | ✅ | EXP-008. Ninguna candidata pasa: H1 +23.4 % y M30 +15.1 % contra +28.1 % de buy & hold. Sigue el ciclo 2 |
| 2026-12-23 | Fase 5.3 — Ciclo 2, datos recientes | ✅ | EXP-009 (2 años) y EXP-010 (4 años). Con 2 años: mejor nota al entrenar (5.7 % contra 2.5 %) y peor en el examen (−2.9 % contra −1.0 %), sobreajuste. Sin habilidad en ningún grupo. Queda 1 ciclo |
| 2026-12-24 | Fase 5.3 — Ciclo 3, red pequeña | ✅ | EXP-011, 4 neuronas (83 pesos). Nota del examen −0.4 % contra −1.0 % con 12 neuronas. Antes de costos ambas tienen la misma habilidad (+1.8 % y +1.7 % por año); la pequeña paga 2.7 % de costos y la grande 4.1 %. Se agotan los 3 ciclos |
| 2026-12-24 | Fase 5.4 — Test sellado y reporte | ✅ | EXP-012: +10.4 % (Sharpe 0.63 ± 0.71) contra +5.8 % de buy & hold. Cumple los criterios en el test, pero no los cumplió en validación: el resultado no es positivo. Fin de la Fase 5 |
| 2026-12-24 | Fase 6.1 — Exportador a Pine | ✅ | `export_pine.py` genera `pine/neuroevo_usdjpy.pine`. Un intérprete ejecuta sus líneas en los tests y decide igual que el simulador. EXP-013: con las limitaciones de Pine, la posición coincide en el 99.7 % de las velas de validación. Falta compilarlo en TradingView (6.2) |
| 2026-12-25 | Fase 6.2 — Paridad con TradingView | ✅ | EXP-014: pasan las 4 pruebas en 506 velas de `OANDA:USDJPY`. Misma posición en el 97.2 %, y el gráfico muestra el precio medio. Fase 6 terminada; sigue la Fase 7 |

---

## 11. Registro de decisiones

> Todo cambio al plan se anota aquí con fecha y razón, y se sube la versión.

| Fecha | Decisión | Razón |
|---|---|---|
| 2026-12-17 | Agregar H1 como control | Separar el efecto de la temporalidad del efecto del modelo |
| 2026-12-17 | NumPy puro en lugar de PyTorch | Solo hace falta el forward pass, y así la paridad con Pine es más simple |
| 2026-12-17 | Entrenamiento offline con datos históricos; tiempo real solo para evaluar con pesos congelados | El tiempo real es demasiado lento para el AG y contaminaría la evaluación |
| 2026-12-17 | v1.1: reglas R1–R5 de horario y spread | El spread se amplía en el rollover, la apertura del domingo y las noticias |
| 2026-12-17 | R2 como "cancelar y reevaluar", no "entrar tarde"; se decide con A/B en la Fase 5 | Una entrada pospuesta a ciegas puede llegar tarde; si la red reevalúa, decide con datos nuevos |
| 2026-12-22 | v1.2: la Puerta 1 se decide solo con validación; el test se abre una vez al final y no se itera después | Iterar después de ver el test lo convierte en otra validación y deja de ser fuera de muestra |
| 2026-12-22 | v1.2: el test sellado va en un archivo aparte; exploración y perfil de spread solo con desarrollo | Evita que información de 2025–2026 influya en el diseño o en el umbral de R2 |
| 2026-12-22 | v1.2: evaluación en lote sobre la población, pero vela a vela en el tiempo | Las entradas 15–16 dependen de las decisiones anteriores de cada red |
| 2026-12-22 | v1.3: descargar solo M15 y construir M30 y H1 agrupándola | Menos pedidos y temporalidades coherentes entre sí. En dos semanas de 2015, la M30 agrupada fue idéntica a la descargada (BID y ASK) |
| 2026-12-22 | v1.4: R1 termina a las 18:15, no a las 18:00 | A las 18:00 el spread mediano (1.0 pips) sigue siendo el triple del normal; a las 18:15 baja a 0.6 |
| 2026-12-22 | v1.4: R2 compara con la mediana de las 12 semanas anteriores, no con la de 2015–2022 | El spread no es estacionario: con la mediana fija, R2 cancelaría cerca del 12 % de las entradas de 2022, contra 1 % con la móvil. Además, la fija usaba datos futuros |
| 2026-12-22 | v1.5: R3 fija la hora de salida por temporalidad y bloquea entradas hasta el cierre del viernes | El texto anterior era ambiguo, y la red podía volver a entrar a las 16:30 y pasar el fin de semana dentro |
| 2026-12-22 | v1.5: sin calendario de festivos en R3 | En 8 años solo 4 fines de semana quedaron sin cubrir (Navidad y Año Nuevo), con saltos de 17 pips como máximo; el calendario complicaría el Pine Script |
| 2026-12-22 | v1.6: cambio de precio ÷ ATR en lugar de retorno logarítmico ÷ ATR | Las unidades no cuadraban: el retorno logarítmico no tiene unidades y el ATR está en yenes |
| 2026-12-22 | v1.6: factores fijos por entrada y límite de ±5 | Con la misma mutación para todos los pesos, una entrada que varía poco casi no influye; el límite evita que una vela extrema domine la red |
| 2026-12-22 | v1.6: hora de Nueva York en las entradas 13–14 | La volatilidad sigue ese reloj todo el año: entre verano e invierno difiere 0.45 pips, contra 0.80 con UTC |
| 2026-12-22 | v1.7: κ de 0.5 a 0.2 y λ de 0.5 a 0.1; MaxDD promedio entre ventanas | Con 0.5 y 0.5, una red que casi no opera (F = −0.3 %) superaba a una con Sharpe 1 (−1.7 %), y solo convenía arriesgar con Sharpe > 1.6. Con los nuevos valores el umbral es 0.52 |
| 2026-12-22 | v1.7: penalización por inactividad proporcional, de hasta 10 % | El plan no fijaba su tamaño. No operar debe ser peor que la red al azar mediana (−7.5 %) |
| 2026-12-22 | v1.8: mutación con σ de 0.1 a 0.02 | El plan no fijaba los valores. Con 0.1 el hijo cambia el 21 % de las decisiones del padre (explora) y con 0.02 el 5 % (afina). Con σ fijo en 0.3 los pesos crecen 10 veces y el resultado empeora |
| 2026-12-22 | v1.9: prueba de desplazamiento en el tiempo como diagnóstico de la Fase 5.2 | Las redes aleatorias pierden casi todo en costos: superarlas solo demuestra que la red aprendió a operar menos |
| 2026-12-22 | v1.9: entrenar con datos recientes queda como candidata al ciclo 1 | En 2021 perdieron redes entrenadas con 2017–2020. Menos datos también facilitan el sobreajuste, así que hay que medirlo |
| 2026-12-23 | v1.10: H1 cuenta como el ciclo 1 de mejora | Dio una segunda candidata medida en la misma validación: no contarla escondería esa segunda oportunidad |
| 2026-12-23 | v1.10: agregar el swap antes de decidir la Puerta 1 para H1 | La diferencia con buy & hold es de 0.3 puntos. En 2023–2024 los largos cobraban intereses, y buy & hold estuvo largo todo el tiempo |
| 2026-12-23 | v1.10: R2 se queda, con k = 4 desde el ciclo 2 | R2 con k = 3 no mejora el retorno (−0.12 ± 0.20 puntos). k = 4 supera a k = 3 por 0.31 ± 0.13 contando por periodo: evidencia débil, pero cancela menos entradas y conserva la protección ante spreads extremos |
| 2026-12-23 | v1.11: swap con tasas oficiales y comisión de 1 % anual por lado | No hay historial de swaps reales de 2023–2024. El 1 % es lo que publica OANDA para la mayoría de pares. Con 0.5 % o 2 % la decisión no cambia |
| 2026-12-23 | Puerta 1 tras el ciclo 1: no se pasa | Ambas candidatas cumplen todos los criterios menos superar a buy & hold |
| 2026-12-23 | v1.12: el swap entra en la nota y en la marea | Los intereses cambian qué conviene hacer: la red debe entrenarse con lo mismo con lo que se la evalúa |
| 2026-12-23 | v1.12: se sigue entrenando con 4 años, no con 2 | Pierden en los 4 exámenes, por 1.9 ± 0.5 puntos de nota. El experimento mezcla cantidad y antigüedad de los datos: no prueba que los datos viejos sean tan útiles como los nuevos |
| 2026-12-24 | v1.13: número de neuronas configurable y ciclo 3 con 4 | EXP-009 y 010 muestran sobreajuste, y con menos pesos es más difícil memorizar |
| 2026-12-24 | v1.13: la red pequeña no pasa a validación | Cumple el criterio de mejorar los exámenes (+0.59 ± 0.19 puntos), pero no el de habilidad, y ambos se fijaron antes de correr |
| 2026-12-24 | v1.14: el test examina la candidata de H1 sin reentrenar | Fue la mejor en validación. Reentrenada sería otra red, que nunca pasó por validación |
| 2026-12-24 | v1.14: la candidata conserva R2 con k = 3, leído de la copia de EXP-004 | Son las reglas con las que se validó. Es una excepción a leer siempre `configs/session_rules.yaml`, solo para esta evaluación |
| 2026-12-24 | v1.15: el resultado no se declara positivo, aunque el test pasa | La regla de cumplir en validación y en test se fijó antes. Cambiarla después de ver el número sería elegir la suerte |
| 2026-12-24 | v1.16: costo fijo de 0.6 pips por lado en Pine | Medio spread medio al ejecutar en validación (0.37) más 0.2 de deslizamiento, redondeado a pasos de 0.1 |
| 2026-12-25 | v1.17: la paridad se compara con noviembre de 2026, que es del test ya abierto | La cuenta gratis solo muestra unos 10 meses de historia, todos dentro del test. Solo se comparan decisiones: no se mide ganancia ni se cambia el modelo |
| 2026-12-25 | v1.18: el forward test dura 6 semanas fijas | "4–6 semanas o 50 operaciones" dejaría elegir cuándo parar, por ejemplo tras una buena racha |
| 2026-12-25 | v1.18: las cuentas se comparan con febrero a noviembre de 2026, del test ya abierto | Es la historia que muestra la cuenta gratis. Solo se revisa la suma: el modelo no cambia |
| 2026-12-25 | v1.18: comparar también operación por operación | La tolerancia del total es de 622 pips, porque unas pocas operaciones distintas lo mueven mucho: no detectaría un costo mal puesto |
