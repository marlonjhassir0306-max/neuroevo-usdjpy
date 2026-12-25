# CLAUDE.md — neuroevo-usdjpy

## Qué es este proyecto

Neuroevolución (algoritmo genético, sin backpropagation) de un MLP pequeño que decide acciones de trading (largo / fuera / corto) en **USD/JPY, velas M30 y M15**. Primero se exporta a **Pine Script** para validarlo en TradingView (Ruta A). Después se ejecuta con un bot en Python contra la **API demo** de un bróker (Ruta B). **Nunca dinero real.**

## Al iniciar cada sesión (también después de `/compact`)

1. Lee `PLAN.md` completo. **Es la fuente única de verdad.**
2. Mira §10 *Registro de progreso* para saber en qué fase y módulo vamos.
3. Revisa el último experimento en `experiments/` si la fase actual lo requiere.
4. Resume en 3–4 líneas dónde estamos y qué sigue, y espera confirmación antes de escribir código.

No dependas del historial de la conversación: todo el contexto necesario debe estar en los archivos.

## Cómo trabajar con Marlon

Marlon es físico y programador principiante. Usa el desarrollo asistido por IA como método de aprendizaje activo.

- **Explicación antes del código.** Para cada módulo: (1) el concepto y por qué importa, (2) el diseño propuesto, (3) el código. Espera su confirmación entre (2) y (3).
- **Un módulo a la vez.** No adelantes módulos de fases siguientes.
- **Conecta con lo que ya conoce:**
  - su proyecto Hill Climb con neuroevolución (14 entradas, fitness = distancia + 50×monedas, mutación gaussiana, elitismo top-3, terreno con semilla por generación);
  - física: ruido vs. señal, caminata aleatoria, sistemas no estacionarios, estadística.
- Explica las decisiones con ejemplos numéricos pequeños.
- Cuando haya un error conceptual o un resultado sospechoso, dilo claramente aunque el resultado "se vea bien".
- Al terminar un módulo: propone 1–2 preguntas de comprobación o un ejercicio corto.

## Reglas técnicas (no negociables)

1. **Sin look-ahead:** decisión con la vela cerrada `t`, ejecución en la apertura de `t+1`. Toda feature nueva lleva un test que lo verifique.
2. **Costos siempre:** compra al ASK, venta al BID, deslizamiento configurable. Ninguna métrica se reporta sin costos.
3. **Test sellado** (2025-01 → 2026-11): no se carga ni se evalúa antes de la Fase 5.4, salvo los controles automáticos de integridad de la Fase 1 (PLAN.md §5). Si una tarea lo requiere antes, detente y avisa.
4. **Reproducibilidad:** toda corrida usa semilla fija y config YAML, y guarda resultados en `experiments/EXP-XXX/`.
5. **Paridad con Pine:** solo features que se puedan recalcular con `ta.*` de Pine Script v6. El forward pass se hace en NumPy puro (sin PyTorch).
6. **Secretos:** tokens y claves solo en `.env` (en `.gitignore`). Nunca en código, logs ni commits.
7. **Reglas de horario y spread (PLAN.md §6.6):** R1–R3 se leen solo de `configs/session_rules.yaml` y se aplican igual en el backtest, el Pine Script y el bot. Las horas siempre en `America/New_York`. No metas el spread como entrada de la red.
8. **Cambios al plan:** si algo obliga a desviarse de `PLAN.md`, propón el cambio. Tras la aprobación, actualiza §11 y la versión del plan.

## Estructura del repositorio

```
neuroevo-usdjpy/
├── CLAUDE.md
├── PLAN.md
├── README.md
├── requirements.txt
├── .env.example
├── configs/              # YAML de experimentos
├── data/                 # (gitignored) raw/ y processed/ en Parquet
├── src/neuroevo/
│   ├── data.py           # descarga, limpieza, BID/ASK
│   ├── stats.py          # estadística de retornos (exploración)
│   ├── spread.py         # perfil de spread y spread normal (R2, R5)
│   ├── rules.py          # reglas de horario y spread R1–R3
│   ├── features.py       # entradas de la red (portables a Pine)
│   ├── backtest.py       # simulador con costos, ejecución t+1
│   ├── swap.py           # intereses nocturnos, se suman después de simular
│   ├── baselines.py      # buy & hold, cruce EMA, aleatorio
│   ├── network.py        # MLP NumPy, forward individual y por población
│   ├── fitness.py
│   ├── ga.py             # selección, elitismo, mutación, cruce
│   ├── training.py       # entrenar una semilla, particiones del walk-forward
│   ├── evaluate.py       # métricas, marea y habilidad
│   ├── export_pine.py    # genera pine/neuroevo_usdjpy.pine
│   ├── parity.py         # prueba de paridad con TradingView
│   ├── ledger.py         # cuentas por mes y semana, en Python y en Pine
│   └── live/             # Ruta B (Fase 8)
├── scripts/              # download_data.py, train.py, walkforward.py, random_test.py …
├── notebooks/            # exploración (no lógica de producción)
├── pine/                 # scripts generados
├── experiments/          # EXP-001/, EXP-002/ … + reportes
└── tests/
```

## Comandos

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python scripts/download_data.py --pair USDJPY --tf M15 --from 2015-01-01 --to 2026-11-30
python scripts/build_dataset.py --pair USDJPY
python scripts/run_baselines.py --config configs/baselines.yaml
python scripts/train.py --config configs/exp001.yaml
python scripts/walkforward.py --config configs/exp002.yaml
python scripts/random_test.py --config configs/exp003.yaml
python scripts/spread_filter_test.py --config configs/exp006.yaml
python scripts/download_rates.py
python scripts/swap_test.py --config configs/exp008.yaml
python scripts/final_test.py --config configs/exp012.yaml   # ensayo; --open-test abre el test una sola vez
python scripts/export_pine.py --config configs/pine.yaml
python scripts/pine_twin.py --config configs/exp013.yaml
python scripts/export_parity.py --config configs/parity.yaml
python scripts/compare_ledger.py --config configs/exp015.yaml
```

## Formato de cada experimento

`experiments/EXP-XXX/` contiene:
- `config.yaml`: copia exacta de la configuración usada.
- `results.json`: métricas en desarrollo y validación, con costos.
- `notes.md`: hipótesis, qué cambió respecto al anterior, conclusión en 2–3 líneas.

## Estilo de código

- Python 3.11+, type hints, docstrings cortos en español.
- Funciones puras donde se pueda: el backtester no lee archivos ni imprime.
- Nombres de variables en inglés y comentarios en español.
- Tests con `pytest`. Cada bug corregido deja un test.

## Al terminar un módulo

1. Los tests pasan.
2. Agregar una línea en `PLAN.md` §10 (fecha, módulo, estado, nota).
3. Proponer un mensaje de commit.
4. Dar un resumen de lo aprendido y de lo que sigue.
