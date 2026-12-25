# neuroevo-usdjpy

Neuroevolución (algoritmo genético, sin backpropagation) de una red neuronal pequeña que decide si estar en largo, fuera o en corto en USD/JPY, con velas de 15 y 30 minutos.

**Pregunta:** ¿puede una red de ~250 pesos generar ganancia neta, después de costos, en datos que nunca vio, y superar a buy & hold, a un cruce de medias y a redes con pesos aleatorios?

> Proyecto de aprendizaje. Usa solo datos históricos y cuentas demo, **nunca dinero real**. No es asesoría financiera.

## Estado

- **Fase 1 (datos), terminada:** ver la [exploración](notebooks/01_exploracion.ipynb) y el [perfil de spread](notebooks/02_spread.ipynb).
- **Fase 2 (backtester y referencias), terminada:** ver los [resultados de las referencias](experiments/EXP-000/notes.md).
- **Fase 3 (entradas y red), terminada.**
- **Fase 4 (algoritmo genético), terminada:** ver el [primer entrenamiento](experiments/EXP-001/notes.md), que muestra sobreajuste.
- **Fase 5 (evaluación honesta), terminada:** ver el [reporte](experiments/REPORTE_FASE5.md). En el test sellado la red elegida ganó 10.4 % contra 5.8 % de buy & hold, pero en validación no lo superó y la ventaja es menor que el error de medida: no queda demostrada la habilidad. En el camino, el [walk-forward](experiments/EXP-002/notes.md) no muestra indicios de habilidad, y la [prueba contra el azar](experiments/EXP-003/notes.md) tampoco. En velas de 1 hora una candidata [iguala a buy & hold](experiments/EXP-004/notes.md) en validación, pero el [walk-forward](experiments/EXP-005/notes.md) también falla y, al contar los [intereses nocturnos](experiments/EXP-008/notes.md), queda por debajo. Entrenar [solo con datos recientes](experiments/EXP-009/notes.md) empeora los exámenes: más sobreajuste. Una [red más pequeña](experiments/EXP-011/notes.md) pierde menos porque opera menos, pero tampoco muestra habilidad.
- **Fase 6 (exportación a Pine Script), terminada:** el [script generado](pine/neuroevo_usdjpy.pine) toma en TradingView la misma posición que Python en el [97.2 % de las velas](experiments/EXP-014/notes.md) de noviembre de 2026.
- **Fase 7 (validación en TradingView), en curso:** prueba en vivo con dinero simulado del 27 de diciembre de 2026 al 5 de febrero de 2027.

El plan completo y el registro de progreso están en [PLAN.md](PLAN.md).

## Instalación

Requiere Python 3.11. En Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```

En Linux o macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```
