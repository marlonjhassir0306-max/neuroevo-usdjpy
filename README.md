# neuroevo-usdjpy

Neuroevolución (algoritmo genético, sin backpropagation) de una red neuronal pequeña que decide si estar en largo, fuera o en corto en USD/JPY, con velas de 15 y 30 minutos.

**Pregunta:** ¿puede una red de ~250 pesos generar ganancia neta, después de costos, en datos que nunca vio, y superar a buy & hold, a un cruce de medias y a redes con pesos aleatorios?

> Proyecto de aprendizaje. Usa solo datos históricos y cuentas demo, **nunca dinero real**. No es asesoría financiera.

## Estado

Fase 1 (datos) terminada: ver la [exploración](notebooks/01_exploracion.ipynb) y el [perfil de spread](notebooks/02_spread.ipynb). Sigue la Fase 2 (backtester y referencias). El plan completo y el registro de progreso están en [PLAN.md](PLAN.md).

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
