# EXP-013: el gemelo de Pine en validación (Fase 6.1)

**Hipótesis (escrita antes de correr):** el gemelo toma la misma posición en más del 95 % de las velas, y las diferencias vienen de la entrada 16.

**Qué cambió:** no entrena nada. Simula la red congelada con las limitaciones de Pine: un solo precio, costo fijo de 0.6 pips por lado, sin R2 y con las reglas evaluadas a la hora de cierre de la vela anterior. Ningún caso incluye swap.

| Validación 2023–2024 | Velas con la misma posición | Retorno sin swap | Operaciones |
|---|---|---|---|
| Simulador original | 100 % | +20.3 % | 925 |
| Solo sin R2 | 99.70 % | +19.2 % | 928 |
| Solo con spread fijo | 99.98 % | +20.0 % | 925 |
| Solo con las reglas a la hora de cierre | 100 % | +20.3 % | 925 |
| **Gemelo (todo junto)** | **99.68 %** | **+19.3 %** | **928** |

**Arranque tardío:** TradingView empezará sin posición en otra fecha. En 200 arranques, la red coincide para siempre con la que empezó antes tras 2 velas (mediana) y 66 como máximo.

**Conclusión:** la traducción casi no cambia las decisiones. La primera parte de la hipótesis se cumple y la segunda no: casi toda la diferencia viene de no tener R2, no de la entrada 16. Para la prueba de paridad conviene saltar las primeras 100 velas después del calentamiento.

**Limitación:** el gemelo usa los precios de Dukascopy. Falta medir lo que cambie por los precios de TradingView (módulo 6.2).
