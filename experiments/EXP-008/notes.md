# EXP-008: validación con swap y decisión de la Puerta 1

**Hipótesis (escrita antes de correr):** con swap, buy & hold sube a cerca de +28 % y la candidata de H1 a cerca de +24 %, así que no pasa la Puerta 1.

**Qué cambió:** no entrena nada. A las campeonas de EXP-001 y EXP-004 y a las referencias se les suma el swap: diferencia de tasas (FRED: DFF e IRSTCI01JPM156N) menos 1 % anual de comisión del bróker, fijada antes de ver los resultados.

| Validación 2023–2024 | Sin swap | Con swap (1 %) | Sharpe con swap (± 0.70) | Caída máxima |
|---|---|---|---|---|
| Candidata H1 | +20.3 % | **+23.4 %** | 1.17 | 7.3 % |
| Candidata M30 | +10.6 % | +15.1 % | 0.75 | 7.7 % |
| Buy & hold | +20.0 % | **+28.1 %** | 1.23 | 16 % |
| Cruce EMA (H1) | +4.1 % | +4.7 % | 0.23 | 13.0 % |

**Conclusión:** ninguna candidata pasa la Puerta 1: ambas cumplen todos los criterios menos superar a buy & hold. Con comisiones de 0.5 % o 2 % la decisión es la misma. A favor de la candidata de H1: su caída máxima es menos de la mitad que la de buy & hold, con un Sharpe parecido.

**Limitación:** el swap es un modelo; no se encontró un historial de swaps reales de un bróker para 2023–2024.
