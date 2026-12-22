# EXP-000: referencias (M30, con costos)

**Hipótesis:** sin información, operar pierde cerca de lo que cuesta. En validación, buy & hold será la referencia más difícil por la tendencia alcista de 2023–2024.

**Qué cambió:** es el primer experimento. Fija la vara que la red debe superar.

| Validación 2023–2024 | Retorno neto | Sharpe (± 0.70) | Caída máxima | Operaciones |
|---|---|---|---|---|
| Buy & hold (sin R1–R3) | +20.0 % | 0.88 | 17.0 % | 1 |
| Cruce EMA 20/50 | +3.4 % | 0.16 | 14.4 % | 545 |
| Azar, sorteo en cada vela (mediana) | −76.7 % | −4.78 | 78.5 % | 10 292 |
| Azar, sorteo diario (mediana) | −1.9 % | −0.11 | 14.3 % | 295 |
| Azar, sorteo diario (percentil 95) | +17.4 % | 1.02 | — | — |

Los percentiles se calculan por separado para cada métrica.

**Conclusión:** la vara en validación es buy & hold (+20 %), y le falta sumar el swap (Fase 5). El cruce de EMAs no se distingue del azar: el 33 % de los agentes con sorteo diario lo supera. Un Sharpe mayor que 0.5 no basta, porque el 19 % de esos agentes lo logra por suerte; exigir también superar a buy & hold lo baja al 3.5 %.

Los porcentajes de agentes que superan cada nivel se calcularon aparte, con la misma semilla; no están en `results.json`.
