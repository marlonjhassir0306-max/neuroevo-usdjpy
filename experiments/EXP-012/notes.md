# EXP-012: evaluación final en el test sellado (Fase 5.4)

> Esta parte se escribió y se subió a GitHub **antes** de abrir el test. No se cambia después.

**Qué se evalúa:** la candidata de H1 (EXP-004, semilla 1), congelada y sin reentrenar, del 2025-01-01 al 2026-11-30. Mismas reglas (R2 con k = 3), costos y swap (1 % de comisión anual) que en su validación. No se mide ninguna otra red entrenada.

**Criterios (los de la Puerta 1, todos obligatorios):**
1. retorno neto mayor que 0;
2. Sharpe mayor que 0.5;
3. superar a buy & hold;
4. superar al cruce de EMAs 20/50;
5. superar el percentil 95 de 1000 redes con pesos aleatorios;
6. al menos 100 operaciones.

**Lo que ya se sabe:** el resultado del proyecto no puede ser positivo, porque el plan exige cumplir los criterios en validación y en test, y en validación la candidata no superó a buy & hold (+23.4 % contra +28.1 %). El test mide cuánto de ese +23.4 % se mantiene en datos nuevos.

**Predicción:** retorno cercano a 0, con un margen de ±14 %, sin cumplir todos los criterios. El walk-forward falló con el mismo método (EXP-005, 010).

**Cómo leerlo:** con casi 2 años, el Sharpe tiene un error de ±0.72. Una red sin ninguna habilidad superaría 0.5 cerca del 24 % de las veces: ganar no probaría habilidad, y perder un poco tampoco probaría que no existe. La marea y la habilidad se miden solo para explicar el resultado.

**Tasas de interés:** si FRED aún no publica el último mes de Japón, se usa el último valor disponible.

**Ensayo:** `rehearsal/` es la misma evaluación en validación. Repite exactamente los 23 números de EXP-008.

---

## Resultado (test abierto el 2026-12-24 con el commit `f66c141`)

| 2025-01 → 2026-11 | Retorno | Sharpe (± 0.71) | Caída máxima | Operaciones |
|---|---|---|---|---|
| **Candidata** | **+10.4 %** | **0.63** | 12.0 % | 841 |
| Buy & hold | +5.8 % | 0.34 | 11.0 % | 1 |
| Cruce EMA 20/50 | −5.7 % | −0.35 | 11.6 % | 328 |
| 1000 redes al azar, percentil 95 | −6.5 % | — | — | — |

Cumple los 6 criterios. De su +10.4 %, 4.9 puntos son marea y 5.5 habilidad.

**Conclusión:** en el test pasa, pero en validación no pasó, así que con la regla del plan el resultado **no es positivo**. Es mejor de lo que predije: el retorno cae dentro del margen (0 ± 14 %), pero esperaba que no cumpliera todos los criterios.

**Qué tan sólido es** (calculado después de abrir, solo con `daily.csv` y `trades.csv`):
- La ventaja sobre buy & hold es de +4.6 ± 11.6 puntos: menos de medio error.
- La habilidad de validación y test suma +11.5 puntos en 3.9 años, con un error de ±15: menos de un error.
- Las 10 mejores operaciones de 841 suman +15.9 puntos. Sin ellas, el retorno sería −5.5 % (las 10 peores restan 15.7).
- Casi todo lo ganado llegó en 2025 (+9.0 %); 2026 suma +1.4 %.
