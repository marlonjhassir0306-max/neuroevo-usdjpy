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
