# EXP-011: walk-forward en H1 con una red de 4 neuronas ocultas (ciclo 3)

**Hipótesis (escrita antes de correr):** con 83 pesos en lugar de 243, a la red le cuesta más memorizar ruido y mejora en los exámenes. Predicción: nota al entrenar cerca de 1.5 %, nota del examen cerca de −0.7 %, sin habilidad.

**Criterios (fijados antes de correr):** (1) la red pequeña ayuda si mejora la nota del examen en al menos 3 de 4 años y la mejora media supera 2 veces su error; (2) hay habilidad si la nota media del examen es mayor que 0 y la habilidad es positiva en al menos 3 de 4 años.

**Qué cambió:** respecto a EXP-010, solo el número de neuronas ocultas: 4 en lugar de 12.

| Promedio de 5 semillas (%) | Nota al entrenar, 4 neuronas | 12 | Nota en el examen, 4 neuronas | 12 | Habilidad, 4 neuronas | 12 |
|---|---|---|---|---|---|---|
| 2019 | 1.8 | 3.5 | −0.6 | −1.2 | −0.9 | −2.1 |
| 2020 | 2.2 | 2.3 | −0.2 | −0.5 | +0.7 | +0.6 |
| 2021 | 1.2 | 1.8 | −0.4 | −1.5 | 0.0 | −3.5 |
| 2022 | 1.3 | 2.3 | −0.3 | −0.7 | −3.4 | −4.2 |
| **Media** | **1.6** | **2.5** | **−0.4** | **−1.0** | **−0.9** | **−2.3** |

**Por qué mejora:** opera menos. Costos calculados después de correr, sumando medio spread y deslizamiento en cada cambio de posición:

| Promedio por año | 4 neuronas | 12 neuronas |
|---|---|---|
| Operaciones | 342 | 510 |
| Costos | 2.7 % | 4.1 % |
| Habilidad antes de costos | +1.8 % | +1.7 % |
| Habilidad después de costos | −0.9 % | −2.3 % |

**Conclusión:** el criterio 1 se cumple (mejora en los 4 años, +0.59 ± 0.19 puntos) y el 2 no (nota media negativa y 1 de 4 años con habilidad). Hay menos sobreajuste, pero casi toda la mejora viene de pagar 1.3 puntos menos de costos, no de acertar más. No pasa a validación.

**Cuidado:**
- El error de 0.19 sale de comparar 4 promedios anuales. Contando las 20 redes por separado es 0.49, y la mejora queda en 1.2 errores: la evidencia es más débil de lo que sugiere el criterio.
- La habilidad positiva de 2020 viene de una sola red (+14.5 %); otras tres pierden y una queda en cero.
- La habilidad antes de costos (+1.8 ± 0.9 %) está a unos 2 errores de cero: es un indicio débil. Si hay señal, es menor que los costos.
