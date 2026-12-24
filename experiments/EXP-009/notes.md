# EXP-009: walk-forward en H1 con 2 años de entrenamiento (ciclo 2)

**Hipótesis (escrita antes de correr):** el mercado cambia tanto que los años viejos estorban, así que entrenar solo con los 2 años anteriores mejora los exámenes. Predicción: mejor nota al entrenar, pero no en los exámenes, y sin habilidad en ningún grupo.

**Qué cambió:** 2 años de entrenamiento en lugar de 4, con los mismos exámenes (2019–2022) y semillas. Se compara con EXP-010, que solo difiere en eso. En ambos, el swap ya entra en la nota y R2 usa k = 4.

| Promedio de 5 semillas (%) | Nota al entrenar, 2 años | 4 años | Nota en el examen, 2 años | 4 años | Habilidad, 2 años | 4 años |
|---|---|---|---|---|---|---|
| 2019 | 7.3 | 3.5 | −2.5 | −1.2 | −6.0 | −2.1 |
| 2020 | 4.0 | 2.3 | −3.5 | −0.5 | −7.5 | +0.6 |
| 2021 | 5.6 | 1.8 | −2.5 | −1.5 | −6.2 | −3.5 |
| 2022 | 5.9 | 2.3 | −2.9 | −0.7 | −8.5 | −4.2 |
| **Media** | **5.7** | **2.5** | **−2.9** | **−1.0** | **−7.0** | **−2.3** |

**Conclusión:** la hipótesis no se confirma. Con 2 años la nota al entrenar es más del doble y la del examen es peor en los 4 años (−1.9 ± 0.5 puntos): sobreajuste. Solo 3 de 20 redes ganan dinero en su examen, y ningún año muestra habilidad.

**Limitación:** este experimento cambia dos cosas a la vez, qué tan recientes son los datos y cuántos hay. Muestra que "pocos y recientes" pierde contra "más y mezclados"; no demuestra que los datos viejos sean tan útiles como los nuevos.
