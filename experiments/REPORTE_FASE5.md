# Reporte de la Fase 5: evaluación honesta

**Pregunta:** ¿puede una red de 243 pesos, evolucionada con un algoritmo genético, ganar dinero en USD/JPY después de costos, en datos que nunca vio, y superar a las referencias?

**Respuesta corta:** no quedó demostrado. La red elegida ganó dinero en los dos periodos que no vio al entrenar, pero en validación no superó a comprar y mantener, su ventaja es menor que el error de medida y el método falla cuando se repite en otros años.

> Proyecto de aprendizaje con datos históricos. No es asesoría financiera.

## La candidata

Es la mejor de las redes entrenadas en velas de 1 hora con 2015–2022 (EXP-004, semilla 1). Se congeló antes de abrir el test. Todos los resultados incluyen spread real, 0.2 pips de deslizamiento por lado e intereses nocturnos.

| | Validación (2023–2024) | Test (2025-01 → 2026-11) |
|---|---|---|
| **Candidata** | **+23.4 %** (Sharpe 1.17) | **+10.4 %** (Sharpe 0.63) |
| Buy & hold | +28.1 % (Sharpe 1.23) | +5.8 % (Sharpe 0.34) |
| Cruce de medias (EMA 20/50) | +4.7 % | −5.7 % |
| Redes al azar, percentil 95 | +1.1 % | −6.5 % |
| Operaciones | 925 | 841 |
| Caída máxima de la candidata | 7.3 % | 12.0 % |
| **¿Cumple todos los criterios?** | **No** (pierde contra buy & hold) | **Sí** |

El error del Sharpe es de ±0.7 en ambos periodos. El plan exigía cumplir los criterios en los dos, y esa regla se escribió antes de ver el test: el resultado **no cuenta como positivo**.

![Ganancia acumulada en el test](EXP-012/equity.png)

## ¿Habilidad o suerte?

El retorno se separa en **marea** (lo que da la posición media por la subida del dólar y sus intereses) y **habilidad** (elegir cuándo entrar y salir, menos los costos).

| | Validación | Test |
|---|---|---|
| Marea | +17.3 % | +4.9 % |
| Habilidad | +6.0 % | +5.5 % |

**A favor:** la habilidad es positiva y parecida en dos periodos distintos, y en el test la red superó a buy & hold en un mercado casi plano.

**En contra:**
- Sumada, la habilidad es de +11.5 puntos con un error de ±15. Es compatible con cero.
- La ventaja sobre buy & hold en el test es de +4.6 ± 11.6 puntos.
- Las 10 mejores operaciones de 841 aportan más que toda la ganancia del test.
- Las otras cuatro redes entrenadas igual quedaron entre −2.3 % y +3.5 % en validación, sin contar intereses.

## ¿Funciona el método?

Una red puede tener suerte; un método debe funcionar repetidamente. En el walk-forward se entrenan redes nuevas y se examinan en el año siguiente (2019 a 2022, 5 semillas por año):

| Experimento | Qué prueba | Nota al entrenar | Nota en el examen | Años con habilidad |
|---|---|---|---|---|
| EXP-002 | M30, 4 años de entrenamiento | +1.9 % | −1.1 % | 1 de 4 |
| EXP-005 | H1 | +2.4 % | −1.2 % | 0 de 4 |
| EXP-010 | H1, con intereses en la nota | +2.5 % | −1.0 % | 1 de 4 |
| EXP-009 | Igual, solo 2 años de entrenamiento | +5.7 % | −2.9 % | 0 de 4 |
| EXP-011 | Igual a EXP-010, red de 83 pesos | +1.6 % | −0.4 % | 1 de 4 |

En los cinco casos la nota es positiva al entrenar y negativa en el examen: **sobreajuste**. La red más pequeña pierde menos porque opera menos y paga menos costos, no porque acierte más.

## Conclusión

1. **No hay evidencia suficiente de habilidad.** El test es un buen resultado para una red, pero el método no lo repite.
2. **Los costos son decisivos.** Antes de costos hay un indicio débil de señal (+1.8 ± 0.9 % por año en EXP-011), menor que los costos (2.7 %).
3. **Datos recientes y redes pequeñas no lo resuelven**, con las entradas y la nota de este proyecto.

**Límites:** un solo par de monedas; los intereses son un modelo, no los de un bróker; y dos años dicen poco: con un Sharpe verdadero de 0.6 harían falta unos 11 años para distinguirlo de cero.

**Qué sigue:** la candidata pasa sin cambios a TradingView y a una cuenta demo, como ejercicio de ingeniería. El forward test dará los primeros datos nuevos después de este reporte.
