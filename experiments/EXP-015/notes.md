# EXP-015: las cuentas de TradingView contra las de Python (Fase 7.1)

> Escrito **antes** de ver la tabla de TradingView.

**Qué se compara:** las operaciones cerradas de febrero a noviembre de 2026, por mes. Son meses del test ya abierto: solo se revisa que las dos plataformas sumen igual, no se cambia ni se vuelve a juzgar el modelo. Sin intereses nocturnos, porque TradingView no los calcula.

**Hipótesis:** el total queda dentro de la tolerancia.

**Criterios:**

| Prueba | Tolerancia | De dónde sale |
|---|---|---|
| Diferencia del total en operaciones | ≤ 15 | 95 % de las repeticiones en validación |
| Diferencia del total en pips | ≤ 622 | igual |
| Operaciones con la misma hora de entrada y salida: diferencia media | < 0.5 pips | Con 10 operaciones, el ruido de precios daría cerca de 0.2 |

La diferencia por mes (95 %: 289 pips) es solo para diagnosticar: con 10 meses, es normal que alguno la supere.

**Cómo se midió la tolerancia:** 100 repeticiones de 2023–2024 con cada precio movido al azar 0.42 pips, la dispersión vista en EXP-014. Con ese ruido la posición coincide en el 97.1 % de las velas, y TradingView dio 97.2 %: la imitación es buena.

**Advertencia:** la tolerancia del total es muy ancha. Una diferencia de precios mínima hace que la red tome algunas operaciones distintas, y unas pocas grandes mueven el total. Esa prueba solo detecta errores graves; la tercera es la que revisa los costos.

**Python, con precios de Dukascopy:** 380 operaciones, 185 aciertos, +146 pips, +$8.51 por cada $1000. El detalle por mes está en `results.json`.

## Rango normal de la prueba en vivo (Puerta 2)

Suma de 6 semanas elegidas al azar entre las 104 de validación, 90 % central: **−$41 a +$61** (−615 a +886 pips), con 41 a 65 operaciones.

---

## Resultado

Pendiente de la captura de TradingView.
