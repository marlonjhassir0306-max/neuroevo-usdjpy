# EXP-014: paridad con TradingView (Fase 6.2)

**Hipótesis (escrita antes de comparar):** pasan las 4 pruebas, con la misma posición en cerca del 96 % de las velas.

**Qué cambió:** no entrena nada. `pine/neuroevo_paridad.pine` lleva dentro las respuestas de Python para las 506 velas de noviembre de 2026, y TradingView las compara con las suyas. El mes es del test ya abierto: solo se comparan decisiones, no se mide ninguna ganancia.

Los criterios estaban escritos en `src/neuroevo/parity.py` antes de comparar.

| Prueba (`OANDA:USDJPY`, 1 hora) | Criterio | Resultado | |
|---|---|---|---|
| Velas comparadas | ≥ 200 | 506 de 506 | Pasa |
| 1. Red: error máximo con las mismas entradas | < 0.000001 | 0.000000000 | Pasa |
| 2. Reloj: error máximo en las entradas 13–14 | < 0.001 | 0.00003 | Pasa |
| 3. Precio: peor diferencia mediana en las entradas 1–12 | < 0.05 | 0.018 | Pasa |
| 4. Misma posición | ≥ 90 % | 97.2 % | Pasa |

**Precios:** el cierre de TradingView está en promedio 0.02 pips por encima del precio medio de Dukascopy. El gráfico muestra el precio medio, no el BID, así que no hay que corregir la entrada 16 ni los costos.

**Conclusión:** la traducción a Pine es correcta. La red y el reloj dan lo mismo que en Python; las pocas velas distintas (14 de 506) son compatibles con las pequeñas diferencias de precio entre las dos fuentes.

**Limitaciones:**
- Es un solo mes. En validación, con diferencias de precio simuladas, el parecido variaba de un mes a otro.
- La prueba dice que TradingView ejecuta el mismo modelo, no que el modelo gane.
- `results.json` se transcribió a mano de una captura: la cuenta gratis no exporta los datos.
