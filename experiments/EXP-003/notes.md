# EXP-003: prueba contra el azar (validación, M30)

**Hipótesis (escrita antes de correr):** la candidata (semilla 3 de EXP-001) supera con facilidad a las redes aleatorias (percentil > 99), pero no a sus copias corridas en el tiempo (percentil cercano a 60).

**Qué cambió:** no entrena nada; compara las campeonas de EXP-001 con dos tipos de rivales.

| Prueba | Media de los rivales | Percentil 95 de los rivales | Candidata (+10.6 %) |
|---|---|---|---|
| A. 1000 redes con pesos aleatorios | −52.1 % | −17.4 % | percentil **99.6** |
| B. 1000 copias corridas en el tiempo | +4.6 % | +21.0 % | percentil **70.5** |

**Conclusión:** la candidata cumple el criterio del plan (A), pero eso solo muestra que opera menos que una red sin entrenar. En B no se detecta habilidad para elegir el momento. No demuestra que no exista: con 2 años la prueba tiene poca potencia.

**Resultado inesperado:** las semillas 2 y 4 quedaron en el percentil 98 de la prueba B. Es, al menos en parte, un defecto de la prueba. Esas redes solo entran en velas volátiles (ATR de ~22 pips contra 15), así que su ruido por operación es 1.4 y 1.7 veces el de sus copias. Con una prueba que conserva sus momentos y sortea solo la dirección, quedan en 96 y 85 sobre el retorno sin costos, y su retorno neto no se distingue de cero (t = 0.4 y 0.3). La candidata no tiene ese problema: su ruido es casi igual al de sus copias. Este análisis se hizo aparte, después de ver el resultado; no está en `results.json`.
