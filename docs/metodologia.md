# Cómo calcula FinanceIA sus resultados

[Volver al panel y a la instalación](../README.md)

## 1. Los cierres que recibe el modelo

La [capa de datos](../financeia/data.py) entrega una fila por día, ordenada por fecha UTC, con un precio de cierre positivo y finito en USD.

- **Demo** genera una serie por activo con semilla fija. Simula cambios de tendencia y volatilidad entre el 1 de enero de 2022 y el 31 de diciembre de 2025. En el recorrido, el panel corta la serie en la fecha elegida antes de calcular los indicadores, entrenar o exportar los precios.
- **Yahoo Finance** solicita hasta cuatro años a través de `yfinance`. Se excluye el día UTC en curso y se conserva el último precio válido de cada fecha. Si faltan días, solo se utiliza el tramo continuo más reciente. Así, avanzar tres filas equivale a avanzar tres días. El panel avisa si faltan cierres recientes y permite renovar la caché de una hora.

El análisis requiere al menos 209 cierres consecutivos y dos clases distintas en el tramo de entrenamiento. Si falla la descarga, la aplicación muestra el error y deja que el usuario elija la demo.

## 2. Del precio a la clase

El [modelo](../financeia/model.py) recibe cinco variables calculadas hasta el cierre de cada día. Utiliza las medias de 7, 30 y 90 días, la desviación estándar muestral de los últimos 7 precios y la diferencia entre las medias de 30 y 90 días. La media más larga requiere descartar las primeras 89 filas.

Para un horizonte de `h` días, el cambio observado se calcula como `(precio[t+h] − precio[t]) / precio[t]`.

| Cambio observado | Etiqueta |
| --- | --- |
| Mayor que `0,01 × h` | Comprar |
| Entre `−0,01 × h` y `0,01 × h`, ambos incluidos | Esperar |
| Menor que `−0,01 × h` | Vender |

El margen es una regla fija. Al modificar el horizonte cambian tanto el día de comparación como el umbral. Las últimas `h` filas aún no tienen etiqueta conocida.

## 3. Dos ajustes con funciones distintas

El clasificador tiene 200 árboles, profundidad máxima 5 y semilla 42.

**Para medir el acierto**, se ordenan las filas etiquetadas y se fija el corte en la parte entera de `0,8 × N`. Se omiten las `h` filas inmediatamente anteriores al corte. De este modo, hasta el último precio usado para etiquetar el entrenamiento precede al primer cierre de prueba. El bosque se mantiene fijo durante toda la prueba.

**Para generar la última señal**, se ajusta otro bosque con todas las etiquetas conocidas y se aplican los indicadores del cierre más reciente. El gráfico muestra señales solo en el tramo de prueba y en el último cierre. Los pesos de las clases proceden de `predict_proba` y no se han calibrado.

### Ejemplo con Bitcoin en la demo completa a un día

| Etapa | Filas |
| --- | ---: |
| Cierres simulados | 1.461 |
| Con indicadores completos | 1.372 |
| Con objetivo conocido | 1.371 |
| Entrenamiento para evaluar | 1.095 |
| Separación temporal | 1 |
| Prueba | 275 |

La **referencia** repite la clase más frecuente del entrenamiento. El **acierto** es la proporción de predicciones correctas. Para cada clase, la **precisión** mide qué fracción de sus predicciones fue correcta y la **sensibilidad** qué fracción de sus casos reales se detectó. **F1** es su media armónica. Las divisiones sin denominador se muestran como cero.

Las etiquetas de días próximos pueden compartir precios futuros cuando el horizonte supera un día. Además, repetir ajustes después de consultar la prueba reduce su utilidad para estimar resultados en periodos nuevos.

## 4. Capital, costes y riesgo

Ambas curvas empiezan con 100 unidades antes de comisiones. El primer día coincide con la primera predicción de prueba. El último incluye los `h` días necesarios para liquidar una posible entrada en la última predicción.

1. Cuando hay efectivo y aparece *Comprar*, se invierte todo el capital al cierre. *Esperar* y *Vender* mantienen el efectivo.
2. La posición permanece abierta `h` días. Se ignoran las señales intermedias. Se permite volver a entrar en el cierre de salida y en ese caso se cobran ambos costes.
3. Si la comisión por lado es `c` en forma decimal, el capital se multiplica por `(salida / entrada) × (1 − c)²`. Un 0,10 % equivale a `c = 0,001`.
4. La caída máxima es el mínimo de `capital / máximo acumulado − 1`, incluyendo el capital inicial. El mercado se valora como `100 × precio / precio inicial`, sin comisiones.

El backtest no contempla órdenes parciales, financiación ni deslizamiento. Operar al mismo cierre empleado para calcular los indicadores es un supuesto idealizado. La cartera manual es independiente y permite ventas parciales al coste medio ponderado.

## 5. Reproducir la comparación

Ejecuta este ejemplo desde la raíz con las dependencias instaladas. La demo usa siempre la misma serie. Los resultados del clasificador pueden variar entre versiones de scikit-learn.

```python
from financeia.data import demo_data
from financeia.model import analyze_market

prices = demo_data("BTC-USD")
for fee in (10, 25):
    result = analyze_market(prices, prediction_days=1, fee_bps=fee)
    print(
        f"{fee} puntos básicos por lado",
        f"{result['accuracy']:.2f} % de acierto",
        f"{result['strategy_return']:.2f} % de retorno neto",
        f"{result['max_drawdown']:.2f} % de caída máxima",
    )
```

La comisión afecta al capital del backtest. No interviene en las etiquetas ni en la predicción. Para revisar una operación concreta, consulta `result["trades"]` y compara sus fechas con `result["test_eval"]`.
