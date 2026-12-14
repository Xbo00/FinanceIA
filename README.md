<h1 align="center"><img src="docs/icon.svg" width="36" alt=""> FinanceIA</h1>

<p align="center">
  <strong>Explora señales de criptomonedas, ponlas a prueba y simula tu propia cartera.</strong><br>
  Python · Streamlit · scikit-learn · Plotly
</p>

<p align="center">
  <a href="#inicio-rápido">Instalar</a> ·
  <a href="#tu-primera-simulación">Probar la demo</a> ·
  <a href="docs/metodologia.md">Entender el modelo</a> ·
  <a href="#próximos-pasos">Próximos pasos</a> ·
  <a href="CONTRIBUTING.md">Contribuir</a>
</p>

![Panel de FinanceIA con el precio sintético de Bitcoin, sus medias de 30 y 90 días y el acierto del modelo frente a la referencia](docs/panel.png)

**¿Un modelo de aprendizaje automático acierta más que repetir siempre la señal más frecuente?** FinanceIA te permite comprobarlo en seis criptomonedas. Después puedes cambiar las comisiones y observar cuánto habría quedado de la estrategia al final del periodo.

Abre la **demo sin conexión** o consulta cierres diarios de **Yahoo Finance**. La captura muestra precios ficticios. Todas las operaciones se simulan dentro de la aplicación.

## Inicio rápido

Necesitas Python 3.11 o 3.12 y acceso a internet para instalar las dependencias. La demo funciona sin cuenta ni claves de API.

```bash
git clone https://github.com/Xbo00/FinanceIA.git
cd FinanceIA
python -m venv .venv
```

Activa el entorno con `.venv\Scripts\Activate.ps1` en PowerShell o `source .venv/bin/activate` en macOS y Linux. Si tu sistema usa `python3`, úsalo para crear el entorno.

```bash
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Abre [localhost:8501](http://localhost:8501) si el navegador no se abre automáticamente.

## Tu primera simulación

1. Deja **Demo** y **Bitcoin** seleccionados. Activa **Recorrer 2025** para empezar el 1 de enero. El modelo solo recibe los cierres disponibles hasta ese día.
2. En **Cartera**, registra una compra de **0,01 BTC**. Vuelve a **Mercado** y anota la señal.
3. Pulsa **+7 d**. Comprueba cómo cambian el precio y el resultado pendiente. Vende las mismas unidades en **Cartera**.
4. Descarga el historial en CSV. En esta serie ficticia deberías ver dos operaciones, cero BTC en cartera y **12,41 USD** de resultado realizado.

El recorrido, la demo completa y Yahoo Finance mantienen carteras independientes. La cartera manual usa el coste medio y no cobra comisiones. **Guarda el CSV antes de recargar la página**, porque el historial dura lo que dura la sesión.

## Qué puedes investigar

| Vista | Pregunta que puedes responder | Descarga |
| --- | --- | --- |
| **Mercado** | ¿Dónde están el último cierre y las señales respecto a las medias de 30 y 90 días? | Precios diarios |
| **Modelo** | ¿Qué movimientos confunde el modelo y cuántos ejemplos hay de cada clase? | Predicción y clase observada |
| **Backtest** | ¿Cómo cambia la curva de capital al subir la comisión de entrada y salida? | Operaciones cerradas |
| **Cartera** | ¿Qué parte del resultado procede de ventas y cuánto sigue en posiciones abiertas? | Historial de la sesión |

Los seis activos cotizan en USD en el panel. Puedes alternar entre **BTC, ETH, SOL, ADA, BNB y XRP** y elegir un horizonte de **1 a 7 días**. El periodo visible del gráfico solo cambia la vista.

## Cómo se evalúa una señal

Un bosque aleatorio (*Random Forest*) clasifica el movimiento futuro como **Comprar**, **Esperar** o **Vender**. Con un horizonte de tres días, por ejemplo, los cambios entre −3 % y +3 % se etiquetan como *Esperar*.

- **Prueba cronológica.** Se reserva el último 20 % de las filas etiquetadas y se excluyen del entrenamiento las que necesitarían precios de prueba para calcular su objetivo.
- **Último cierre.** Un segundo modelo aprovecha todas las etiquetas ya conocidas. El panel desglosa el peso de cada clase. Si no tienes unidades para vender, la señal de cartera pasa a *Esperar*.
- **Simulación histórica.** La estrategia abre una sola posición cada vez y la cierra al terminar el horizonte. El panel compara su resultado neto con comprar y mantener el activo durante las mismas fechas.

<details>
<summary><strong>Ver la comparación con el mercado en la demo</strong></summary>

![Curvas de capital de la estrategia y el mercado sobre los precios sintéticos de Bitcoin](docs/backtest.png)

En esta ejecución con datos ficticios, el modelo acertó el 36 % de las veces en ambos casos. El coste de las 95 operaciones cambió el resultado.

| Comisión por lado | Retorno neto | Caída máxima |
| --- | ---: | ---: |
| 0,10 % | +3,57 % | −33,71 % |
| 0,25 % | −22,15 % | −45,56 % |

Puedes [repetir el experimento](docs/metodologia.md#5-reproducir-la-comparación) con Bitcoin, un horizonte de un día y la demo completa. Estas cifras corresponden a scikit-learn 1.10.0.

</details>

La simulación supone que se puede operar al cierre que genera la señal y omite el deslizamiento. La [metodología](docs/metodologia.md) detalla las fórmulas, los supuestos y cómo reproducir las métricas desde Python.

## Próximos pasos

Estas son propuestas de desarrollo, abiertas a discusión.

- [ ] **Validación por ventanas temporales.** Repetir la evaluación en varios periodos y publicar la dispersión de los resultados.
- [ ] **Ejecución diferida.** Comparar la entrada al cierre con una entrada posterior y medir el efecto del deslizamiento.
- [ ] **Comparador de modelos.** Evaluar una regresión logística y el bosque sobre las mismas fechas, clases y costes.

Para proponer un cambio, consulta la [guía de contribución](CONTRIBUTING.md) o abre una [incidencia](https://github.com/Xbo00/FinanceIA/issues).
