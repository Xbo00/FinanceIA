# Contribuir a FinanceIA

Para reproducir el panel, sigue el [inicio rápido](README.md#inicio-rápido). Desde la raíz del proyecto y con el entorno virtual activo, instala las herramientas de desarrollo y ejecuta las comprobaciones.

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m ruff format --check .
python -m unittest discover -s tests -v
```

Las pruebas funcionan sin conexión a Yahoo Finance. Los casos con precios descargados usan respuestas simuladas.

## Dónde hacer un cambio

| Área | Código | Pruebas |
| --- | --- | --- |
| Precios, calendario UTC y demo | [data.py](financeia/data.py) | [test_data.py](tests/test_data.py) |
| Indicadores, etiquetas y simulación | [model.py](financeia/model.py) | [test_model.py](tests/test_model.py) |
| Coste medio e historial | [portfolio.py](financeia/portfolio.py) | [test_portfolio.py](tests/test_portfolio.py) |
| Panel y gráficos | [main.py](main.py), [ui.py](financeia/ui.py), [charts.py](financeia/charts.py) | [test_app.py](tests/test_app.py) |

## Cómo presentar una propuesta

- Explica qué resultado esperabas, qué ocurrió y cómo repetirlo. Indica el activo, la fuente, el horizonte y la comisión. Para la demo por pasos, añade la fecha visible.
- Si cambias el modelo, muestra la comparación con la clase mayoritaria usando las mismas fechas. Incluye una prueba que descarte el uso de cierres futuros en entrenamiento.
- Si cambias la interfaz, comprueba los anchos de escritorio y móvil. Usa datos de la demo en las capturas para que cualquiera pueda reproducirlas.
- Si modificas una regla de cálculo, actualiza la [metodología](docs/metodologia.md) y añade un ejemplo pequeño con un resultado verificable.
