# Asistente Financiero Agéntico

MVP local de asistencia presupuestaria para usuarios de billeteras virtuales. Clasifica egresos ficticios mediante un modelo supervisado, compara dos meses y propone límites explicables. La persona usuaria acepta o rechaza cada propuesta. Los límites se guardan en SQLite con su historial de decisiones. Permite monitorear su consumo, visualizar gráficos y corregir categorías con trazabilidad. También proyecta el gasto al cierre del mes, detecta importes inusuales, adapta sugerencias a las decisiones y permite crear metas de ahorro con aportes simulados. Incorpora balance mensual, conversación en español, presupuestos manuales, simulador, filtros y exportación PDF/Excel.

## Ejecución local

Requisitos: Python 3.11 (entorno verificado con 3.11.15). En macOS/Linux, desde la raíz del repositorio:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Si ya existe `.venv` con las dependencias instaladas, activarlo y ejecutar directamente `python app.py`.

Abrir [http://127.0.0.1:5000](http://127.0.0.1:5000). Para usar otro puerto: `PORT=5001 python app.py`. En Windows, activar con `.venv\Scripts\activate` tras crear el entorno.

1. Ingresar al ejemplo con **Usar datos de ejemplo** o cargar `data/movimientos_demo.csv`.
2. Revisar la clasificación y comparar octubre con noviembre de 2026. Delivery aumenta de $ 60.000 a $ 96.000.
3. Aceptar las propuestas de Delivery ($ 76.800) y Ocio ($ 44.800) para diciembre de 2026. También se puede rechazar cualquiera para probar la aprobación explícita.
4. Seleccionar **Cargar ejemplo de diciembre** o importar `data/movimientos_seguimiento.csv`. Delivery registra $ 65.000 (84,6 % del límite) y Ocio $ 52.000 (116,1 %). Si ambos límites están aprobados, aparecen una alerta de proximidad y otra de exceso.
5. Elegir un período en el dashboard o pulsar una barra del gráfico mensual. Revisar distribución por categoría, evolución de gastos y movimientos corregidos.
6. En el detalle de clasificación, elegir otra categoría para un movimiento y pulsar **Guardar**. El análisis, los gráficos del mes vigente y las alertas se actualizan; el historial conserva la decisión y la predicción original.
7. En **Inteligencia financiera**, revisar la estimación de gasto mensual y elegir una fecha de corte válida (desde el último movimiento cargado hasta el fin del mes). Si aceptaste Delivery y rechazaste Ocio, en diciembre verás recomendaciones diferentes para cada categoría.
8. Cargar **Cargar ejemplo de enero** o `data/movimientos_enero.csv`. Contiene un gasto de ocio de $ 150.000 del 16/01/2027 que Isolation Forest detecta como atípico (mediana histórica $ 13.000).
9. Crear una meta de ahorro de $ 100.000 y registrar un aporte manual de $ 25.000. El avance se muestra al 25 % y queda auditado en SQLite.

### Demostración de balance y nuevas herramientas

10. Cargar **Cargar ejemplo con ingresos** o importar `data/movimientos_balance.csv`. En febrero de 2027 se registran $ 650.000 de ingresos y $ 420.000 de egresos: balance de $ 230.000 y capacidad potencial de ahorro de $ 230.000 (35,4 % sobre ingresos).
11. En **Asistente**, preguntar «¿Cuál es mi balance en febrero?» o «¿Cuánto ahorraría si reduzco delivery un 20 %?». El ahorro potencial de la segunda consulta es $ 16.000. Se admiten preguntas sobre gastos, ingresos, presupuestos, proyección, anomalías y metas, y continuaciones contextuales.
12. En **Presupuestos**, crear un límite de Delivery para febrero de $ 70.000. El consumo real de $ 80.000 genera una alerta de exceso. Editarlo a $ 90.000 o eliminarlo con confirmación. El historial registra los cambios.
13. En **Simulador**, reducir Delivery un 20 % y Ocio un 10 %. El gasto hipotético baja a $ 400.500, con una reducción de $ 19.500 y un balance proyectado de $ 249.500 sobre los datos cargados.
14. En **Movimientos**, combinar texto, fechas, categoría, tipo e importe mínimo/máximo. Por ejemplo, buscar «sueldo» con tipo Ingreso devuelve $ 600.000 en un movimiento.
15. En el dashboard, seleccionar el mes y pulsar **Descargar PDF** o **Descargar Excel**. Ambos incluyen balance, distribución y presupuestos. Excel incluye además el detalle de los movimientos.

Cada CSV constituye la fotografía de los meses que contiene: una nueva importación reemplaza los movimientos vigentes de esos meses y conserva los demás. Repetir el mismo archivo no duplica las cifras y conserva sus correcciones. El seguimiento usa las categorías vigentes del último archivo de cada mes. Si no hay movimientos del mes objetivo, el límite figura sin datos. Las alertas aparecen dentro de la aplicación desde el 80 %, al alcanzar exactamente el 100 % y al superarlo.

El CSV debe estar en UTF-8 y contener `fecha` (AAAA-MM-DD), `descripcion` (hasta 200 caracteres) e `importe` (positivo en ARS, punto decimal y hasta dos decimales). Opcionalmente se admite la columna `tipo` con valores `ingreso` o `egreso`. El formato anterior sigue funcionando como archivo de egresos. En ese caso los ingresos, el balance y la capacidad de ahorro se muestran como desconocidos. Admite hasta 5.000 registros y 2 MB. El conjunto de entrenamiento y el de evaluación tienen etiquetas; el CSV de demostración no.

## Notebook, verificación y resultados

```bash
python -m unittest discover -s tests -v
python evaluate.py
jupyter notebook notebooks/01_asistente_financiero.ipynb
```

El notebook reproduce entrenamiento, evaluación, matriz de confusión, seguimiento, anomalías, pronósticos, balance, simulación y consultas con el mismo código que usa la web. Ejecutar sus celdas en orden. `python evaluate.py` genera `docs/resultados.json` con métricas y tiempos de máquina, por lo que los tiempos varían entre ejecuciones. Los CSV sintéticos pueden regenerarse con `python -c "from pathlib import Path; from finance_assistant.data import create_data; create_data(Path('data'))"`.

## Diseño y funcionamiento

- `finance_assistant/data.py`: validación del CSV y generación de datos sintéticos reproducibles.
- `finance_assistant/model.py`: TF-IDF de unigramas/bigramas y regresión logística multiclase. Normaliza acentos y números. Las predicciones con confianza inferior a 0,45 se abstienen. Los comercios de evaluación están reservados al entrenar.
- `finance_assistant/analysis.py`: agrega importes en centavos enteros. Compara los dos últimos meses disponibles y propone límites si son consecutivos, existe gasto previo y aumenta al menos 20 % y $ 1.000. La meta es el mayor valor entre el gasto previo y el 80 % del gasto actual; no promete ningún ahorro real.
- `finance_assistant/dashboard.py`: indicadores del mes, distribución, evolución de hasta 12 meses y seguimiento de presupuestos con alertas calculadas sobre las fotografías vigentes.
- `finance_assistant/insights.py`: Isolation Forest sobre el logaritmo del cociente entre importe y mediana histórica por categoría (hasta seis meses anteriores, al menos 8 movimientos); usa 64 árboles, semilla 42 y contaminación 0,10. Una alerta alta del modelo exige además un importe ≥ 1,5× de la mediana. La regla complementaria ≥ 3× identifica importes extremos incluso si el modelo no los marca. La proyección ajusta una regresión lineal a los gastos diarios acumulados por categoría y suma la pendiente positiva por los días restantes al gasto observado. Exige al menos 7 días y 3 fechas con movimientos. La personalización prioriza límites aprobados en riesgo, incrementos frente al histórico y decisiones anteriores, y respeta rechazos.
- `finance_assistant/storage.py`: SQLite, persistencia de análisis, fotografías mensuales, correcciones, decisiones, límites, metas de ahorro y aportes idempotentes. Las correcciones recalculan propuestas del archivo sin modificar montos aprobados. Cada decisión se vincula a la revisión del análisis que la persona visualizó y conserva su propuesta original; los formularios obsoletos se rechazan. La primera decisión de una categoría por archivo se conserva, incluso si se recalcula el importe sugerido.
- `finance_assistant/finance.py`: filtros combinables y simulaciones por categoría con redondeo a centavos.
- `finance_assistant/conversation.py`: reconocimiento local de intenciones y entidades en español, contexto de conversación y consultas de solo lectura.
- `finance_assistant/reports.py`: generación de PDF con ReportLab y de Excel con openpyxl a partir del mes seleccionado.
- `app.py`, `templates/` y `static/`: interfaz web Flask. Las decisiones se verifican del lado servidor y requieren token CSRF.
- `tests/`: 28 pruebas sobre clasificación, CSV, aprobación, alertas, fotografías mensuales, correcciones, migración, detección de anomalías, pronóstico, personalización, ahorro, CSRF, aislamiento entre sesiones, balance, presupuesto manual, conversación, simulación, filtros y exportación.

## Alcance y uso responsable

Utilizar exclusivamente datos ficticios. Los importes positivos se interpretan según el tipo de movimiento. El saldo y la capacidad potencial de ahorro se calculan sobre los ingresos y egresos registrados; el saldo de una cuenta bancaria puede ser diferente. No se contemplan moneda extranjera, transferencias ni reembolsos. El asistente conversacional usa reglas locales de reconocimiento de intenciones, con respuestas construidas sobre los cálculos del sistema y un conjunto definido de preguntas en español. Funciona sin claves de API. Las cifras se calculan sobre los registros cargados y las fechas no garantizan que un mes esté completo. Las correcciones son por movimiento y se auditan, sin reentrenar automáticamente el modelo. La confianza mostrada continúa siendo la predicción original y se excluyen los movimientos corregidos del promedio de las nuevas recomendaciones. El umbral de confianza y la regla de presupuesto son parámetros heurísticos del MVP. Las probabilidades del clasificador se muestran como confianza estimada; requieren calibración y validación con usuarios reales para un uso operativo. La evaluación utiliza datos sintéticos y comercios reservados; no permite extrapolar el rendimiento a movimientos reales.

El pronóstico es una extrapolación estimada basada en la cobertura declarada desde el día 1 y puede cambiar al ingresar datos. Isolation Forest identifica importes altos relativos al historial; una alerta no constituye evidencia de fraude. La evaluación de enero es un escenario sintético con una única anomalía conocida. Las metas de ahorro requieren aportes explícitos simulados; esos registros son independientes de los egresos y de un saldo bancario real.

La aplicación se ejecuta en localhost. Los resúmenes de movimientos ficticios, decisiones y límites quedan en `instance/finance.sqlite3`, excluido de Git; la cookie firmada identifica la sesión y la clave queda en `instance/secret.key`. Las sesiones del navegador aíslan los datos en esta demo, pero son insuficientes como autenticación en producción. Configurar autenticación, autorización, cifrado, gestión de secretos, monitoreo y cumplimiento aplicable antes de integrar una billetera real. La integración y cualquier operación monetaria son mejoras futuras.

## Documentación y herramientas

El informe académico se encuentra en `docs/` y sigue las cinco fases de la hoja de ruta. Se utilizó Codex (IA generativa) como asistencia de desarrollo y documentación, Python, scikit-learn, Jupyter, Flask, SQLite, ReportLab, openpyxl y Git. NotebookLM se mencionó en la planificación como herramienta de consulta de material. Las fuentes de la cátedra se consultaron a través de Google Drive y se registran en el informe.
