# ¿Quién dejará de pagar? Anticipar el impago de los hogares españoles un año antes

Trabajo Final del Máster de Data Science con IA de BIG School, proyecto 1 (modelización predictiva y métricas de negocio). Antonio Luis Pérez, noviembre de 2026.

![A cuántos de los que van a dejar de pagar se llega](reports/figures/04_curva_captura.png)

**En una frase.** Con los datos oficiales del INE, que siguen a los mismos hogares año tras año, este proyecto predice qué hogares que hoy pagan todo a tiempo se retrasarán el año que viene en la hipoteca, el alquiler, las facturas o un préstamo. **Avisando al 10 % de hogares con más riesgo se llega al 42 % de los que van a dejar de pagar**, frente al 29 % con la pregunta de si llegan a fin de mes y al 20 % con el criterio de renta baja. En una cartera de 100.000 hogares, un programa de prevención guiado por el modelo dejaría unos 347.000 € al año con los supuestos base, el doble que con la regla.

| | |
|---|---|
| Datos | Encuesta de Condiciones de Vida del INE, ficheros longitudinales 2019-2025, 48.107 hogares |
| Casos para aprender | 77.569 hogares al día en un año, de los que 3.866 (5,0 %) se retrasan al año siguiente |
| Prueba final | Transición 2024 a 2025, que el modelo nunca vio, 18.256 hogares y 914 impagos |
| Modelo final | Regresión logística sin la variable sexo, ROC-AUC 0,79 y PR-AUC 0,21 en la prueba |
| Captura avisando al 10 % | 42 % de los futuros impagos (el azar llega al 10 %) |
| Calibración | En el 10 % de más riesgo predice un 21,5 % de impago y se retrasa el 21,1 % |

## 1. El problema

La morosidad de la banca española está en mínimos de 17 años, un 2,84 % en octubre de 2025, y la de las hipotecas bajó al 1,95 % en el tercer trimestre ([elDiario.es](https://www.eldiario.es/economia/morosidad-banca-cae-2-8-tasa-baja-burbuja-ladrillo_1_12870918.html), [idealista](https://www.idealista.com/news/etiquetas/estadisticas-banco-de-espana)). Pero eso mide préstamos que ya se han dado por perdidos. Por debajo, en los hogares, la foto es otra. En 2025 el 8,5 % de la población llegaba a fin de mes con mucha dificultad y el 36,4 % no podía afrontar un gasto imprevisto ([INE, ECV 2025](https://ine.es/dyngs/Prensa/ECV2025.htm)). Y cuando el impago llega, sale caro. En el alquiler, la deuda media de un inquilino moroso fue de 8.489 € en 2025 ([Observatorio del Alquiler vía Brains RE](https://brainsre.news/morosidad-alquileres-alcanza-8490-euros-media-2025/)).

Un banco, una financiera, una comercializadora de luz o los servicios sociales tienen la misma pregunta. **¿Quién de los que hoy pagan bien va a dejar de hacerlo?** Si se sabe antes, se puede ofrecer un plan de pagos, una renegociación o una ayuda cuando todavía es barato. Si se espera al impago, ya es recobro.

Es un problema de **clasificación binaria**. Para cada hogar al día en el año t, el modelo da una probabilidad de que se retrase en algún pago en el año t+1. Se usa una probabilidad y no un sí o un no porque lo que necesita quien actúa es una lista ordenada por riesgo, para decidir hasta dónde llegar según su presupuesto.

## 2. Los datos

| Fuente | Qué aporta |
|---|---|
| [Encuesta de Condiciones de Vida (ECV), INE](https://www.ine.es/dyngs/INEbase/es/operacion.htm?c=Estadistica_C&cid=1254736176807&menu=resultados&secc=1254736195153&idp=1254735976608), ficheros longitudinales 2019-2022, 2020-2023, 2021-2024 y 2022-2025 | Microdatos anonimizados de descarga libre citando al INE. Siguen a cada hogar hasta cuatro años seguidos con su renta, trabajo, vivienda, privaciones, salud y si se ha retrasado en pagos |

La ECV es la versión española de la encuesta europea EU-SILC. Pregunta cada año si en los últimos 12 meses el hogar se ha retrasado en el pago de la hipoteca o el alquiler (HS011), de las facturas de luz, agua o gas (HS021), o de compras a plazos y otros préstamos (HS031).

Lo que hay que saber antes de creerse nada.
- **No son impagos bancarios.** Los datos de préstamos impagados de los bancos (la CIRBE del Banco de España) son confidenciales. Lo que mide la ECV es si el propio hogar dice haberse retrasado. Es lo más cercano y fiable que existe en abierto para España, y cubre más que el crédito, porque incluye alquiler y facturas.
- **Es una encuesta.** Las respuestas son declaradas y la muestra no está ponderada en este trabajo, así que los porcentajes son de la muestra y no estimaciones oficiales para toda España. Además, los hogares que siguen varios años en la encuesta suelen ser algo más estables, por lo que las tasas pueden quedar por debajo de las oficiales.
- **Cuatro ficheros que se solapan.** Cada fichero longitudinal cubre cuatro años y el mismo hogar aparece en varios. Se comprobó que el identificador es el mismo (en los 75.552 registros repetidos coinciden la tenencia y el retraso en facturas, y la renta solo cambia por las revisiones del INE) y se usa la última publicación de cada registro. Quedan 137.484 registros hogar-año.

![Contexto](reports/figures/01_contexto.png)

## 3. Preparación y variables

La unidad es **un hogar observado dos años seguidos**. Todo lo que el modelo usa se mide en el año t y el objetivo en t+1, así que nunca ve información del futuro. Se juntan 86.837 transiciones de un año al siguiente.

El problema se plantea solo con los **77.569 hogares que en el año t iban al día** en todos sus pagos. De ellos, 3.866 (el 5,0 %) se retrasan al año siguiente. Los que ya están en impago se quedan fuera a propósito (ver la segunda trampa).

| Grupo | Variables | Cómo se construyen |
|---|---|---|
| Renta | renta del hogar, renta por unidad de consumo, peso de las ayudas, si cobra ayuda familiar, de vivienda o contra la exclusión | Escala de la OCDE modificada (1 el primer adulto, 0,5 el resto y 0,3 los menores de 14) |
| Vivienda | régimen (propiedad con o sin hipoteca, alquiler de mercado o reducido, cesión), coste mensual, peso del coste en la renta, intereses de hipoteca, habitaciones por persona | El peso del coste es el gasto de vivienda de 12 meses entre la renta |
| Dificultades | cómo llega a fin de mes (seis niveles), si puede afrontar un imprevisto, siete privaciones materiales, carga de los préstamos | Preguntas directas de la encuesta |
| Trabajo | personas que trabajan, en paro, jubiladas o incapacitadas, contratos temporales, intensidad de trabajo, prestación por desempleo | Fichero de personas agregado por hogar |
| Persona de referencia | edad, estudios, actividad, contrato temporal, salud | La primera responsable de la vivienda según el INE |
| Cambios | cambio de renta, si perdió un empleo, si hay más parados, si le cuesta más llegar a fin de mes y si se retrasó el año anterior | Comparando con t-1 cuando el hogar ya estaba en la muestra. Si no, quedan vacíos |
| Territorio | comunidad autónoma y grado de urbanización | Fichero básico del hogar |

![Fin de mes y paro](reports/figures/02_fin_de_mes_y_paro.png)

La primera señal ya es clara. De los hogares al día que dicen llegar a fin de mes con mucha dificultad, el 16,7 % se retrasa al año siguiente. De los que llegan con mucha facilidad, el 0,8 %.

## 4. Modelos y dos trampas

Se comparan dos reglas sin modelo y cuatro modelos.

1. **Regla de fin de mes.** Ordenar por lo difícil que le resulta al hogar llegar a fin de mes. Es una sola pregunta y cualquiera la puede hacer.
2. **Regla de renta.** Estar por debajo del umbral de pobreza (60 % de la mediana de renta por unidad de consumo). Es como se reparten muchas ayudas.
3. **Regresión logística**, la referencia en riesgo de crédito porque cada variable tiene un efecto que se puede explicar.
4. **Random Forest** y **LightGBM**, para comprobar si la no linealidad aporta algo.
5. **Regresión logística sin la variable sexo**, porque en crédito no se puede discriminar por sexo.

La validación copia lo que pasaría en la realidad. Los modelos se ajustan con las transiciones que empiezan entre 2019 y 2023, con **validación cruzada agrupada por hogar** (5 particiones). Y se prueban una sola vez en la **transición 2024 a 2025**, que no se tocó hasta el final.

Las métricas se eligen porque solo un 5 % de los hogares cae en impago. El **ROC-AUC** mide si el modelo ordena bien a los hogares. El **PR-AUC** mide la precisión en una clase rara (el azar daría 0,05). El **Brier** mide si las probabilidades son creíbles. Y la **captura** al avisar al 10 % o al 20 % de hogares de más riesgo es la que entiende el negocio.

| Modelo (prueba 2024-2025) | ROC-AUC | PR-AUC | Brier | Captura al 10 % | Captura al 20 % |
|---|---|---|---|---|---|
| Regla, renta bajo el umbral de pobreza | 0,646 | 0,079 | | 20 % | 35 % |
| Regla, llega a fin de mes con dificultad | 0,722 | 0,111 | | 29 % | 46 % |
| Random Forest | 0,788 | 0,199 | 0,044 | 41 % | 60 % |
| LightGBM | 0,789 | 0,195 | 0,044 | 42 % | 60 % |
| Regresión logística | 0,789 | 0,212 | 0,043 | 42 % | 61 % |
| **Regresión logística sin sexo** | **0,790** | **0,212** | **0,043** | **42 %** | **61 %** |

![Modelos y trampas](reports/figures/03_modelos.png)

**El modelo más sencillo empata con los complejos**, y en riesgo de crédito eso es una ventaja. Se puede explicar a un cliente o a un supervisor por qué tiene la nota que tiene. Quitar el sexo no cuesta nada (0,790 frente a 0,789), así que **el modelo final es la regresión logística sin sexo**.

### Las dos trampas

**Trampa 1, que el mismo hogar esté en entrenamiento y en prueba.** Un hogar aparece en hasta tres transiciones. Con validación aleatoria podría estar a la vez en los dos lados y el modelo lo reconocería. Se midió y aquí no pasa: 0,790 con validación aleatoria frente a 0,791 agrupando por hogar. El objetivo cambia de un año a otro, así que reconocer al hogar no ayuda. Aun así, todo se valida agrupando y con un año de prueba aparte.

**Trampa 2, meter a los que ya están en impago.** Si el problema incluye a todos los hogares y se usa el retraso de este año como variable, el ROC-AUC sube a 0,88 y el PR-AUC a 0,54. Parece un modelo mucho mejor, pero casi todo lo que acierta es que quien ya se retrasa se seguirá retrasando, algo que no necesita un modelo. La pregunta útil es anticipar a quien hoy paga, y ahí el honesto es 0,79.

## 5. Qué empuja a un hogar a dejar de pagar

En un modelo lineal los valores SHAP exactos son el coeficiente por la distancia a la media, en la escala del logaritmo de las probabilidades. Se suman por variable original y se comparan con los SHAP de LightGBM (TreeSHAP nativo, `pred_contrib=True`). **Los dos modelos coinciden en los tres primeros**, cómo llega el hogar a fin de mes, si vive de alquiler o en propiedad, y si puede afrontar un imprevisto.

![Importancia](reports/figures/05_importancia.png)

![Efectos](reports/figures/06_efectos.png)

- **La sensación del propio hogar es la mejor alarma.** Cada escalón hacia "con mucha dificultad" multiplica por 1,37 las probabilidades de impago. Entre los extremos, el impago real va del 18,6 % al 1,1 %.
- **No poder afrontar un imprevisto** las multiplica por 1,65, incluso descontando la renta.
- **La vivienda pesa más que la renta.** Quien vive de alquiler cae en impago cuatro veces más que quien tiene la casa pagada (11,2 % frente a 2,6 %). Cuando la vivienda se come más del 40 % de la renta, el impago es del 11 %, frente al 2,7 % cuando se lleva menos del 10 %.
- **El paro.** Con una persona en paro el impago se duplica (8,7 % frente a 4,3 %) y con dos o más se triplica (14,4 %).
- **La memoria.** Un hogar que se retrasó el año anterior y ahora va al día tiene unas probabilidades cuatro veces mayores (25 % de impago frente al 3,4 %).
- **La renta importa, pero menos de lo que se cree.** Del 20 % más pobre al 20 % más rico el impago pasa del 8,8 % al 2,0 %, una diferencia menor que la que marca la pregunta de fin de mes. Por eso la regla de renta es la peor.

Un caso concreto lo pone en su sitio. El hogar de más riesgo con renta por encima de la mediana tenía hipoteca, tres miembros, ningún parado y decía llegar a fin de mes con dificultad. Lo que más subía su riesgo era haberse retrasado el año anterior, seguido de la dificultad para llegar a fin de mes, no poder afrontar un imprevisto y la carga de sus préstamos. El modelo le daba un 59 %. Al año siguiente pagó. Una probabilidad del 59 % no es un 100 %, y por eso el modelo se usa para ordenar a quién llamar, no para juzgar a nadie.

## 6. Del modelo a euros

### Paso 1. Probabilidades en las que se puede confiar

![Calibración](reports/figures/08_calibracion.png)

Antes de traducir nada a euros hay que comprobar que las probabilidades se cumplen. En la prueba 2024-2025, el 10 % de hogares de más riesgo tenía un riesgo predicho del 21,5 % y se retrasó el 21,1 %. El 10 % de menos riesgo, 0,6 % predicho y 0,8 % real. No hace falta recalibrar.

### Paso 2. A cuántos se llega

Una entidad no puede llamar a todos sus clientes. Si contacta al 10 % de más riesgo según el modelo, llega al **42 %** de los que van a dejar de pagar. Con la regla de fin de mes llegaría al 29 %, con la renta al 20 % y al azar al 10 %. Contactando al 20 %, el modelo llega al 61 %, frente al 46 % y al 35 % de las reglas. **Con el mismo esfuerzo, el modelo encuentra 1,5 veces más futuros impagos que la mejor regla y el doble que el criterio de renta.**

### Paso 3. Cuándo sale a cuenta

Contactar a un hogar cuesta dinero. Compensa si lo que se evita por cada impago alcanzado (pérdida por impago × eficacia de la prevención) supera el coste del contacto dividido por la precisión. Con un coste de 25 € por contacto y avisando al 10 %:

| Estrategia | Precisión al 10 % | Pérdida evitada necesaria por impago alcanzado |
|---|---|---|
| **Modelo** | **21 %** | **118 €** |
| Regla, fin de mes | 14 % | 175 € |
| Regla, umbral de pobreza | 10 % | 251 € |
| Al azar | 5 % | 499 € |

Es una cuenta que no depende de supuestos difíciles. **Con el modelo, la prevención sale rentable con la cuarta parte de pérdida evitada que llamando al azar.**

### Paso 4. Un escenario en euros

![Negocio](reports/figures/07_negocio.png)

Una cartera de 100.000 hogares al día, con estos supuestos (todos en `src/config.py`).
- **Coste por contacto, 25 €.** Llamada, gestión y revisión del caso.
- **Pérdida por impago, 900 €.** Recobro, quitas y coste financiero. Es prudente frente a los 8.489 € de deuda media de un inquilino moroso.
- **Eficacia de la prevención, 30 %.** La única evidencia experimental que he encontrado, un ensayo aleatorio con créditos digitales, mide que ofrecer un plan de pagos aumentó un 41 % la probabilidad de saldar la deuda ([IPA](https://poverty-action.org/helping-borrowers-recover-loan-default-evidence-digital-credit-sub-saharan-africa)). Por eso el 30 % se trata como supuesto y se prueba entre el 15 % y el 50 %.

Avisando al 10 %, el programa deja **321.000 €** al año con el modelo, 136.000 € con la regla de fin de mes y pierde 115.000 € al azar. **El óptimo está en avisar al 18 %, con 347.000 € al año**, el doble que el mejor resultado de la regla (165.000 €).

| Escenario | % óptimo a contactar | Beneficio con el modelo | Beneficio con la regla de fin de mes |
|---|---|---|---|
| Base | 18 % | 347.000 € | 165.000 € |
| Contacto a 10 € | 32 % | 692.000 € | 601.000 € |
| Contacto a 50 € | 4 % | 122.000 € | 9.000 € |
| Eficacia del 15 % | 4 % | 61.000 € | 5.000 € |
| Eficacia del 50 % | 29 % | 902.000 € | 684.000 € |
| Pérdida de 500 € | 6 % | 83.000 € | 13.000 € |
| Pérdida de 2.000 € | 32 % | 1.448.000 € | 1.229.000 € |

En todos los escenarios gana el modelo, y **en los pesimistas es la diferencia entre un programa que se paga solo y uno que apenas cubre costes**.

### Paso 5. La misma cuenta para una política pública

Muchas ayudas se reparten por renta. Si una administración pudiera atender al 20 % de los hogares, con el criterio de renta llegaría al 35 % de los que van a caer en impago y con el modelo al 61 %. Son 26 de cada 100 hogares en riesgo más con el mismo presupuesto, sin pedir datos distintos de los que ya recoge una encuesta o una solicitud de ayuda.

## 7. ¿Funciona igual para todos?

![Por comunidad](reports/figures/09_por_comunidad.png)

- **Por régimen de vivienda** el ROC-AUC va de 0,73 a 0,76 y el riesgo medio predicho se parece al real en todos (en alquiler de mercado, 10,8 % predicho y 11,2 % real).
- **Por comunidad autónoma** va de 0,70 en Galicia a 0,84 en Baleares, Asturias, La Rioja y Canarias. La comunidad entra en el modelo, así que las diferencias de nivel se recogen, aunque en la Comunidad Valenciana sobrestima algo el riesgo (5,2 % frente al 3,6 %) y en Aragón lo subestima (3,0 % frente al 4,4 %).
- **Sin sexo.** El modelo final no usa el sexo de la persona de referencia y rinde igual. Sí usa la edad, que en crédito está permitida para medir riesgo, pero se deja señalada para revisarla en producción.

## 8. Esquema del sistema

```mermaid
flowchart LR
    A[INE, ECV longitudinal<br/>4 ficheros 2019-2025] --> B[download.py]
    B --> C[features.py<br/>une ficheros, 52 variables en t,<br/>51 en el modelo final, objetivo en t+1]
    C --> D[models.py<br/>2 reglas y 5 modelos,<br/>CV por hogar y prueba 2024-2025]
    D --> E[Regresión logística sin sexo]
    D --> F[LightGBM de comprobación]
    E --> G[business.py<br/>captura, equilibrio, euros,<br/>calibración y grupos]
    E --> H[explain.py<br/>SHAP lineal y TreeSHAP]
    F --> H
    G --> I[visualize.py]
    H --> I
```

| Módulo | Qué hace | Salida |
|---|---|---|
| `download.py` | Descarga los cuatro ficheros longitudinales del INE | `data/raw/` |
| `features.py` | Une los ficheros, quita duplicados, construye variables y transiciones | `data/processed/transiciones.csv` |
| `models.py` | Reglas y modelos, validación agrupada, prueba temporal y las dos trampas | `reports/comparacion_modelos.csv`, `trampas_validacion.json`, `modelo_lightgbm.txt` |
| `business.py` | Curva de captura, punto de equilibrio, escenario en euros, sensibilidad, calibración y grupos | `reports/negocio_resumen.json`, `curva_captura.csv`, `beneficio.csv`, `sensibilidad.csv`, `calibracion.csv`, `rendimiento_por_grupo.csv` |
| `explain.py` | SHAP lineal y TreeSHAP, odds ratios, efectos por tramos y caso concreto | `reports/importancia.csv`, `efectos.csv`, `explicabilidad.json` |
| `visualize.py` | Gráficas | `reports/figures/` |

## 9. Dificultades y cómo se resolvieron

- **No hay impagos bancarios abiertos en España.** La CIRBE es confidencial, la encuesta financiera del Banco de España se pide con solicitud y los datos públicos de Bondora, que prestaba a españoles, ya no se publican. La ECV del INE es abierta, oficial y además longitudinal, lo que permite predecir de verdad el año siguiente.
- **Los ficheros del INE no son todos iguales.** El de 2019-2022 viene en `.csv` dentro de un `.zip.zip` y el resto en `.tab`, y unos códigos llegan como texto y otros como número. La descarga y la lectura se hicieron genéricas.
- **El mismo hogar en varios ficheros.** Se comprobó que el identificador se mantiene antes de unir nada, y se usa la última publicación de cada registro.
- **Un indicador mal calculado.** En la primera versión de la gráfica de contexto, los retrasos en hipoteca y préstamos salían sobre los hogares que tienen hipoteca o préstamo y parecían del 16 %. Se recalcularon sobre todos los hogares.
- **La tentación del 0,88.** Incluir a los que ya están en impago daba un modelo espectacular que no servía para lo que importa. Se dejó medido como trampa.
- **Windows bloqueaba librerías** (`shap` y el parquet de `pyarrow`). Se calculan los SHAP exactos del modelo lineal a mano y los de LightGBM con su TreeSHAP nativo, y los datos intermedios van en CSV.

## 10. Cómo llevarlo a producción

Se describe sin implementarlo.

- **Por lotes, cada mes o trimestre.** Una entidad no tiene la ECV de sus clientes, pero sí datos equivalentes (ingresos domiciliados, tipo de vivienda, cuotas, recibos devueltos) y puede preguntar en una revisión o en una renovación lo mismo que la encuesta (cómo llega a fin de mes o si podría afrontar un imprevisto). Un proceso orquestado (Airflow) recalcula las variables, puntúa a los clientes al día y deja la lista ordenada en un almacén de datos (BigQuery).
- **Cómo se consume.** La lista de mayor riesgo va al equipo de prevención o al CRM, con las tres razones principales de cada hogar (las contribuciones del modelo lineal) para que el gestor sepa de qué hablar. Una API (FastAPI en Docker) puntúa casos sueltos, por ejemplo al pedir un préstamo o un alquiler.
- **Reentreno.** Una vez al año con la nueva ola de datos, y antes si cambia la economía (tipos de interés, paro). Un modelo nuevo solo sustituye al anterior si mejora en la misma validación temporal.
- **Monitorización.** La captura al 10 % y la calibración por deciles cada trimestre, en cuanto se conocen los impagos reales. El drift de las variables clave (fin de mes, paro, peso de la vivienda) con el índice PSI. Si el PSI pasa de 0,2 o la captura al 10 % baja del 35 %, se revisa.
- **Gobierno del modelo.** Versionado con MLflow, revisión de equidad por edad, territorio y tipo de vivienda en cada versión, y prohibido usar el sexo u otras variables protegidas. En la Unión Europea la evaluación de solvencia de personas es un uso de alto riesgo para la Ley de IA, así que la explicabilidad y la supervisión humana no son opcionales.

## 11. Conclusiones y mejoras

Anticipar el impago de los hogares un año antes es posible con datos públicos y un modelo sencillo. **El modelo encuentra en el 10 % de hogares de más riesgo al 42 % de los que van a dejar de pagar**, con probabilidades que se cumplen y sin usar el sexo. Las señales que más avisan no son las obvias. Pesan más la dificultad para llegar a fin de mes, no poder afrontar un imprevisto y vivir de alquiler que la renta en sí, y por eso repartir la prevención solo por renta deja fuera a la mayoría de los que van a caer.

Lo que mejoraría con más tiempo.
- **Pesos muestrales** del INE para que las tasas representen a toda España y no solo a la muestra.
- **Separar el tipo de impago.** Un modelo para alquiler e hipoteca y otro para facturas, porque las medidas de prevención son distintas.
- **Datos de una entidad real**, con recibos devueltos y saldos, que sustituirían a las respuestas de la encuesta.
- **Medir la eficacia de verdad** con un experimento (llamar a una parte de los hogares de riesgo y no a otra), que es el supuesto más incierto del escenario en euros.
- **Más años** de la ECV para ver cómo cambia el modelo en crisis, por ejemplo con el paro de 2012 o la pandemia.

## Cómo reproducirlo

```bash
python -m venv .venv
.venv\Scripts\activate            # en Linux o Mac, source .venv/bin/activate
pip install -r requirements.txt
cd src
python run_all.py                 # descarga los datos del INE y genera todo en reports/
```

Tarda unos 5 minutos. Fuente de los datos, INE, Encuesta de Condiciones de Vida, ficheros longitudinales (www.ine.es). Los resultados y cálculos son responsabilidad del autor.
