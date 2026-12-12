# EDGAR Explorer

[Abrir la app](https://edgar-mlozanoqf.streamlit.app/) · [Ejemplo de Amazon](https://edgar-mlozanoqf.streamlit.app/?ticker=AMZN&desde=2020&hasta=2025&frecuencia=trimestral) · [Ejemplo de Ryanair](https://edgar-mlozanoqf.streamlit.app/?ticker=RYAAY&desde=2017&hasta=2025) · [Consulta en vivo](https://edgar-mlozanoqf.streamlit.app/?fuente=sec) · [Datos públicos](https://github.com/mlozanoqf/edgar/releases/latest) · [API de la SEC](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)

Descarga de balance general y estado de resultados de emisores de la SEC. Una misma consulta sirve para un corte transversal, una serie de tiempo o un panel.

1. Elige empresas, pega una lista de tickers o busca una industria por código SIC o nombre en inglés. Las clases de acciones del mismo CIK se agrupan. La búsqueda mensual señala los emisores sin datos compatibles o con datos únicamente anuales en el intervalo elegido.
2. Elige ejercicios fiscales y frecuencia. La vista trimestral muestra automáticamente los cuatro trimestres fiscales por separado. Los acumulados se usan para verificar los importes.
3. Revisa las casillas de balance y resultados. Cada cuenta muestra cuántas observaciones tienen valor sobre el total solicitado. **Elegir las completas** selecciona las que cubren todas las empresas y periodos de la consulta actual. Las demás siguen visibles para revisar los faltantes. En **Otras cuentas** se indica cuántas ya están seleccionadas.
4. Descarga el CSV. Cada fila identifica un CIK, ejercicio, periodo y cuenta. Las tablas muestran millones y el CSV conserva los importes sin escalar en `value`, con la moneda en `unit`. Las descargas US GAAP e IFRS se mantienen separadas. Para consultas grandes, pulsa **Preparar CSV completo** y después descarga el ZIP con un solo CSV.

## Emisores extranjeros

El formulario, la norma contable y la moneda se comprueban por separado. Las consultas en vivo y la carga mensual usan las mismas reglas, sin excepciones por ticker.

- **Anuales 20-F y 40-F**. Se cruzan el número de presentación, la fecha de publicación y el cierre entre Submissions y Company Facts. El ejercicio debe estar etiquetado como anual y los resultados tienen que comenzar al día siguiente del cierre anual anterior. Se excluyen los comparativos de años previos y los segmentos. Las enmiendas con datos pertinentes se tratan por separado del original.
- **US GAAP**. Los importes etiquetados en USD de un 20-F o 40-F se integran en la tabla anual cuando falta el informe 10-K de ese ejercicio. Nunca se completan cuentas de un 10-K con otro informe.
- **IFRS**. Se ofrecen diez conceptos estándar de balance y resultados en otro CSV. La utilidad y el capital son consolidados. Se exige una moneda común inequívoca entre los totales disponibles de activos e ingresos, o entre las cuentas verificadas cuando faltan ambos totales. Las monedas incompatibles y los valores ambiguos quedan vacíos. Se conserva la moneda indicada en cada fila y no se aplican tipos de cambio.
- **Trimestres**. La serie trimestral requiere los informes estadounidenses correspondientes. Un 20-F o 40-F no se utiliza como T4. Los comunicados 6-K no se tratan como trimestres homogéneos. Cuando solo hay cifras anuales, la app ofrece abrirlas sin cambiar la frecuencia de forma silenciosa.

## Cómo interpretar los datos

- **Universo**. Catálogo de tickers y clasificación SIC actuales de la SEC. No representa la composición histórica de una industria. La cobertura depende de las presentaciones electrónicas de cada CIK. La primera presentación disponible no acredita la fecha de constitución.
- **Informes**. Se cruzan Submissions y Company Facts para identificar los informes y sus enmiendas con datos pertinentes hasta el corte. Se usan conceptos estándar a nivel del emisor. Se exige coincidencia de CIK, presentación, periodo fiscal, fechas y unidad. Una enmienda seleccionada se conserva como fuente de todo el periodo. No se rellenan sus huecos con el informe original.
- **Definiciones**. Hay 7 cuentas básicas y 28 opciones en total, incluidas variantes de ingresos. Las ventas netas pueden ser el total de ingresos o solo una parte. Se toma el importe consolidado que corresponda al periodo. La columna `definicion_ingresos` del CSV distingue ventas netas, ingresos totales e ingresos de contratos con o sin impuestos aplicables. No se suman componentes ni se infieren impuestos. Si hay un total, ventas netas o ingresos sin impuestos cobrados en USD para el periodo, se conserva esa base. Cuando estas etiquetas discrepan, el importe general queda vacío. La variante con impuestos aplicables se usa en la serie general solo si es la única base disponible para el periodo. También se puede consultar por separado. Un trimestre publicado directamente tiene prioridad sobre el calculado. Los cambios de etiqueta se indican en la conciliación. Selecciona la etiqueta específica para comparar la misma definición. Cuando los ingresos generales y una variante usan la misma etiqueta en toda la consulta y tienen cobertura completa, se muestran una sola vez. El catálogo está en `annual_data.py`.
- **Unidades**. Company Facts proporciona importes con la escala del informe ya aplicada. El panel US GAAP admite únicamente USD. IFRS conserva la moneda identificada en el informe. El CSV conserva `unit`, `reported_units`, `tag`, fechas, formulario, número de presentación, enlace y motivo. La API no expone el identificador XML del contexto. Las extensiones propias del emisor y los segmentos pueden quedar fuera.
- **Balance**. El saldo de T4 y el cierre anual corresponden al mismo 10-K. Los saldos trimestrales nunca se suman.
- **Resultados**. Se verifican los límites del periodo contra cierres consecutivos. Ejercicios de transición o periodos sin cierre previo verificable pueden quedar vacíos. Se prioriza el T4 publicado directamente. Cuando falta el trimestre individual, se calcula el año menos los nueve meses únicamente si los informes originales son compatibles y coinciden etiqueta, inicio del ejercicio y moneda. Cada cálculo lleva un asterisco. El CSV incluye ambos importes, las fuentes y el estado `calculado_q4`. Para extraer solo importes reportados, filtra por `status = observado`. Los importes anuales y acumulados se mantienen separados de los trimestres individuales.
- **Verificación del primer trimestre**. Un 10-Q etiquetado por el emisor como `FY` solo se acepta como T1 cuando el 10-K previo y el 10-Q de T2, disponibles al corte, confirman fechas consecutivas sin otros informes intermedios. Se exige que el mismo concepto en USD cumpla exactamente T1 + T2 = semestre. Para un 10-Q/A con etiqueta anual se requiere un 10-Q original con trimestre inequívoco, igual ejercicio y cierre, y los mismos intervalos de duración en USD para un mismo concepto. Se usan importes exclusivamente de la enmienda. Se conservan la etiqueta original en `reported_fp` y las referencias y el concepto usados en `period_evidence`.
- **Faltantes**. Una celda vacía tiene un motivo y se distingue del cero reportado. Una etiqueta ausente puede estar agrupada en otra partida, ser propia de la empresa o no aplicar. **Conciliación** compara sumas trimestrales con acumulados y conserva las diferencias en USD. Si cambia la etiqueta o interviene una resta, el control lo indica.

## Datos y servidor

GitHub Actions ejecuta `annual_snapshot.yml` el día 3 de cada mes a las 08:00 UTC o bajo demanda. Usa el secreto `SEC_USER_AGENT` con un contacto real. Descarga los archivos oficiales Company Facts, Submissions y el catálogo de tickers, ejecuta las pruebas y publica una versión en GitHub Releases. Antes de publicar se revisan en todo el catálogo las unidades, la identificación de los informes, la evidencia de los periodos corregidos y la aritmética del T4. El resumen de la ejecución muestra la cobertura de ingresos por etiqueta y motivo. Los datos y el SIC quedan fuera de Git. La app comprueba la última versión al recibir consultas, como máximo cada hora, y verifica SHA-256, manifiesto y estructura antes de activarla.

Las consultas por empresa usan la API si hay un contacto SEC configurado. En su ausencia se utiliza la versión mensual. Las industrias usan la versión mensual con su catálogo SIC. La interfaz indica la fuente y el corte. El enlace de consulta en vivo (`?fuente=sec`) funciona sin la descarga mensual y permite elegir la fecha de publicación. Configura `SEC_USER_AGENT` o `SEC_CONTACT_EMAIL` en los secretos de Streamlit o el entorno para usar la API. Si se necesita un contacto para una consulta en vivo, se solicita en pantalla. Las respuestas de la API se guardan en memoria hasta una hora. El corte filtra las fechas de publicación en el índice disponible actualmente.

## Desarrollo local

Con Python 3.12, desde la raíz del proyecto, en Bash

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash run_validation.sh
.venv/bin/python -m streamlit run app.py
```

Para usar solo una versión local, asigna a `EDGAR_SNAPSHOT_ROOT` la carpeta que contiene su `current.json` y el subdirectorio de versión. La carga completa opcional se genera con `python build_annual_snapshot.py`. Las pruebas normales usan muestras reducidas. Con un contacto configurado, `PYTHONPATH=. .venv/bin/python tests/verify_sec_filings.py` contrasta una muestra con informes originales en Inline XBRL.
