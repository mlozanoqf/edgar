# EDGAR Explorer

[Consultar empresas en vivo](https://edgar-mlozanoqf.streamlit.app/?fuente=sec) · [Explorar industrias](https://edgar-mlozanoqf.streamlit.app/) · [Datos públicos](https://github.com/mlozanoqf/edgar/releases/latest) · [API de la SEC](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)

Descarga de balance general y estado de resultados de emisores de la SEC. Una misma consulta sirve para un corte transversal, una serie de tiempo o un panel.

Para una lista de empresas, el enlace en vivo consulta la API de la SEC sin descargar el paquete mensual. Para una industria completa, la versión mensual evita cientos de solicitudes y permite repetir el mismo corte. El interruptor **Consultar la SEC en vivo** permite cambiar de fuente.

1. Elige empresas, pega una lista de tickers o busca una industria por código SIC o nombre en inglés. Puedes limitar la industria a ciertas empresas. Las clases de acciones del mismo CIK se agrupan.
2. Selecciona ejercicios fiscales y frecuencia. Para resultados trimestrales elige trimestres individuales o acumulados desde el inicio del ejercicio.
3. Revisa las cuentas. Cada opción indica cuántas observaciones tienen valor. **En cada empresa** exige al menos un periodo por emisor. **En cada empresa y periodo** exige cobertura completa. **Todas** permite investigar faltantes.
4. Descarga el CSV. Cada fila identifica un CIK, ejercicio, periodo y cuenta. El campo `value` contiene USD sin escalar. La vista se puede cambiar a miles o millones sin alterar la descarga. Las consultas grandes se muestran por páginas. Pulsa **Preparar CSV completo** y después descarga el ZIP con un solo CSV.

## Cómo interpretar los datos

- **Universo**. Catálogo de tickers y clasificación SIC actuales de la SEC. No representa la composición histórica de una industria. La cobertura depende de las presentaciones electrónicas de cada CIK. La primera presentación disponible no acredita la fecha de constitución.
- **Informes**. Se cruzan Submissions y Company Facts para identificar 10-K y 10-Q y sus enmiendas con datos pertinentes hasta el corte. Se usan conceptos estándar US GAAP a nivel del emisor. Se exige coincidencia de CIK, presentación, periodo fiscal, fechas y unidad. Una enmienda seleccionada se conserva como fuente de todo el periodo. No se rellenan sus huecos con el informe original.
- **Definiciones**. Hay 7 cuentas básicas y 27 opciones en total, incluidas variantes de ingresos. Si las etiquetas de ingresos tienen importes distintos, la opción general queda vacía. Selecciona la etiqueta específica para comparar la misma definición. El catálogo está en `annual_data.py`.
- **Unidades**. Company Facts proporciona importes con la escala del informe ya aplicada. Se acepta únicamente USD. El CSV conserva `unit`, `reported_units`, `tag`, fechas, formulario, número de presentación, enlace y motivo. La API no expone el identificador XML del contexto. Las extensiones propias del emisor y los segmentos pueden quedar fuera.
- **Balance**. El saldo de T4 y el cierre anual corresponden al mismo 10-K. Los saldos trimestrales nunca se suman.
- **Resultados**. Se verifican los límites del periodo contra cierres consecutivos. Ejercicios de transición o periodos sin cierre previo verificable pueden quedar vacíos. **Permitir T4 por diferencia** habilita el cálculo año menos nueve meses con la misma etiqueta, inicio y moneda en informes originales compatibles. Queda marcado y se exportan ambos importes y fuentes. Los resultados acumulados de T4 corresponden al ejercicio completo.
- **Faltantes**. Una celda vacía tiene un motivo y se distingue del cero reportado. Una etiqueta ausente puede estar agrupada en otra partida, ser propia de la empresa o no aplicar. **Conciliación** compara sumas trimestrales con acumulados y conserva las diferencias en USD. Si cambia la etiqueta o interviene una resta, el control lo indica.

## Datos y servidor

GitHub Actions ejecuta `annual_snapshot.yml` el día 3 de cada mes a las 08:00 UTC o bajo demanda. Usa el secreto `SEC_USER_AGENT` con un contacto real. Descarga los archivos oficiales Company Facts, Submissions y el catálogo de tickers, ejecuta las pruebas y publica una versión en GitHub Releases. Los datos y el SIC quedan fuera de Git. La app comprueba la última versión al recibir consultas, como máximo cada hora, y verifica SHA-256, manifiesto y estructura antes de activarla.

**Consultar la SEC en vivo** permite elegir el corte de publicación. La clasificación SIC procede de la última carga masiva instalada. Configura `SEC_USER_AGENT` o `SEC_CONTACT_EMAIL` en los secretos de Streamlit o el entorno para usar la API. En su ausencia se solicita un correo en pantalla. Las respuestas de la API se guardan en memoria hasta una hora. El corte filtra las fechas de publicación en el índice disponible actualmente.

## Desarrollo local

Con Python 3.12, desde la raíz del proyecto, en Bash

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash run_validation.sh
.venv/bin/python -m streamlit run app.py
```

Para usar solo una versión local, asigna a `EDGAR_SNAPSHOT_ROOT` la carpeta que contiene su `current.json` y el subdirectorio de versión. La carga completa opcional se genera con `python build_annual_snapshot.py`. Las pruebas normales usan muestras reducidas. Con un contacto configurado, `PYTHONPATH=. .venv/bin/python tests/verify_sec_filings.py` contrasta una muestra con informes originales en Inline XBRL.
