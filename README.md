# EDGAR Explorer

La pantalla principal descarga datos anuales US-GAAP de EDGAR en USD para una empresa, una industria SIC o un conjunto de emisores. Se ejecuta con Python 3.12 y `.venv/bin/python -m streamlit run app.py`.

## Descarga anual

Selecciona empresas o una industria, cuentas, ejercicios y pulsa **Preparar descarga**. El CSV largo incluye una fila por CIK, ejercicio y cuenta. Los tickers de un mismo CIK se agrupan. Una serie, un corte y un panel son selecciones de esta misma tabla. Para un corte de varios emisores el ranking usa únicamente las filas observadas del CSV.

La API requiere un contacto SEC real, introducido en la interfaz o configurado en `SEC_USER_AGENT` / `SEC_CONTACT_EMAIL`. La aplicación guarda temporalmente las respuestas para reutilizarlas. La consulta en vivo genera una huella SHA-256 de Company Facts y del índice de filings empleado. El catálogo de tickers y el SIC describen la muestra actual, también cuando se consultan periodos históricos. El campo `universe_sha256` identifica ese catálogo. Los resultados no reconstruyen la composición histórica de una industria.

### Política contable de la versión 1

- Cobertura de activos, pasivos, patrimonio atribuible a la controladora, efectivo y equivalentes, ingresos, utilidad neta atribuible a la controladora y flujo operativo. La definición de cada cuenta y sus etiquetas está en `annual_data.py`.
- El calendario se ancla al `reportDate` del 10-K y al ejercicio fiscal declarado en los hechos de ese mismo filing y cierre. Se descartan los comparativos con otra fecha de cierre. Para flujos se exige el intervalo desde el día posterior al cierre anual anterior y un año completo de calendario o de 52/53 semanas. El primer cierre sin antecedente y los periodos de transición pueden carecer de valores de flujo.
- Se elige un filing común para todas las cuentas. La última enmienda 10-K/A del propio cierre que contiene hechos de las cuentas del catálogo sustituye al filing anterior al corte. Una enmienda parcial deja vacías sus cuentas ausentes. Las reexpresiones comparativas publicadas en el 10-K de otro ejercicio quedan fuera de esta política.
- Solo se aceptan conceptos consolidados del catálogo en USD. Ante valores incompatibles se conserva una fila con su motivo. Company Facts no entrega el ID del contexto XML. La columna `context_ref` queda vacía y `filing_url` enlaza al filing para inspeccionar el XBRL original. Las cifras están en unidades monetarias, sin escalar a millones.
- `observado` incluye el cero reportado. Los estados de ausencia identifican problemas de cuenta, unidad, periodo, historial anual, filing ambiguo o consulta. El conjunto de emisores se basa en el mapa de tickers de la SEC, por lo que la cobertura histórica tiene sesgo de supervivencia.

### Carga masiva y versiones

Con el contacto configurado, ejecuta `.venv/bin/python build_annual_snapshot.py`. Descarga los ZIP oficiales de Company Facts y Submissions y el catálogo de tickers, y genera Parquet bajo `.annual_data/`. DuckDB lee solo los emisores, ejercicios y cuentas solicitados. La app detecta la versión activa y también permite elegir la API. Las consultas sobre Parquet respetan la fecha de corte fija de la versión. Para otra fecha, usa la API o genera una versión con `--as-of AAAA-MM-DD`.

Se puede reutilizar una carpeta de insumos mediante `--archives DIR` con `companyfacts.zip`, `submissions.zip` y `tickers.json`. Los flags `--first-year`, `--last-year` y `--root` controlan la cobertura y el destino. Ajusta `EDGAR_SNAPSHOT_ROOT` en Streamlit si usas otro destino. El manifiesto registra cobertura, fecha de carga y hashes de los insumos. La versión se activa con un reemplazo atómico de `current.json` después de completar la carga.

El workflow **Annual SEC dataset** genera mensualmente un artefacto de GitHub Actions con el secreto `SEC_USER_AGENT`. Para servir ese artefacto, instala primero la carpeta de versión en el almacenamiento persistente de la app y activa al final su `current.json`. En un servidor persistente también se puede programar directamente el constructor contra el mismo directorio. Para validar el código y el caso Apple, ejecuta `bash run_validation.sh`. Con un contacto SEC configurado, `.venv/bin/python -m tests.verify_sec_filings` contrasta las cifras con los contextos consolidados, unidades y valores del XBRL original de cinco emisores, incluida una enmienda.

## Explorador anterior

La página **Explorador anterior** conserva los módulos descritos a continuación. Su distribución precalculada de FY 2025 puede incluir comparativos del mismo filing. La nueva descarga anual resuelve los periodos desde el cierre fiscal.

## Features

- Ticker to CIK lookup from SEC official mapping
- Recent filings table from `submissions`
- Core financial metrics from companyfacts (XBRL)
- Account-distribution analysis from a local financial cache (distribution_cache.csv.gz)
- CSV export for filings and metrics

## Local run

### Fastest preview in WSL / Bash

If you already have the Linux virtual environment in this repo, you do not need to activate it again. Run:

```bash
cd /mnt/c/Users/DELL/Desktop/MartinGit/edgar
.venv/bin/python -m streamlit run app.py
```

Open the local preview in your browser at `http://localhost:8501`.

If `.venv` does not exist yet, create it once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

If `python3 -m venv .venv` fails in WSL/Debian-based Linux because `ensurepip` is missing, install the required packages first:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip
```

### Fastest preview in Windows PowerShell

This repository currently contains a Linux/WSL `.venv`. The PowerShell helper first looks for a real Windows Python; if it does not find one, or only finds the Microsoft Store alias, it automatically falls back to the existing WSL environment. When Windows Python is available, it creates and reuses `.venv-win`:

```powershell
cd "C:\Users\DELL\Desktop\MartinGit\edgar"
powershell -ExecutionPolicy Bypass -File .\run_preview.ps1
```

Optional flags:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_preview.ps1 -RefreshDeps
powershell -ExecutionPolicy Bypass -File .\run_preview.ps1 -Port 8502
```

Notes:

- `RStudio` only helps as a terminal host; the app still runs through Streamlit.
- Streamlit Community Cloud is still useful for the deployed version after commit/push, but the fastest edit loop is local preview.

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub (`main` branch).
2. Open `https://streamlit.io/cloud`.
3. Click `New app`.
4. Select repo: `mlozanoqf/edgar`.
5. Main file path: `app.py`.
6. Deploy.

## SEC SIC Industry Cache

- The app's `By industry` mode reads `sec_sic_lookup.csv`.
- A GitHub Action (`.github/workflows/update_sec_sic_cache.yml`) updates that file automatically once per month and can also be run manually from the Actions tab.
- Set a repository secret named `SEC_USER_AGENT` (example: `EDGAR Explorer (your-email@domain.com)`) so the workflow can download SEC bulk metadata.

## Distribution Cache

- The `Account Distribution` module reads `distribution_cache.csv.gz`.
- The cache is built by `build_distribution_cache.py` and now targets annual `Simplified Statements` rows for `FY 2025` within the same SEC SIC operating-company universe used by industry mode.
- The legacy GitHub Action (`.github/workflows/update_distribution_cache.yml`) can refresh that file manually from the Actions tab.
- You can also build it locally with:

```bash
cd /mnt/c/Users/DELL/Desktop/MartinGit/edgar
SEC_USER_AGENT="EDGAR Explorer (your-email@domain.com)" python build_distribution_cache.py
```

- Optional environment variables:
  - `DISTRIBUTION_TARGET_FY` (default `2025`)
  - `DISTRIBUTION_TICKER_LIMIT` (useful for smoke tests)
  - `SEC_REQUEST_SLEEP_SECONDS` (default `0.12`)`r`n  - `DISTRIBUTION_TICKER_MAP_MAX_ATTEMPTS` (default `5`)`r`n  - `DISTRIBUTION_TICKER_MAP_RETRY_SLEEP_SECONDS` (default `5`)

- While the builder is running locally, it can checkpoint progress in temporary files:
  - `distribution_cache.partial.csv`
  - `distribution_cache.checkpoint.csv`
  - `distribution_cache.state.json`
- Those files are only for incremental / resumable local builds and are ignored by Git. A successful build still writes the final cache to `distribution_cache.csv.gz`.
## Continuity and Maintenance

### What persists if you close Codex or shut down the computer

- Saved file edits remain in the local repository on disk.
- Any running preview, validation job, or cache-build process stops if the computer shuts down or the active session is closed.
- `SESSION_NOTES.md` is the canonical continuity log for resuming work in a later Codex session.

### What the caches do

- `sec_sic_lookup.csv` is a metadata cache used to support `By industry` selection.
- `distribution_cache.csv.gz` is a derived financial cache used only by the `Account Distribution` module.
- The SEC remains the source of truth. The distribution cache is a precomputed analytical artifact built from SEC data with the project's strict extraction logic.
- `Cross-Section`, `Time Series`, `Panel`, and `Debt Distribution` still use live SEC extraction.
- `Account Distribution` reads the local distribution cache instead of calling the SEC API on every interaction.

### What is automated

- `.github/workflows/update_sec_sic_cache.yml` can refresh `sec_sic_lookup.csv` automatically in GitHub once per month.
- `.github/workflows/update_distribution_cache.yml` provides a manual refresh for the historical FY 2025 distribution file. The scheduled annual job builds the Parquet dataset.
- Those workflows can also be triggered manually from the GitHub Actions tab.
- In the deployed app, updated cache files become available after the workflow commits them to the repository and the app redeploys.

### What still requires attention

- Local preview uses the local files in this repo. If GitHub updates a cache file remotely, the local preview will not see that update until the local repo is refreshed.
- The distribution-cache builder now supports incremental / resumable execution through local checkpoint files. If you want to discard partial progress and start over, set `DISTRIBUTION_RESET_PROGRESS=1`.
- The GitHub workflow still runs on ephemeral runners, so a failed remote run is retried from scratch on the next workflow execution.
- If a GitHub workflow fails, the last committed cache file remains in use until the workflow is rerun successfully.
## SEC usage notes

- Use a clear `User-Agent` with contact info (email) in requests.
- Respect SEC fair access/rate limits.

Reference:
- https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- https://www.sec.gov/os/accessing-edgar-data

## Validation

### WSL / Bash

```bash
cd /mnt/c/Users/DELL/Desktop/MartinGit/edgar
bash run_validation.sh
```

### Windows PowerShell

```powershell
cd "C:\Users\DELL\Desktop\MartinGit\edgar"
powershell -ExecutionPolicy Bypass -File .\run_validation.ps1
```

This runs:

- `python -m py_compile` on the app, both cache builders, and the test suite
- `python -m unittest discover -s tests -p "test_*.py" -v`










