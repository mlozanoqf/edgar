"""Publish and install a complete SEC snapshot without committing data to Git."""
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile
import zipfile

import pyarrow.parquet as pq
import requests

from annual_data import ACCOUNTS, CATALOG_VERSION, FIELDS, PERIODS
from annual_sources import current_snapshot

BASE = "https://github.com/mlozanoqf/edgar/releases"
FILES = ("issuers.parquet", "annual.parquet", "manifest.json")
BUNDLE = CATALOG_VERSION + ".zip"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(folder, info):
    expected = info["issuers"] * (info["last_year"] - info["first_year"] + 1) * len(PERIODS) * len(ACCOUNTS)
    if (not info["observed"] or expected != info["expected"] or
            sum(info["statuses"].values()) != expected or tuple(info["periods"]) != PERIODS):
        raise ValueError("El manifiesto no corresponde a la cobertura del catálogo.")
    for file, rows, columns in [
        ("issuers.parquet", info["issuers"], ("cik", "company", "ticker", "sic", "sicDescription",
                                             "first_sec_filing", "foreign_forms")),
        ("annual.parquet", expected, FIELDS),
    ]:
        with pq.ParquetFile(folder / file) as parquet:
            if parquet.metadata.num_rows != rows or set(columns) - set(parquet.schema.names):
                raise ValueError(f"Versión incompleta en {file}.")


def package(root, destination):
    folder, info = current_snapshot(root)
    validate(folder, info)
    bundle = destination / BUNDLE
    with zipfile.ZipFile(bundle, "w") as archive:
        for name in FILES:
            archive.write(folder / name, name)
    pointer = {"version": info["version"], "catalog_version": CATALOG_VERSION,
               "sha256": digest(bundle), "as_of": info["as_of"]}
    (destination / "current.json").write_text(json.dumps(pointer))
    return info["version"]


def install(root, bundle, pointer):
    if not re.fullmatch("[a-f0-9]{32}", pointer["version"]):
        raise ValueError("Versión no válida.")
    if digest(bundle) != pointer["sha256"]:
        raise ValueError("El archivo de datos no pasó la verificación de integridad.")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        marker = stage / "current.json"
        marker.write_text(json.dumps(pointer))
        incoming = stage / pointer["version"]
        with zipfile.ZipFile(bundle) as archive:
            for name in FILES:
                archive.extract(name, incoming)
        folder, info = current_snapshot(stage)
        if any(info[key] != pointer[key] for key in ("as_of", "catalog_version")):
            raise ValueError("La versión recibida difiere del manifiesto.")
        validate(folder, info)
        target = root / info["version"]
        if not target.exists():
            folder.rename(target)
        os.replace(marker, root / "current.json")


def refresh(root):
    response = requests.get(f"{BASE}/latest/download/current.json", timeout=(5, 15))
    response.raise_for_status()
    pointer = response.json()
    version = pointer["version"]
    if pointer["catalog_version"] != CATALOG_VERSION or not re.fullmatch("[a-f0-9]{32}", version):
        raise ValueError("Versión remota incompatible.")
    local = root / "current.json"
    if local.exists() and json.loads(local.read_text()).get("version") == version:
        return
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp) / BUNDLE
        url = f"{BASE}/download/sec-{version}/{BUNDLE}"
        with requests.get(url, stream=True, timeout=(8, 90)) as response:
            response.raise_for_status()
            with bundle.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        install(root, bundle, pointer)


if __name__ == "__main__":
    import sys
    print(package(Path(sys.argv[1]), Path.cwd()))
