"""Load the compact selection index independently of the snapshot installer."""
import json
from pathlib import Path
import re
import tempfile

import requests

import panel_index
from snapshot_release import BASE, digest


def series_file(folder, *, remote):
    """Use the bundled index or a verified asset for a release published before bundling.

    Never fetch a different cutoff, nor attempt a catalog-wide computation in Streamlit.
    A private local snapshot makes no network requests.
    """
    info = json.loads((folder / "manifest.json").read_text())
    version = info["version"]
    target = folder / panel_index.FILE
    if "series_sha256" in info:
        expected = info["series_sha256"]
        if digest(target) != expected:
            raise ValueError("El índice de series no coincide con el manifiesto.")
        panel_index.check_index(target, info)
        return target, expected
    if not remote or not re.fullmatch(r"[a-f0-9]{32}", version):
        raise ValueError("La carga local no incluye un índice de series verificable.")
    tag = "sec-" + version
    response = requests.get(f"https://api.github.com/repos/mlozanoqf/edgar/releases/tags/{tag}", timeout=(6, 15))
    response.raise_for_status()
    release = response.json()
    assets = [a for a in release["assets"] if a["name"] == panel_index.FILE]
    if release["tag_name"] != tag or len(assets) != 1:
        raise ValueError("No se ha publicado un índice para esta carga.")
    entry = assets[0]
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", entry.get("digest") or "") or not 0 < entry["size"] <= 32 * 1024**2:
        raise ValueError("Índice remoto sin huella verificable.")
    expected = entry["digest"].split(":")[1]
    if not target.is_file() or digest(target) != expected:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / panel_index.FILE
            url = f"{BASE}/download/{tag}/{panel_index.FILE}"
            with requests.get(url, stream=True, timeout=(8, 30)) as download:
                download.raise_for_status()
                with path.open("wb") as out:
                    for chunk in download.iter_content(512 * 1024):
                        out.write(chunk)
                        if out.tell() > entry["size"]:
                            raise ValueError("El índice supera el tamaño publicado.")
            if path.stat().st_size != entry["size"] or digest(path) != expected:
                raise ValueError("El índice descargado no pasó la verificación.")
            panel_index.check_index(path, info)
            path.replace(target)
    panel_index.check_index(target, info)
    return target, expected
