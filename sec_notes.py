"""Read selected tables of the SEC Financial Statement and Notes Data Sets."""
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import time
from urllib.parse import urljoin
from zipfile import ZipFile, BadZipFile

import requests

from annual_sources import valid_contact, wait_for_sec

LISTING = "https://www.sec.gov/data-research/sec-markets-data/financial-statement-notes-data-sets"
BASE = "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/"
NAME = re.compile(r"(20\d\d)(?:q([1-4])|_(0[1-9]|1[012]))_notes(?:_\d+)?\.zip")
MEMBERS = ("sub.tsv", "num.tsv")


def archives(html, cutoff):
    """Use the SEC's published filenames, including archives it has reissued."""
    result = {}
    for href in re.findall(r"""href\s*=\s*["']([^"']+\.zip)["']""", html, re.I):
        url = urljoin(LISTING, href)
        if not url.startswith(BASE):
            continue
        name = url[len(BASE):]
        match = NAME.fullmatch(name)
        if not match:
            continue
        year, quarter, month = match.groups()
        first = date(int(year), (int(quarter)-1)*3+1 if quarter else int(month), 1)
        if first > cutoff:
            continue
        if first in result and result[first] != name:
            raise ValueError("Dos archivos de la SEC comienzan en la misma fecha.")
        result[first] = name
    if not result:
        raise ValueError("La SEC no publicó la lista esperada de archivos de notas.")
    return [result[key] for key in sorted(result)]


def request(url, contact, interval=None):
    if not valid_contact(contact):
        raise ValueError("Se requiere un contacto SEC.")
    headers = {"User-Agent": contact if " " in contact else f"EDGAR Explorer ({contact})",
               "Accept-Encoding": "identity"}
    if interval:
        headers["Range"] = "bytes=" + interval
    wait_for_sec()
    response = requests.get(url, headers=headers, stream=True, timeout=(15, 120))
    try:
        response.raise_for_status()
    except requests.RequestException:
        response.close()
        raise
    return response


def copy_part(url, contact, output, start=None, stop=None, size=None):
    """Fetch the central directory, then only the compressed member ranges.

    A server without byte-range support can return the full ZIP instead.
    No incomplete block or shifted response is used as data.
    """
    interval = "-65536" if start is None else f"{start}-{stop-1}"
    with request(url, contact, interval) as response:
        if response.status_code == 200:
            output.seek(0)
            output.truncate()
            for chunk in response.iter_content(1024 * 1024):
                output.write(chunk)
            return output.tell(), True
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status_code != 206 or not match:
            raise ValueError("La SEC no confirmó el intervalo descargado.")
        left, last, total = map(int, match.groups())
        expected = (max(0, total-65536), total, total) if start is None else (start, stop, size)
        if not 0 <= left <= last < total or (left, last+1, total) != expected:
            raise ValueError("El intervalo descargado de la SEC no coincide con el solicitado.")
        output.seek(left)
        for chunk in response.iter_content(1024 * 1024):
            output.write(chunk)
        if output.tell() != last + 1:
            raise ValueError("Se recibió un bloque incompleto de la SEC.")
        return total, left == 0 and last + 1 == total


def fetch_tables(name, contact, target, members=MEMBERS):
    if not NAME.fullmatch(name):
        raise ValueError("Nombre de archivo de la SEC inválido.")
    url = BASE + name
    with target.open("w+b") as output:
        size, full = copy_part(url, contact, output)
        if full:
            return
        # Temporary sparse ZIP. ZipFile checks compressed data, lengths and
        # CRCs when the two requested members are consumed through EOF.
        with ZipFile(output) as archive:
            entries = sorted(archive.infolist(), key=lambda m: m.header_offset)
            ranges = [(entry.header_offset, following.header_offset)
                      for entry, following in zip(entries, entries[1:]) if entry.filename in members]
            if entries[-1].filename in members:
                ranges.append((entries[-1].header_offset, size))
        for start, stop in ranges:
            _, full = copy_part(url, contact, output, start, stop, size)
            if full:
                return


@contextmanager
def tables(name, contact, parent, members=MEMBERS):
    with TemporaryDirectory(dir=parent) as tmp:
        target = Path(tmp) / "notes.zip"
        for attempt in range(3):
            try:
                fetch_tables(name, contact, target, members)
                break
            except requests.RequestException as exc:
                response = exc.response
                if attempt == 2 or (response is not None and response.status_code not in (502, 503, 504)):
                    raise
                time.sleep(2 ** (attempt + 1))
        with ZipFile(target) as archive:
            if any(archive.namelist().count(key) != 1 for key in members):
                raise BadZipFile("Faltan tablas únicas en el archivo de la SEC.")
            yield archive
