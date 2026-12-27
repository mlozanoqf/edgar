"""Verify the registrants of live reports not covered by a checked SEC release."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree.ElementTree import ParseError

from registrant_facts import CIK, compact
from registrant_index import ACCESSION, DATA, FORMS, fetch, index_issuers, read_instance, usable_original, validate_record


def fingerprint(documents, as_of):
    # Include accession, primary document, form, closing and filing dates.
    # An earlier correction by Submissions invalidates the shortcut.
    rows = sorted((*key, doc) for key, doc in documents.items() if key[3] <= as_of)
    return sha256(compact(rows).encode()).hexdigest()


def check_report(code, report, document, contact, missing=False, *, download=None):
    """Read the XML for joint reports and filings absent from Company Facts."""
    if download is None:
        from build_annual_snapshot import download_file as download
    acc, form, end, filed = report
    if not CIK.fullmatch(code) or not ACCESSION.fullmatch(acc) or form not in FORMS or not document:
        raise ValueError("Falta la identidad del informe de la SEC.")
    with TemporaryDirectory() as directory:
        target = Path(directory) / "index"
        url = f"{DATA}/{int(code)}/{acc.replace('-', '')}/{acc}-index.htm"
        download(url, contact, target)
        filers = index_issuers(code, report, target.read_bytes())
    if len(filers) == 1 and not missing:
        return None
    filing = dict(accession=acc, form=form, end=end, filed=filed, document=document, filers=filers)
    try:
        path, name, body = fetch(filing, {code}, contact, download)
        entry = read_instance(filing, path, name, body, contact, download)
        if len(filers) == 1 and not usable_original(entry):
            return None
        validate_record(entry, filing)
    except (ValueError, ParseError) as exc:
        if len(filers) == 1:
            return None
        raise ValueError(f"No se pudo confirmar el XML conjunto {acc}.") from exc
    return compact(entry)


def complete(code, documents, as_of, contact, registry, certificate, check, *, missing=()):
    """An installed release can only certify the same issuer and the very same list."""
    available = dict(registry or {})
    through = ""
    if certificate:
        cik, cutoff, digest = certificate
        if cik == code and fingerprint(documents, cutoff) == digest:
            through = cutoff
    for key, document in sorted(documents.items()):
        acc, _, _, filed = key
        if not through < filed <= as_of:
            continue
        args = (code, key, document, contact)
        proof = check(*args, True) if acc in missing else check(*args)
        if proof is None:
            if acc in available:
                item = json.loads(available[acc])
                if item["filers"] != [code]:
                    raise ValueError(f"Cambió el número de declarantes del informe {acc}.")
                if (item["form"], item["end"], item["filed"], item["document"]) != (*key[1:], document):
                    del available[acc]
        else:
            available[acc] = proof
    return available
