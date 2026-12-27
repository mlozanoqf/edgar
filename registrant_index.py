"""Verify registrants and recover omitted filings using original SEC XBRL."""
from collections import defaultdict
from datetime import date
from html import unescape
import json
from pathlib import Path
import re
import tempfile
from xml.etree.ElementTree import ParseError

import pyarrow as pa
import pyarrow.parquet as pq
import requests

from filing_document import FilingLinks, INSTANCE_FILE
from registrant_facts import CIK, POLICY, compact, extract, verified_close

FILE = "registrants.parquet"
FORMS = frozenset(("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "40-F", "20-F/A", "40-F/A",
                   "10-KT", "10-QT", "10-KT/A", "10-QT/A"))
SUB = re.compile(r"CIK(\d{10})(?:-submissions-\d+)?\.json")
FORMS_RAW = (b'"10-Q', b'"10-K', b'"20-F', b'"40-F')
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}")
XML = INSTANCE_FILE
DATA = "https://www.sec.gov/Archives/edgar/data"
SCHEMA = pa.schema([("accession", pa.string()), ("filers", pa.list_(pa.string())), ("proof", pa.string())])


def shared(submissions, ciks, cutoff, *, inventory=None):
    """Include former, unlisted and inactive registrants when finding joint submissions."""
    codes = {str(c).zfill(10) for c in ciks}
    scopes = defaultdict(list)
    marked = set()
    for file in submissions.infolist():
        name = SUB.fullmatch(file.filename)
        if not name:
            continue
        code = name[1]
        content = submissions.read(file)
        if not any(word in content for word in FORMS_RAW):
            continue
        data = json.loads(content)
        if "cik" in data and int(data["cik"]) != int(code):
            raise ValueError("El CIK del documento difiere del archivo de presentaciones.")
        block = data["filings"]["recent"] if "filings" in data else data
        for i, form in enumerate(block["form"]):
            if form not in FORMS:
                continue
            flagged = block["isXBRL"][i] in (1, "1")
            if not flagged and inventory is None:
                continue
            acc = block["accessionNumber"][i]
            close, day = block["reportDate"][i], block["filingDate"][i]
            if not (close and "2008-01-01" <= close <= day <= cutoff and ACCESSION.fullmatch(acc)):
                continue
            scopes[acc].append((code, form, close, day, block["primaryDocument"][i]))
            if flagged:
                marked.add(acc)
    # The XBRL flag can be false even when the SEC published an instance.
    # A match in SUB only authorizes an XML check, never a monetary value.
    leads = set()
    if inventory is not None:
        leads = inventory.confirmed({
            acc for acc, records in scopes.items()
            if acc not in marked and any(r[0] in codes for r in records)})
    found = {}
    individual = []
    for acc, records in scopes.items():
        filers = {r[0] for r in records}
        if not codes.intersection(filers) or (acc not in marked and acc not in leads):
            continue
        if len(filers) == 1 and inventory is None:
            continue
        identities = {r[1:] for r in records}
        if len(identities) != 1:
            raise ValueError(f"Los declarantes no identifican el mismo informe en {acc}.")
        form, end, filed, document = identities.pop()
        filing = dict(accession=acc, form=form, end=end, filed=filed, document=document, filers=sorted(filers))
        if len(filers) == 1:
            individual.append(filing)
        else:
            found[acc] = filing
    if inventory is not None:
        scopes.clear()
        found.update((r["accession"], r) for r in inventory.missing(individual))
    return found


def index_issuers(code, report, body):
    """Read all filer links on this exact SEC filing page. Fail on partial headers."""
    acc, form, end, filed = report
    html = unescape(body.decode("utf-8", errors="replace"))
    text = " ".join(re.sub(r"<[^>]+>", " ", html).split())
    expected = (f"Form {form}", f"Accession No. {acc}", f"Filing Date {filed}", f"Period of Report {end}")
    if any(not re.search(re.escape(key) + r"(?![\w/-])", text) for key in expected):
        raise ValueError(f"El índice de la SEC no confirma la identidad del informe {acc}.")
    labels = re.findall(r'<span\s+class="companyName">(.*?)</span>', html, re.S | re.I)
    all_links = re.findall(r"/browse-edgar\?CIK=(\d+)", html, re.I)
    filers = []
    for label in labels:
        ids = re.findall(r"[?&]CIK=(\d+)", label, re.I)
        if "(Filer)" not in label or len(ids) != 1 or not CIK.fullmatch(ids[0]):
            raise ValueError(f"No se pudo identificar al declarante de {acc}.")
        filers.extend(ids)
    if (code not in filers or sorted(all_links) != sorted(filers) or len(filers) != len(set(filers))
            or len(filers) != html.count('class="companyName"')):
        raise ValueError(f"Lista incompleta de declarantes de {acc}.")
    return sorted(filers)


def directory_files(filing, code, directory, contact, target, download, *, use_page=True):
    """Require the SEC directory or a verified table of files on this exact filing page."""
    base = "https://www.sec.gov" + directory + "/"
    try:
        download(base + "index.json", contact, target)
    except requests.HTTPError as exc:
        if not use_page or exc.response is None or exc.response.status_code not in (502, 503, 504):
            raise
        acc = filing["accession"]
        download(base + acc + "-index.htm", contact, target)
        body = target.read_bytes()
        key = acc, filing["form"], filing["end"], filing["filed"]
        if index_issuers(code, key, body) != sorted(filing["filers"]):
            raise ValueError(f"El índice de la SEC no confirma los declarantes de {acc}.")
        # Only literal file names below this exact CIK and accession are eligible.
        # No redirect or URL found in the HTML is followed.
        files = FilingLinks(directory + "/", inline=True)
        files.feed(body.decode("utf-8", errors="replace"))
        files.close()
        return files.names
    info = json.loads(target.read_bytes())["directory"]
    if info["name"] != directory:
        raise ValueError(f"Directorio SEC ajeno a {filing['accession']}.")
    return {item["name"] for item in info["item"]}


def instance_url(record):
    code = record["path_cik"]
    return f'{DATA}/{int(code)}/{record["accession"].replace("-", "")}/{record["file"]}'


def read_instance(filing, code, name, data, contact, download):
    """Use the unmodified original if SEC's generated XML is malformed."""
    try:
        result = extract(data, filing)
    except ParseError:
        if len(filing["filers"]) != 1 or not download:
            raise
        acc = filing["accession"]
        directory = f"/Archives/edgar/data/{int(code)}/{acc.replace('-', '')}"
        base = "https://www.sec.gov" + directory + "/"
        archive = acc + "-xbrl.zip"
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "filing"
            files = directory_files(filing, code, directory, contact, target, download)
            if not {archive, name, filing["document"]} <= files:
                raise
            download(base + archive, contact, target)
            result = extract(target.read_bytes(), filing, archive=True)
        name = archive
    return dict(result, **filing, file=name, path_cik=code)


def fetch(filing, listed, contact, download):
    """Read only the unique standalone instance in the confirmed SEC directory."""
    acc = filing["accession"]
    if not ACCESSION.fullmatch(acc):
        raise ValueError("Identificador de informe inválido.")
    codes = sorted(set(filing["filers"]))
    if not set(codes) & listed or not all(CIK.fullmatch(code) for code in codes):
        raise ValueError(f"Sin declarantes verificados para {acc}.")
    # A directory is a transport address, never evidence of ownership.
    order = sorted(codes, key=lambda c: (c not in listed, not acc.startswith(c)))
    for code in order:
        directory = f"/Archives/edgar/data/{int(code)}/{acc.replace('-', '')}"
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "filing"
            try:
                base = "https://www.sec.gov" + directory + "/"
                # For a joint filing, prefer the other registered SEC directory
                # before requesting a second representation of the same index.
                files = directory_files(filing, code, directory, contact, target, download,
                                        use_page=code == order[-1])
                names = {s for s in files if XML.fullmatch(s)}
                if filing["document"] not in files or len(names) != 1:
                    raise ValueError(f"No se identificó la instancia de {acc}.")
                name = names.pop()
                download(base + name, contact, target)
                return code, name, target.read_bytes()
            except requests.HTTPError as exc:
                if exc.response is None or exc.response.status_code not in (404, 410, 502, 503, 504):
                    raise
                if exc.response.status_code >= 500 and code == order[-1]:
                    raise
    raise ValueError(f"No se encontró el informe conjunto {acc}.")


def validate_record(record, filing):
    from inline_instance import PRIMARY
    roles = record["roles"]
    issuer = record["primary"]
    if (any(record.get(k) != v for k, v in filing.items()) or not ACCESSION.fullmatch(filing["accession"])
            or record["form"] not in FORMS or not record["end"] <= record["filed"]
            or any(date.fromisoformat(record[k]).isoformat() != record[k] for k in ("end", "filed"))
            or type(record["confirmed"]) is not bool or type(record["dei_only"]) is not bool
            or not filing["filers"] or sorted(set(filing["filers"])) != filing["filers"]
            or any(not CIK.fullmatch(c) for c in filing["filers"])
            or issuer not in roles or roles[issuer]["member"] or not record["context"]
            or (len(filing["filers"]) == 1 and not usable_original(record))
            or roles[issuer]["context"] != record["context"] or record["path_cik"] not in filing["filers"]
            or not (XML.fullmatch(record["file"]) or (
                len(filing["filers"]) == 1 and record["file"] == record["accession"] + "-xbrl.zip"
                and PRIMARY.fullmatch(record["document"])))
            or not re.fullmatch("[0-9a-f]{64}", record["sha256"])
            or len({r["member"] for r in roles.values()}) != len(roles)
            or len({r["context"] for r in roles.values()}) != len(roles)):
        raise ValueError(f"Identidad del informe conjunto sin confirmar en {filing['accession']}.")
    header = record["identity"]
    if "unaudited" in record and (record["confirmed"] or record["form"] != "10-Q"
            or len(record["filers"]) < 2 or set(roles) != {issuer}
            or record["context"] not in record["unaudited"]
            or header["DocumentType"] != record["form"] or header["DocumentPeriodEndDate"] != record["end"]
            or header["AmendmentFlag"] != "false"):
        raise ValueError(f"Contexto trimestral incompatible en {filing['accession']}.")
    contexts = {role["context"]: (cik, None) for cik, role in roles.items()}
    for code, role in roles.items():
        if (code != role["cik"] or code not in filing["filers"] or not role["context"]
                or not isinstance(role["facts"], list) or (record["dei_only"] and role["facts"])
                or (code != issuer and (not record["confirmed"] or not re.fullmatch(
                    r"\{[^{}]+\}[\w.-]+", role["member"])))):
            raise ValueError(f"Miembro XBRL sin identificar en {filing['accession']}.")
        for tax, tag, unit, start, end, amount, ref, decimals in role["facts"]:
            owner, dates = contexts.get(ref, (code, None))
            if (not ref or owner != code or (dates and dates != (start, end))
                    or tax not in ("us-gaap", "ifrs-full") or not tag or not re.fullmatch("[A-Z]{3}", unit)
                    or not re.fullmatch(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:E[+-]?\d+)?", amount)
                    or date.fromisoformat(end).isoformat() != end or end > record["filed"]
                    or (start is not None and (date.fromisoformat(start).isoformat() != start or start > end))):
                raise ValueError(f"El contexto financiero no corresponde a {code} en {filing['accession']}.")
            contexts[ref] = code, (start, end)
    if record["confirmed"]:
        if (header["DocumentPeriodEndDate"] != record.get("verified_end", record["end"])
                or ("verified_end" in record and verified_close(record) != record["verified_end"])
                or header["DocumentType"] not in (filing["form"], filing["form"].removesuffix("/A"))
                or header["AmendmentFlag"].lower() != ("true" if filing["form"].endswith("/A") else "false")
                or not re.fullmatch("[0-9]{4}", header["DocumentFiscalYearFocus"])
                or header["DocumentFiscalPeriodFocus"] not in (
                     ("Q1", "Q2", "Q3") if filing["form"].startswith("10-Q") else ("FY",))
                or date.fromisoformat(record["start"]) >= date.fromisoformat(header["DocumentPeriodEndDate"])):
            raise ValueError(f"Identidad fiscal del informe conjunto inválida en {filing['accession']}.")


def rows(path, requested=None):
    if requested is not None and not requested:
        return
    if requested is None:
        batches = pq.ParquetFile(path).iter_batches(batch_size=64, use_threads=False)
    else:
        batches = pq.read_table(path, filters=[("accession", "in", sorted(requested))],
                                use_threads=False).to_batches()
    for batch in batches:
        for row in batch.to_pylist():
            yield row["accession"], row["filers"], row["proof"]


def read(path, cik=None):
    result = defaultdict(dict)
    requested = None
    if cik is not None:
        cik = str(cik).zfill(10)
        requested = {r["accession"] for r in pq.read_table(
            path, columns=["accession", "filers"], use_threads=False).to_pylist() if cik in r["filers"]}
    for a, filers, payload in rows(path, requested):
        for code in filers:
            if cik is None or code == cik:
                if a in result[code]:
                    raise ValueError("El mismo informe conjunto aparece más de una vez.")
                result[code][a] = payload
    return dict(result) if cik is None else result.get(cik, {})


def usable_original(record):
    """A solo report requires a confirmed cover and current statement inputs.

    An amendment can replace earlier financial statements. Require evidence of
    both statements for the same currency, taxonomy and exact fiscal close.
    Cover-only amendments and isolated note corrections cannot qualify.
    """
    from instance_inventory import statement_tags
    tags = statement_tags()
    code = record["primary"]
    if (not record["confirmed"] or record["dei_only"] or record["filers"] != [code]
            or code not in record["roles"]):
        return False
    statements = defaultdict(set)
    net = set()
    for tax, tag, unit, start, end, *_ in record["roles"][code]["facts"]:
        if end != record.get("verified_end", record["end"]) or tag not in tags.get(tax, ()):
            continue
        if not record["form"].endswith("/A"):
            return True
        if start is None:
            statements[tax, unit].add(tag)
        elif start == record["start"] and tag in ("NetIncomeLoss", "ProfitLoss"):
            net.add((tax, unit))
    return any("Assets" in statements[key] or (
        key[0] == "ifrs-full" and {"Equity", "CurrentAssets", "CurrentLiabilities"} <= statements[key])
        for key in net)


def prepare(path, submissions, ciks, cutoff, contact, download, previous=None, *, reader=fetch, related=(),
            inventory=None):
    from snapshot_release import digest
    listed = {str(c).zfill(10) for c in ciks}
    eligible = listed.union(str(c).zfill(10) for c in related)
    if inventory is not None and previous:
        inventory.previous = (previous[1].get("registrants") or {}).get("inventory", {})
    filings = shared(submissions, eligible, cutoff, inventory=inventory)
    prior = {}
    if previous:
        root, info = previous
        evidence = info.get("registrants") or {}
        if evidence.get("policy") == POLICY and digest(root / FILE) == evidence["sha256"]:
            prior = {a: data for a, _, data in rows(root / FILE) if a in filings}
    participants = set()
    linked = secondary = retained = solo = 0
    skipped = {}
    pending = []
    with pq.ParquetWriter(path, SCHEMA, compression="zstd") as writer:
        for i, (acc, filing) in enumerate(sorted(filings.items()), 1):
            single = len(filing["filers"]) == 1
            record = json.loads(prior.pop(acc)) if acc in prior else None
            if (record and all(record.get(k) == v for k, v in filing.items())
                    and (not single or usable_original(record))):
                validate_record(record, filing)
                retained += 1
            else:
                try:
                    code, name, data = reader(filing, eligible, contact, download)
                    record = read_instance(filing, code, name, data, contact, download)
                    if single and not usable_original(record):
                        skipped[acc] = ("sin_identidad_fiscal" if not record["confirmed"] else
                                        "solo_portada" if record["dei_only"] else "sin_importes_compatibles")
                        continue
                    validate_record(record, filing)
                except (ValueError, ParseError):
                    # Absence is safe only when Company Facts contains no
                    # eligible amounts at the solo filing's close. Never use
                    # unchecked amounts for multiple registrants.
                    if not single:
                        raise
                    skipped[acc] = "instancia_sin_confirmar"
                    continue
            filers = filing["filers"]
            solo += int(single)
            participants.update(listed.intersection(filers))
            linked += len(record["roles"])
            secondary += len(record["roles"]) - 1
            pending.append(dict(accession=acc, filers=filers, proof=compact(record)))
            if len(pending) >= 64:
                writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
                pending.clear()
            if i % 250 == 0 or i == len(filings):
                print(f"{i:,} / {len(filings):,} informes cotejados con el XML", flush=True)
        if pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
    return dict(policy=POLICY, sha256=digest(path), rows=len(filings)-len(skipped), participants=sorted(participants),
                roles=linked, secondary=secondary, retained=retained, solo=solo, skipped=skipped,
                inventory=inventory.proof if inventory else {})
