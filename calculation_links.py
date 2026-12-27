"""Read issuer-declared XBRL calculation links, never infer a relationship by fitting numbers."""
from collections import defaultdict
from datetime import date
import hashlib
import re
from sales_concepts import COST, SALES, TOTAL_COSTS

PARENTS = ("LiabilitiesAndStockholdersEquity", "OperatingIncomeLoss", "GrossProfit")
NAMES = re.compile(r"(20\d\d)(?:q([1-4])|_(0[1-9]|1[012]))_notes(?:_\d+)?\.zip")
NET = "FairValueNetAssetLiability"
NET_WEIGHTS = {"AssetsFairValueDisclosure": 1, "LiabilitiesFairValueDisclosure": -1}
HEADER = b"adsh\tgrp\tarc\tnegative\tptag\tpversion\tctag\tcversion"
BASE = "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/"


def quarter(name):
    year, q, month = NAMES.fullmatch(name).groups()
    return f"{year}q{q or (int(month) + 2) // 3}"


def read_links(stream, name):
    """Retain the entire child set or reject the parent. Never pick a subset."""
    first = stream.readline()
    if first.rstrip(b"\r\n").removeprefix(b"\xef\xbb\xbf") != HEADER:
        raise ValueError(f"Encabezado CAL incompatible en {name}.")
    digest = hashlib.sha256(first)
    records = defaultdict(list)
    malformed = set()
    parents = {t.encode() for t in (*PARENTS, NET, *COST, *TOTAL_COSTS)}
    for raw in stream:
        digest.update(raw)
        fields = raw.rstrip(b"\r\n").split(b"\t")
        if len(fields) != 8:
            malformed.add(fields[0])
            continue
        if fields[4] in parents:
            records[fields[0], fields[4]].append(fields)
    sha = digest.hexdigest()
    by_acc = defaultdict(dict)
    subtotals = {}
    for (acc, parent), lines in records.items():
        tag = parent.decode()
        expense = tag in COST or tag in TOTAL_COSTS
        if (acc in malformed or len(lines) < 2 or len({r[1] for r in lines}) != 1
                or len({r[2] for r in lines}) != len(lines) or len({r[6] for r in lines}) != len(lines)
                or any(not r[1].isdigit() or not r[2].isdigit() or r[3] not in (b"-1", b"1")
                       or not r[5].startswith(b"us-gaap/") or r[5] != lines[0][5]
                       or (r[5] != r[7] and not (expense and r[7] == acc))
                       or r[6] == parent for r in lines)):
            continue
        weights = {r[6].decode(): int(r[3]) for r in lines}
        if tag == PARENTS[0]:
            if ("Liabilities" in weights or "LiabilitiesCurrent" not in weights
                    or set(weights.values()) != {1}):
                continue
        elif tag == NET:
            if weights != NET_WEIGHTS:
                continue
        elif expense:
            # Expense components must be reported, additive and exhaustive.
            # Expose them only when a parent formula consumes their subtotal.
            if set(weights.values()) == {1} and not weights.keys() & SALES.keys():
                subtotals[acc.decode(), tag] = dict(file=BASE + name, sha256=sha, group=lines[0][1].decode(),
                                                     taxonomy=lines[0][5].decode(), parent=tag, weights=weights)
                # The issuer's own cost detail can only trigger an XML check.
                # Never treat those names as standard taxonomy concepts.
                custom = {r[6].decode(): acc.decode() for r in lines if r[7] == acc}
                if custom:
                    subtotals[acc.decode(), tag]["extensions"] = custom
            continue
        else:
            positive = {t for t, w in weights.items() if w == 1}
            if len(positive) != 1 or positive != weights.keys() & SALES.keys():
                continue
        by_acc[acc.decode()][tag] = dict(file=BASE + name, sha256=sha, group=lines[0][1].decode(),
                                        taxonomy=lines[0][5].decode(), parent=tag, weights=weights)
    for (acc, tag), total in subtotals.items():
        relations = by_acc.get(acc)
        if relations and any(relations.get(parent, {}).get("weights", {}).get(tag) == -1
                             for parent in PARENTS[1:]):
            relations[tag] = total
    return by_acc, sha


def validate_link(link, parent, weights, filed=None):
    if not isinstance(link, dict):
        return False
    url = link.get("file", "")
    name = url.removeprefix(BASE)
    if not (url.startswith(BASE) and NAMES.fullmatch(name) and link.get("parent") == parent
            and link.get("weights") == weights and re.fullmatch(r"\d+", link.get("group", ""))
            and re.fullmatch(r"us-gaap/\d{4}(?:-\d\d-\d\d)?", link.get("taxonomy", ""))
            and re.fullmatch(r"[0-9a-f]{64}", link.get("sha256", ""))):
        return False
    if "extensions" in link:
        own = link["extensions"]
        if (parent not in COST | TOTAL_COSTS or not isinstance(own, dict) or not own
                or not own.keys() <= weights.keys() or len(set(own.values())) != 1
                or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", next(iter(own.values())))
                or any(weight != 1 for weight in weights.values())):
            return False
    if filed:
        year, _, month = NAMES.fullmatch(name).groups()
        when = date.fromisoformat(filed)
        if (quarter(name) != f"{when.year}q{(when.month + 2) // 3}"
                or month and int(month) != when.month):
            return False
    return True


def load_quarter(names, agent, parent):
    """CAL is small. Reuse each archived edition along with its matching FSDS quarter."""
    from sec_notes import tables

    links, hashes = {}, {}
    for name in names:
        with tables(name, agent, parent, members=("cal.tsv",)) as bundle, bundle.open("cal.tsv") as data:
            part, hashes[name] = read_links(data, name)
        if links.keys() & part.keys():
            raise ValueError("Una presentación aparece en dos archivos CAL de la SEC.")
        links.update(part)
    return links, hashes
