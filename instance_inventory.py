"""Find original SEC instances that can be absent from the aggregated feeds.

An accession in SUB is only a retrieval lead. Neither SEC's rounded periods
nor NUM amounts are used to create a report, a fiscal calendar or a fact.
"""
from collections import defaultdict
import hashlib
import json
import re

import sec_notes
from registrant_facts import compact


def listed_in_notes(name, proof, targets, contact, folder, *, tables=sec_notes.tables):
    """Read and fingerprint the small SUB member, without downloading NUM again."""
    digest = hashlib.sha256()
    matches = set()
    with tables(name, contact, folder, members=("sub.tsv",)) as bundle, bundle.open("sub.tsv") as stream:
        first = next(stream)
        digest.update(first)
        fields = first.decode("utf-8-sig").strip().split("\t")
        if fields[0] != "adsh":
            raise ValueError("Estructura de SUB desconocida.")
        for line in stream:
            digest.update(line)
            if line[:20] not in targets:
                continue
            row = line.rstrip(b"\r\n").split(b"\t")
            if len(row) != len(fields) or row[0] != line[:20]:
                raise ValueError("Registro incompleto en SUB.")
            # The detail flag describes tagging granularity. Only the
            # underlying instance can prove what an amendment contains.
            matches.add(row[0].decode("ascii"))
    if digest.hexdigest() != proof["sub.tsv"]:
        raise ValueError(f"SUB no coincide con el archivo de precisión {name}.")
    return sorted(matches)


def statement_tags():
    # Keep the same published accounts and their exact calculation inputs
    # in the live API and the bulk reader.
    from annual_data import TAG_ACCOUNTS
    from ifrs_data import IFRS_INPUTS
    return {"us-gaap": TAG_ACCOUNTS, "ifrs-full": IFRS_INPUTS}


def missing_financials(body, closes):
    """Require an actual monetary disclosure for the exact filing close.

    A comparative or an end rounded to a month boundary cannot establish
    availability. A single eligible amount at the right close, including
    a zero, excludes the filing from whole-document replacement. A document
    containing only unrelated notes is eligible for verification.
    """
    missing = set(closes)
    for tax, tags in statement_tags().items():
        for tag, item in (body.get("facts") or {}).get(tax, {}).items():
            if tag not in tags:
                continue
            for unit, records in item.get("units", {}).items():
                if not re.fullmatch("[A-Z]{3}", unit):
                    continue
                for fact in records:
                    a = fact.get("accn")
                    if (a in missing and fact.get("end") == closes[a] and fact.get("val") is not None
                            and not fact.get("segment") and not fact.get("scenario")):
                        missing.discard(a)
                if not missing:
                    return set()
    return missing


class Inventory:
    """Cross-check Submissions with SEC Notes and whole-file Company Facts gaps."""

    def __init__(self, facts, notes, contact, folder, *, read=listed_in_notes):
        self.facts = facts
        self.notes = notes
        self.contact = contact
        self.folder = folder
        self.read = read
        self.previous = {}
        self.proof = {}

    def confirmed(self, candidates):
        # Fingerprint every accession. Never apply old
        # coverage blindly after a change in scope or a reissued SEC archive.
        fingerprint = hashlib.sha256(compact(sorted(candidates)).encode()).hexdigest()
        prior = self.previous if self.previous.get("scope") == fingerprint else {}
        targets = {a.encode("ascii") for a in candidates}
        matches = set()
        evidence = {}
        if targets:
            for name, proof in sorted(self.notes.items()):
                old = prior.get("archives", {}).get(name, {})
                if old.get("sha256") == proof["sub.tsv"]:
                    found = old["accessions"]
                else:
                    found = self.read(name, proof, targets, self.contact, self.folder)
                if set(found) - candidates or matches.intersection(found):
                    raise ValueError("Referencias incompatibles en el inventario de la SEC.")
                evidence[name] = {"sha256": proof["sub.tsv"], "accessions": found}
                matches.update(found)
        self.proof = {"scope": fingerprint, "archives": evidence}
        return matches

    def missing(self, filings):
        """Screen the original ZIP. A subsequent API update still takes precedence."""
        by_cik = defaultdict(dict)
        for filing in filings:
            code, = filing["filers"]
            by_cik[code][filing["accession"]] = filing
        for code, group in sorted(by_cik.items()):
            name = f"CIK{code}.json"
            body = json.loads(self.facts.read(name)) if name in self.facts.NameToInfo else {}
            # An unidentified Company Facts response cannot supply any
            # amount. The original XML still has to prove the CIK itself.
            if not body.get("cik"):
                body = {}
            elif str(body["cik"]).zfill(10) != code:
                raise ValueError("El CIK de Company Facts difiere de Submissions.")
            for acc in missing_financials(body, {a: r["end"] for a, r in group.items()}):
                yield group[acc]

