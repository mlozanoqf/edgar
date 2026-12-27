"""Contradictory entity-wide USD observations in the SEC's Notes tables.

These records can only flag a published amount or its operands for review.
They never supply a number, select one version, or confirm an economic cause.
"""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation, localcontext
from functools import lru_cache
import json
import re
import zlib

import pyarrow.parquet as pq

from statement_evidence import rounded_end

PREFIX = b"edgar.num.review1."


@lru_cache(maxsize=32768)
def dates(ddate, qtrs, durp, datp):
    from precision_index import context_dates
    try:
        if qtrs != b"0":
            return context_dates(*(x.decode("ascii") for x in (ddate, qtrs, durp, datp)))
        if durp and Decimal(durp.decode("ascii")) != 0:
            return None
        delta = Decimal(datp.decode("ascii"))
        if not delta.is_finite() or abs(delta) > 16 or delta != int(delta):
            return None
        month = ddate.decode("ascii")
        closed = (date.fromisoformat(month) - timedelta(days=int(delta))).isoformat()
        return (None, closed) if rounded_end(closed) == month else None
    except (ValueError, ArithmeticError):
        return None


def disagreements(pairs):
    """Keep only competing numbers that no single disclosed value explains.

    For example, 1,052,000 and 1,100,000 are compatible if the latter is
    rounded to a hundred thousand. Do not infer a tolerance from magnitude.
    """
    witnesses = set()
    with localcontext() as ctx:
        ctx.prec = 100
        for raw, dcml in pairs:
            try:
                amount = Decimal(raw.decode("ascii"))
                if not amount.is_finite():
                    continue
            except (InvalidOperation, UnicodeError):
                continue
            digits = int(dcml) if re.fullmatch(rb"-?\d{1,5}", dcml) else None
            tolerance = (Decimal("0.5").scaleb(-digits) if digits is not None and abs(digits) <= 24
                         else Decimal(0))
            witnesses.add((amount, tolerance))
        numbers = {n for n, _ in witnesses}
        if len(numbers) < 2 or any(all(abs(n - v) <= eps for v, eps in witnesses) for n in numbers):
            return ()
        return tuple(sorted(numbers))


class Contexts:
    """Keep unsegmented facts separate by issuer, filing, tag and exact period."""

    def __init__(self):
        self.first = {}
        self.more = defaultdict(set)

    def add(self, fields):
        span = dates(fields[3], fields[4], fields[13], fields[14])
        if not span or not fields[8]:
            return
        key = fields[0], fields[1], span
        value = fields[8], fields[15]
        prior = self.first.setdefault(key, value)
        if prior != value:
            self.more[key].update((prior, value))

    def metadata(self, submissions, archive):
        rows = []
        for (acc, tag, (start, end)), candidates in self.more.items():
            amounts = disagreements(candidates)
            if amounts:
                code, form, filed, _, number = submissions[acc]
                if end <= filed:
                    rows.append([code, number, form, filed, tag.decode("ascii"), start, end,
                                 [str(v) for v in amounts]])
        rows.sort(key=lambda r: tuple(x or "" for x in r[:7]))
        raw = json.dumps(rows, separators=(",", ":")).encode("ascii")
        return {PREFIX + archive.encode("ascii"): zlib.compress(raw, level=5)}


def merged(chunks, archives):
    """Preserve old evidence only for the source archives actually kept."""
    selected = {}
    for chunk in chunks:
        for key, payload in (chunk.schema.metadata or {}).items():
            if key.startswith(PREFIX) and key[len(PREFIX):].decode("ascii") in archives:
                if selected.setdefault(key, payload) != payload:
                    raise ValueError("Las copias del cotejo SEC difieren.")
    return selected or None


def reviews(path):
    by_issuer = defaultdict(dict)
    if not path:
        return by_issuer
    for key, raw in (pq.read_schema(path).metadata or {}).items():
        if not key.startswith(PREFIX):
            continue
        archive = key[len(PREFIX):].decode("ascii")
        for cik, acc, form, filed, tag, start, end, amounts in json.loads(zlib.decompress(raw)):
            values = frozenset(map(Decimal, amounts))
            if (len(values) < 2 or any(not v.is_finite() for v in values) or
                    not re.fullmatch(r"\d{10}", cik) or form not in ("10-K", "10-Q", "10-K/A", "10-Q/A")
                    or not end or end > filed or (start and start > end)):
                raise ValueError("Cotejo de importes de la SEC incompatible.")
            by_issuer[cik].setdefault(acc, {})[tag, start, end] = (values, archive)
    return by_issuer
