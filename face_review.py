"""Cross-check a statement's actual layout before making any recovery.

FSDS rounds dates. Its numbers here are *vetoes* and leads for looking up an
exact fact in Company Facts or an original filing, never the source of a value.
"""
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import json
from calculation_links import validate_link
from sales_concepts import COST, SALES, TOTAL_COSTS

BANK = {"InterestIncomeExpenseNet", "NoninterestIncome"}
# This small index limits retrieval of primary documents to cases where SEC's
# presentation and numeric tables provide a positive, independently checkable lead.
STOCK = {"Assets": "assets", "Liabilities": "liabilities", "StockholdersEquity": "equity",
         "CashAndCashEquivalentsAtCarryingValue": "cash"}
FLOW = {"OperatingIncomeLoss": "operating_income", "NetIncomeLoss": "net_income",
        "Revenues": "revenue", "SalesRevenueNet": "revenue",
        "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
        "RevenueFromContractWithCustomerIncludingAssessedTax": "revenue"}
DIRECT = {**STOCK, **FLOW}
LEADS = "face"
ORIGINAL = "original"


def compact(data):
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False, sort_keys=True)


def subtotal_controls(line):
    """Reject malformed sales evidence, including invalid line order."""
    if not line or line.tag not in SALES or not line.layout:
        return None
    proof = json.loads(line.layout)
    if "calculation" in proof:
        link = proof["calculation"]
        parent = link["parent"]
        amounts = {t: Decimal(v) for t, v in proof["values"].items()}
        others = amounts.keys() - {line.tag, parent}
        weights = {line.tag: 1, **{t: -1 for t in others}}
        order = proof["rows"]
        if (parent not in ("OperatingIncomeLoss", "GrossProfit") or parent not in amounts
                or line.tag not in amounts or not others or not validate_link(link, parent, weights, line.filed)
                or set(order) != set(amounts) or int(line.line) != order[line.tag]
                or len(set(order.values())) != len(order)
                or any(not order[line.tag] < order[t] < order[parent] for t in others)
                or not all(v.is_finite() for v in amounts.values()) or amounts[line.tag] < 0
                or amounts[line.tag] != Decimal(line.amount)
                or amounts[parent] != amounts[line.tag] - sum(amounts[t] for t in others)):
            return None
        return amounts
    if "operating" in proof:
        tag = proof["cost_tag"]
        amount, expense, operating = map(Decimal, (line.amount, proof["cost"], proof["operating"]))
        if (tag not in TOTAL_COSTS or not all(v.is_finite() for v in (amount, expense, operating))
                or not int(line.line) < int(proof["cost_line"]) < int(proof["operating_line"])
                or expense < 0 or amount < 0 or amount - expense != operating):
            return None
        return {line.tag: amount, tag: expense, "OperatingIncomeLoss": operating}
    tag, expense, gross = proof["cost_tag"], Decimal(proof["cost"]), Decimal(proof["gross"])
    amount = Decimal(line.amount)
    if (tag not in COST or not all(x.is_finite() for x in (expense, gross, amount))
            or not int(line.line) < int(proof["cost_line"]) < int(proof["gross_line"]) < int(proof["income_line"])
            or expense < 0 or amount < 0 or gross + expense != amount):
        return None
    result = {line.tag: amount, tag: expense, "GrossProfit": gross}
    if "interest_line" in proof or "interest" in proof:
        # A manufacturer can report net interest after operating profit.
        # Verify the actual ordering and amount, never add it to sales.
        if (not proof.get("interest_line") or proof.get("interest") is None
                or not int(proof["income_line"]) < int(proof["interest_line"])
                or not Decimal(proof["interest"]).is_finite()):
            return None
        result["InterestIncomeExpenseNet"] = Decimal(proof["interest"])
    return result


def expense_components(proof, tag, number, filed, amounts):
    """A nested CAL subtotal must explain every extra printed row, in order."""
    section = proof["expense_detail"]
    subtotal = section["calculation"]["parent"]
    first = proof["calculation"]
    values = {k: Decimal(n) for k, n in section["values"].items()}
    order = section["rows"]
    # Do not treat a second revenue stream, an abstract, a credit or a
    # competing subtotal as a cost component to get the arithmetic to work.
    if (len(values) < 2 or subtotal not in COST | TOTAL_COSTS
            or set(amounts) != {tag, first["parent"], subtotal}
            or set(values) & (set(amounts) | SALES.keys() | BANK)
            or set(order) != set(values) or len(set(order.values())) != len(order)
            or any(not int(number) < n < proof["rows"][subtotal] for n in order.values())
            or not all(x.is_finite() and x >= 0 for x in values.values())
            or sum(values.values()) != amounts[subtotal]
            or any(section["calculation"][k] != first[k] for k in ("file", "taxonomy", "sha256"))
            or not validate_link(section["calculation"], subtotal, dict.fromkeys(values, 1), filed)):
        return None
    return values


def below_operating(proof):
    """Require net interest after operating profit and before the net result."""
    data = proof["nonoperating"]
    parent = proof["calculation"]["parent"]
    order = proof["rows"]
    last = proof["sole_source"]["row"]
    interest = "InterestIncomeExpenseNet"
    op = "OperatingIncomeLoss"
    keys = {interest} if parent == op else {interest, op}
    if (set(data) != keys or keys & order.keys()
            or any(not Decimal(item["value"]).is_finite() for item in data.values())):
        return None
    position = order[op] if parent == op else data[op]["row"]
    if ((parent == "GrossProfit" and position <= order[parent])
            or not position < data[interest]["row"] < last):
        return None
    return {k: Decimal(item["value"]) for k, item in data.items()}


def sales_controls(line, *, proposal=False):
    """Cross-check any additional detail above the total or below gross profit."""
    amounts = subtotal_controls(line)
    if not amounts:
        return None
    proof = json.loads(line.layout)
    detail = proof.get("expense_detail", {})
    expenses = detail.get("calculation", {})
    custom = expenses.get("extensions", {})
    if ("cost_instance" in proof and not custom) or (proposal and "cost_instance" in proof):
        return None
    if ("expense_detail" in proof or "nonoperating" in proof) and "sole_source" not in proof:
        return None
    if "sole_source" in proof:
        source = proof["sole_source"]
        link = proof.get("calculation", {})
        parent = link.get("parent")
        if (not parent or parent not in amounts or not proof.get("no_other_total")
                or any(k in proof for k in ("detail", "unclassified", "filing_focus"))
                or not line.label.strip() or line.label != source["caption"] or line.report != source["report"]
                or source["tag"] not in ("NetIncomeLoss", "ProfitLoss") or source["tag"] in amounts
                or source["row"] <= proof["rows"][parent] or not Decimal(source["value"]).is_finite()
                or not expense_inputs(amounts, line.tag, parent)):
            return None
        if "expense_detail" in proof:
            parts = expense_components(proof, line.tag, line.line, line.filed, amounts)
            if not parts:
                return None
            if custom and (set(custom.values()) != {line.accession} or expenses["group"] != link["group"]):
                return None
            amounts.update({k: v for k, v in parts.items() if k not in custom})
        if "nonoperating" in proof:
            below = below_operating(proof)
            if not below or below.keys() & amounts.keys():
                return None
            amounts.update(below)
        if source["tag"] in amounts:
            return None
        amounts[source["tag"]] = Decimal(source["value"])
        if custom and not proposal:
            if not proof.get("cost_instance"):
                return None
            from sales_focus import supported_costs
            if not supported_costs(line, proof, amounts):
                return None
    if "detail" in proof:
        detail = proof["detail"]
        if (len(detail) < 2 or not line.label.strip().lower().startswith("total ")
                or set(detail).intersection(amounts) or set(detail).intersection(BANK)
                or len({int(v["row"]) for v in detail.values()}) != len(detail)
                or any(not 0 < int(v["row"]) < int(line.line) for v in detail.values())):
            return None
        parts = {k: Decimal(v["value"]) for k, v in detail.items()}
        if (not all(n.is_finite() and n >= 0 for n in parts.values()) or
                sum(parts.values()) != amounts[line.tag]):
            return None
        amounts.update(parts)
    if "unclassified" in proof:
        extra = proof["unclassified"]
        if (proof.get("calculation", {}).get("parent") != "GrossProfit"
                or set(extra) != {"OperatingIncomeLoss", "NetIncomeLoss"}
                or not int(proof["rows"]["GrossProfit"]) < int(extra["OperatingIncomeLoss"]["row"])
                < int(extra["NetIncomeLoss"]["row"])):
            return None
        for key, item in extra.items():
            if key in amounts or not Decimal(item["value"]).is_finite():
                return None
            amounts[key] = Decimal(item["value"])
    return amounts


def expense_inputs(values, sale, parent):
    """An expense-only deduction, with exactly one positive revenue input in CAL."""
    costs = values.keys() - {sale, parent}
    if (not costs or any(t in BANK or t in SALES or values[t] < 0 for t in costs)
            or not values[sale] > 0):
        return False
    if parent == "GrossProfit":
        return costs <= COST
    return parent == "OperatingIncomeLoss" and bool(costs & (COST | TOTAL_COSTS))


class Review:
    """One filing quarter at a time. Only a single main statement per type."""

    def __init__(self, documents, headings, totals, results, include_leads):
        self.documents = documents
        self.headings = headings
        self.totals = totals
        self.results = results
        self.include_leads = include_leads
        self.positions = defaultdict(lambda: defaultdict(list))
        self.reports = defaultdict(set)
        self.numbers = defaultdict(dict)
        self.sales = set()
        self.unclassified = set()

    def unidentified(self, acc, groups):
        """Only one full unclassified statement with an issuer-linked gross profit.

        Some filings label only a tax reconciliation as IS. Do not use
        unclassified rows if an actual earnings statement is already present.
        """
        if any(tag in self.totals or tag in self.results or tag in SALES or tag in BANK
               for tag, _ in self.positions.get(acc, ())):
            return
        candidates = [(report, rows) for report, rows in groups.items()
                      if {"GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss"} <= {r[1] for r in rows}
                      and any(r[1] in SALES for r in rows)]
        if len(candidates) != 1:
            return
        report, rows = candidates[0]
        self.reports[acc, "IS"].clear()
        for key in list(self.positions.get(acc, ())):
            if key[0] not in STOCK:
                del self.positions[acc][key]
        for line, tag, version, label, negated in rows:
            self.present(acc, report, line, "IS", tag, version, label, negated)
        self.unclassified.add(acc)

    def present(self, acc, report, line, stmt, tag, version, label, negated):
        if stmt not in ("BS", "IS"):
            return
        if stmt == "BS" and not self.include_leads:
            return
        self.reports[acc, stmt].add(report)
        if stmt == "IS" and tag in SALES:
            self.sales.add(acc)
        if stmt == "IS" or tag in STOCK:
            self.positions[acc][tag, version].append((stmt, report, line, label, negated))

    def trim(self):
        for acc in list(self.positions):
            if acc not in self.sales:
                pos = {key: rows for key, rows in self.positions[acc].items()
                       if self.include_leads and key[0] in DIRECT}
                if pos:
                    self.positions[acc] = pos
                else:
                    del self.positions[acc]

    def number(self, acc, tag, version, end, count, unit, segments, coreg, value):
        if (acc not in self.positions or (tag, version) not in self.positions[acc]
                or end != self.documents[acc][4] or unit != "USD" or segments or coreg
                or not value or count not in ("0", "1", "2", "3", "4")):
            return
        try:
            amount = Decimal(value)
            if not amount.is_finite():
                amount = None
        except InvalidOperation:
            amount = None
        slot = self.numbers[acc, count]
        key = tag, version
        if slot.setdefault(key, amount) != amount:
            slot[key] = None

    def rows(self, acc, count, items, stmt):
        if len(self.reports[acc, stmt]) != 1:
            return []
        return sorted(((int(line), tag, ver, label, negated, amount, report)
                       for (tag, ver), amount in items.items()
                       for kind, report, line, label, negated in self.positions[acc][tag, ver]
                       if kind == stmt), key=lambda r: r[0])

    def sale(self, rows):
        if not rows or len({r[0] for r in rows}) != len(rows):
            return
        labels = [" ".join(r[3].lower().split()).rstrip(" :;.") for r in rows]
        heads = [n for n, name in enumerate(labels) if name in self.headings]
        if len(heads) == 1 and heads[0] >= 2 and labels[heads[0]].startswith("total "):
            # Some issuers present all components followed by an explicit
            # total. Require the entire leading block, never a subset search.
            offset = heads[0]
            detail, total = rows[:offset], rows[offset]
            if (total[1] not in SALES or total[5] is None
                    or len({r[1] for r in detail}) != offset
                    or any(tag in self.totals or tag in BANK or tag == total[1] or version != total[2]
                           or neg != "0" or amount is None or amount < 0
                           for _, tag, version, _, neg, amount, _ in detail)
                    or sum(r[5] for r in detail) != total[5]):
                return
            checked = self.sale(rows[offset:])
            if not checked:
                return
            _, base = checked
            proof = json.loads(base)
            if set(r[1] for r in detail).intersection({proof["cost_tag"], "GrossProfit", "OperatingIncomeLoss"}):
                return
            proof["detail"] = {r[1]: dict(value=str(r[5]), row=r[0]) for r in detail}
            return total, compact(proof)
        first = rows[0]
        if first[1] not in SALES:
            return
        if labels[0] not in self.headings or any(label in self.headings for label in labels[1:]):
            return
        if (any(r[1] == "NoninterestIncome" for r in rows)
                or any(r[1] in self.totals or r[1] in SALES or r[1].startswith("RevenueFrom") for r in rows[1:])):
            return
        interest = [r for r in rows if r[1] == "InterestIncomeExpenseNet"]
        costs = [r for r in rows if r[1] in COST]
        gross = [r for r in rows if r[1] == "GrossProfit"]
        income = [r for r in rows if r[1] in self.results and r[2].startswith("us-gaap/")]
        if not gross:
            # Some statements report only total operating expenses and operating profit.
            # Never search combinations of components or infer a missing revenue by addition.
            totals = [r for r in rows if r[1] in TOTAL_COSTS]
            if (interest or len(totals) != 1 or not income or income[0][1] != "OperatingIncomeLoss"
                    or sum(r[1] == "OperatingIncomeLoss" for r in rows) != 1
                    or (costs and totals[0][1] == "OperatingExpenses")):
                return
            expense, profit = totals[0], income[0]
            if (any(r[2] != first[2] or r[4] != "0" or r[5] is None for r in (first, expense, profit))
                    or not first[0] < expense[0] < profit[0] or expense[5] < 0 or first[5] < 0
                    or first[5] - expense[5] != profit[5]):
                return
            return first, compact(dict(cost_tag=expense[1], cost=str(expense[5]), operating=str(profit[5]),
                                       cost_line=expense[0], operating_line=profit[0]))
        if len(costs) != 1 or len(gross) != 1 or not income:
            return
        cost, profit = costs[0], gross[0]
        if any(r[2] != income[0][2] or r[4] != "0" or r[5] is None
               for r in (first, cost, profit)):
            return
        if (not first[0] < cost[0] < profit[0] < income[0][0]
                or cost[5] < 0 or first[5] < 0 or first[5] != cost[5] + profit[5]):
            return
        proof = dict(cost_tag=cost[1], cost=str(cost[5]), gross=str(profit[5]),
                     cost_line=cost[0], gross_line=profit[0], income_line=income[0][0])
        if interest:
            row = interest[0]
            if (len(interest) != 1 or row[2] != first[2] or row[5] is None
                    or income[0][1] != "OperatingIncomeLoss" or income[0][0] >= row[0]):
                return
            proof.update(interest_line=row[0], interest=str(row[5]))
        return first, compact(proof)

    def linked_sale(self, rows, relations, filed, *, first_line=False):
        """A single revenue heading must be the only positive contribution to the subtotal."""
        heads = [r for r in rows if " ".join(r[3].lower().split()).rstrip(" :;.") in self.headings]
        if first_line and not heads:
            heads = rows[:1]
        if len(heads) != 1 or heads[0][1] not in SALES or not relations:
            return
        first, = heads
        if (first != rows[0] and not first[3].strip().lower().startswith("total ")):
            return
        if (any(t in self.totals or t in BANK for _, t, *_ in rows)
                or first[5] is None or first[5] < 0):
            return
        for parent in ("GrossProfit", "OperatingIncomeLoss"):
            link = relations.get(parent)
            if not link or link["weights"].get(first[1]) != 1:
                continue
            weights = link["weights"]
            tags = set(weights) | {parent}
            inputs = [r for r in rows if r[1] in tags]
            if (len(inputs) != len(tags) or {r[1] for r in inputs} != tags
                    or not validate_link(link, parent, weights, filed)
                    or any(ver != link["taxonomy"] or neg != "0" or value is None
                           for _, _, ver, _, neg, value, _ in inputs)):
                continue
            values = {r[1]: r[5] for r in inputs}
            order = {r[1]: r[0] for r in inputs}
            if (len(set(order.values())) != len(inputs) or inputs[0] != first or inputs[-1][1] != parent
                    or any(w != -1 for k, w in weights.items() if k != first[1])
                    or sum(values[k] * w for k, w in weights.items()) != values[parent]):
                continue
            return first, compact(dict(calculation=link, rows=order, values={k: str(v) for k, v in values.items()}))

    def sole_source(self, acc, rows, relations):
        """Prove an industry-specific caption by the issuer's own signed equation.

        The first revenue must be the only one shown in the entire IS, even
        among lines without values for this window. Insist on a complete
        calculation from the first row to gross or operating profit, and an
        independently reported bottom line below that subtotal.
        """
        if (not rows or not relations or acc in self.unclassified or rows[0][1] not in SALES
                or self.documents[acc][2] not in ("10-K", "10-Q") or not rows[0][3].strip()):
            return
        interest = "InterestIncomeExpenseNet"
        after = [r for r in rows if r[1] == interest]
        available = [r for r in rows if r[1] != interest] if after else rows
        found = self.linked_sale(available, relations, self.documents[acc][3], first_line=True)
        if not found:
            return
        first, text = found
        proof = json.loads(text)
        parent = proof["calculation"]["parent"]
        end = proof["rows"][parent]
        amounts = {t: Decimal(v) for t, v in proof["values"].items()}
        if not expense_inputs(amounts, first[1], parent):
            return
        if after:
            expected = ([interest] if parent == "OperatingIncomeLoss" else ["OperatingIncomeLoss", interest])
            terms = [r for r in rows if r[1] in expected]
            if ([r[1] for r in terms] != expected or terms[0][0] <= end
                    or any(r[2] != first[2] or r[5] is None or r[4] != "0"
                           or len(self.positions[acc][r[1], r[2]]) != 1 for r in terms)):
                return
            proof["nonoperating"] = {r[1]: dict(row=r[0], value=str(r[5])) for r in terms}
        # PRE includes components with nil, dimensional or custom facts.
        # They must not disappear merely because NUM had no consolidated USD row.
        block = []
        for (tag, version), positions in self.positions[acc].items():
            for stmt, report, row, label, negated in positions:
                if stmt != "IS":
                    continue
                initial = tag == first[1] and int(row) == first[0]
                if tag == interest and after and version == first[2] and int(row) == after[0][0]:
                    continue
                if (tag in self.totals or tag in BANK or (tag != first[1] and tag.startswith("RevenueFrom"))
                        or tag in SALES and (tag != first[1] or int(row) != first[0])
                        or (not (initial and after) and " ".join(label.lower().split()).rstrip(" :;.") in self.headings)):
                    return
                if int(row) <= end and not tag.endswith("Abstract"):
                    if version not in (first[2], acc) or negated != "0":
                        return
                    block.append((tag, int(row)))
        if sorted(block) != sorted(proof["rows"].items()):
            costs = set(amounts) - {first[1], parent}
            if len(costs) != 1:
                return
            subtotal, = costs
            link = relations.get(subtotal)
            if not link:
                return
            details = [r for r in rows if r[1] in link["weights"]]
            custom = link.get("extensions", {})
            if (custom and (set(custom.values()) != {acc} or link["group"] != proof["calculation"]["group"])):
                return
            if (not details or len({r[1] for r in details}) != len(details)
                    or any(r[5] is None or r[2] != custom.get(r[1], first[2]) or r[4] != "0" for r in details)):
                return
            order = {r[1]: r[0] for r in details}
            proof["expense_detail"] = dict(calculation=link, rows=order,
                                           values={r[1]: str(r[5]) for r in details})
            if (sorted(block) != sorted([*proof["rows"].items(), *order.items()])
                    or not expense_components(proof, first[1], first[0], self.documents[acc][3], amounts)):
                return
        for result in ("NetIncomeLoss", "ProfitLoss"):
            witnesses = [r for r in rows if r[1] == result]
            if len(witnesses) != 1:
                continue
            row, tag, ver, _, neg, amount, report = witnesses[0]
            if row <= (after[0][0] if after else end) or ver != first[2] or neg != "0" or amount is None:
                continue
            proof["sole_source"] = dict(caption=first[3], report=report, tag=tag, row=row, value=str(amount))
            return first, compact(proof)

    def lines(self, line_type, quarter, existing, links):
        leads = defaultdict(list)
        for (acc, count), items in self.numbers.items():
            kind = "BS" if count == "0" else "IS"
            rows = self.rows(acc, count, items, kind)
            if acc in self.sales and kind == "IS" and acc not in existing:
                checked = self.linked_sale(rows, links.get(acc), self.documents[acc][3])
                if acc not in self.unclassified:
                    checked = checked or self.sale(rows) or self.sole_source(acc, rows, links.get(acc))
                if checked:
                    (line, tag, _, label, _, amount, report), proof = checked
                    if acc in self.unclassified:
                        extra = [r for r in rows if r[1] in ("OperatingIncomeLoss", "NetIncomeLoss")]
                        basis = json.loads(proof)
                        if (basis["calculation"]["parent"] != "GrossProfit"
                                or [r[1] for r in extra] != ["OperatingIncomeLoss", "NetIncomeLoss"]
                                or extra[0][0] <= basis["rows"]["GrossProfit"]
                                or any(r[2] != basis["calculation"]["taxonomy"] or r[4] != "0"
                                       or r[5] is None for r in extra)):
                            continue
                        basis["unclassified"] = {r[1]: dict(value=str(r[5]), row=r[0]) for r in extra}
                        proof = compact(basis)
                    # A separate Revenues fact, even a zero, may never be
                    # displaced if the issuer actually lists it on this face.
                    if not any(key in self.totals and any(item[0] == "IS" for item in positions)
                               for (key, _), positions in self.positions[acc].items()):
                        proof = compact({**json.loads(proof), "no_other_total": True})
                    yield line_type(*self.documents[acc], report, str(line), tag, label, count,
                                    str(amount), quarter, proof)
            if not self.include_leads or not rows or (kind == "IS" and acc in self.unclassified):
                continue
            for line, tag, ver, _, neg, amount, report in rows:
                if (tag in (STOCK if kind == "BS" else FLOW) and ver.startswith("us-gaap/")
                        and neg == "0" and amount is not None):
                    leads[acc].append((count, tag, str(amount), report, line))
        for acc, offers in sorted(leads.items()):
            yield line_type(*self.documents[acc], "", "", "", "", LEADS, None, quarter,
                            compact(sorted(offers)))
