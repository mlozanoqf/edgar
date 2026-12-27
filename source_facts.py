"""List statement facts required to back a value, including comparative operands."""
from collections import defaultdict
from decimal import Decimal
import json


def sales_inputs(text):
    """Read every component, whether backed by a calculation link or a subtotal."""
    proof = json.loads(text)
    if "filing_focus" in proof:
        yield from proof["filing_focus"]["api_values"].items()
        return
    for extra in ("detail", "unclassified"):
        for tag, item in proof.get(extra, {}).items():
            yield tag, item["value"]
    if "calculation" in proof:
        yield from proof["values"].items()
        if "expense_detail" in proof:
            nested = proof["expense_detail"]
            # Issuer-specific cost controls carry their own XML references
            # in cost_instance. They are never searched as US GAAP facts.
            custom = nested["calculation"].get("extensions", {})
            for key, number in nested["values"].items():
                if key not in custom:
                    yield key, number
        for tag, item in proof.get("nonoperating", {}).items():
            yield tag, item["value"]
        if "sole_source" in proof:
            witness = proof["sole_source"]
            yield witness["tag"], witness["value"]
    else:
        yield proof["cost_tag"], proof["cost"]
        for tag, label in (("GrossProfit", "gross"), ("OperatingIncomeLoss", "operating"),
                           ("InterestIncomeExpenseNet", "interest")):
            if label in proof:
                yield tag, proof[label]


def linked_inputs(row):
    """Yield the filing and source fact for each control outside the main document."""
    def fact(tag, value, start, end):
        if not tag or value is None or not start or not end:
            raise ValueError("Falta un insumo del trimestre.")
        return dict(cik=row["cik"], tag=tag, taxonomy=row["taxonomy"], unit=row["unit"], start=start,
                    end=end, status="observado", value=value, stock_class=None)

    if row.get("quarter_sale"):
        proof = json.loads(row["quarter_sale"])
        controls = list(sales_inputs(proof["previous"]))
        previous_amount = Decimal(proof["total"][row["tag"]]) - Decimal(row["value"])
        controls.append((row["tag"], str(previous_amount)))
        for tag, amount in controls:
            yield proof["accession"], fact(tag, amount, proof["first"], proof["end"])
    if row["status"] not in ("calculado_q4", "calculado_acumulados"):
        return
    prefix = "original_ytd_" if row.get("original_ytd_accession") else "ytd_"
    previous = row[prefix + "accession"]
    if not previous or previous == row["accession"]:
        raise ValueError("Acumulado anterior sin presentación independiente.")
    start, end = row["ytd_start"], row["ytd_end"]
    label = row.get("ytd_tag") or row["tag"]
    parts = list(json.loads(row.get(prefix + "component_inputs") or "{}").items())
    if label:
        parts.append((label, row[prefix + "value"]))
    if row.get("prior_sales_proof"):
        parts.extend(sales_inputs(row["prior_sales_proof"]))
    if not parts:
        raise ValueError("No se identificaron los componentes del acumulado.")
    for tag, amount in parts:
        yield previous, fact(tag, amount, start, end)
    if row.get("confirmation_tag"):
        tag = row["confirmation_tag"]
        yield row["confirmation_accession"], fact(tag, row["cumulative_value"], start, row["end"])
        yield row["confirmation_ytd_accession"], fact(tag, row[prefix + "value"], start, end)


def document_inputs(rows):
    groups = defaultdict(list)
    for row in rows:
        main = primary_inputs([row])
        if not main:
            raise ValueError(f"No se encontró el insumo de {row['account']} para {row['cik']}.")
        groups[row["accession"], row["unit"]].extend(main)
        for accession, item in linked_inputs(row):
            groups[accession, item["unit"]].append(item)
    return groups


def primary_inputs(rows):
    """Transform derived rows to the source facts actually in this document."""
    from precision_index import DECIMALS

    inputs = []
    for row in rows:
        def add(tag, amount, start=row["start"], end=row["end"], stock_class=None):
            if tag and amount is not None:
                inputs.append(dict(cik=row["cik"], tag=tag, taxonomy=row["taxonomy"], unit=row["unit"],
                                   start=start, end=end, status="observado", value=amount, stock_class=stock_class))

        def components(text, start, end):
            for tag, amount in json.loads(text).items():
                add(tag, amount, start, end)

        if row["status"] in ("observado", "observado_ifrs"):
            add(row["tag"], row["value"])
            if row.get(DECIMALS) is not None:
                inputs[-1][DECIMALS] = row[DECIMALS]
            if row.get("original_proof"):
                proof = json.loads(row["original_proof"])
                for details in ("total_inputs", "instance_inputs"):
                    for tag, evidence in proof.get(details, {}).items():
                        add(tag, evidence["value"])
            if row.get("quarter_sale"):
                proof = json.loads(row["quarter_sale"])
                add("GrossProfit", proof["gross"])
                for tag, amount in proof["total"].items():
                    add(tag, amount, proof["first"])
        if row["status"] in ("calculado_q4", "calculado_acumulados"):
            add(row["tag"], row["cumulative_value"], row["ytd_start"])
            add(row.get("reported_tag"), row.get("reported_value"))
            if row["ytd_accession"] == row["accession"]:
                add(row["tag"], row["ytd_value"], row["ytd_start"], row["ytd_end"])
                if row["ytd_component_inputs"]:
                    components(row["ytd_component_inputs"], row["ytd_start"], row["ytd_end"])
        if row["component_inputs"]:
            components(row["component_inputs"], row["ytd_start"] or row["start"], row["end"])
        if row.get("sales_proof"):
            start = row["ytd_start"] if row["status"] != "observado" else row["start"]
            if row.get("sales_basis_start"):
                start = row["sales_basis_start"]
                add(row["tag"], row["sales_basis_value"], start)
            for tag, amount in sales_inputs(row["sales_proof"]):
                if tag != row["tag"]:
                    add(tag, amount, start)
        for key in ("cash_check", "asset_check"):
            add(row[key + "_tag"], row[key + "_value"])
        if row["balance_inputs"]:
            components(row["balance_inputs"], None, row["end"])
            if row.get("balance_corroboration"):
                components(row["balance_corroboration"], None, row["end"])
            add(row["balance_check_assets_tag"] or "Assets", row["balance_check_assets"])
            add("EquityAndLiabilities" if row["taxonomy"] == "ifrs-full" else "LiabilitiesAndStockholdersEquity",
                row["balance_check_assets"])
            add(row["balance_check_tag"], row["balance_check_equity"])
            layout = json.loads(row.get("balance_layout") or "{}")
            if "filing_focus" in layout:
                for tag, value in layout["filing_focus"]["api_values"].items():
                    add(tag, value)
            if "stock_classes" in layout:
                for member, amount in layout["stock_classes"].items():
                    add(layout["redeemable"], amount, stock_class=member)
            else:
                add(layout.get("redeemable") or "RedeemableNoncontrollingInterestEquityCarryingAmount",
                    row["balance_check_redeemable"])
            add("CapitalizationLongtermDebtAndEquity", row.get("balance_capitalization"))
    return inputs
