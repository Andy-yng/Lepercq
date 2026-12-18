from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import re
import unicodedata

import pycountry

from schemas import FinancialRecord, ModelExtraction, TRANSACTION_FIELDS


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def supported_text(value: str, excerpt: str) -> bool:
    return re.search(
        r"(?<![\w/-])" + re.escape(normalize(value)) + r"(?![\w/-])",
        normalize(excerpt),
    ) is not None


def normalize_amount(token: str) -> str | None:
    token = re.sub(r"[ \u00a0\u202f]", "", token)
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", token):
        return token
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", token):
        return token.replace(",", "")
    if re.fullmatch(r"[-+]?\d+,\d{1,2}", token):
        return token.replace(",", ".")
    if re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?", token):
        return token.replace(".", "").replace(",", ".")
    return None


def amount_supported(amount: int | float, excerpt: str) -> bool:
    target = Decimal(str(amount))
    tokens = re.finditer(
        r"(?<![\w.,/+\-])[-+]?\d+(?:[.,]\d+|[ \u00a0\u202f]\d{3})*(?![\w/]|[.,]\d)",
        excerpt,
    )
    for match in tokens:
        token = normalize_amount(match.group())
        if token is None:
            continue
        before = excerpt[: match.start()]
        after = excerpt[match.end() :]
        if re.search(r"-\s*(?:[A-Za-z]{3}|[$€£])?\s*$", before):
            token = "-" + token.lstrip("+")
        if re.search(r"\([^()\d]*$", before) and re.match(r"\s*\)", after):
            token = "-" + token.lstrip("+-")
        try:
            if Decimal(token) == target:
                return True
        except InvalidOperation:
            continue
    return False


def currency_supported(currency: str, excerpt: str) -> bool:
    if supported_text(currency, excerpt):
        return True
    aliases = {
        "USD": ("us$", "us dollars", "u.s. dollars", "united states dollars"),
        "EUR": ("€", "euro", "euros"),
        "GBP": ("£", "pounds sterling", "british pounds"),
        "CAD": ("ca$", "canadian dollars"),
        "AUD": ("a$", "australian dollars"),
        "JPY": ("japanese yen",),
    }
    official = pycountry.currencies.get(alpha_3=currency)
    names = (*aliases.get(currency, ()), official.name)
    return any(supported_text(name, excerpt) for name in names)


MONTHS = {
    name: index
    for index, name in enumerate(
        ("january", "february", "march", "april", "may", "june", "july",
         "august", "september", "october", "november", "december"), 1
    )
}
MONTH_PATTERN = "|".join(MONTHS)


def source_dates(excerpt: str, source: str) -> tuple[set[date], bool]:
    dates: set[date] = set()
    uncertain = False

    def add(year: int, month: int, day: int) -> None:
        nonlocal uncertain
        try:
            dates.add(date(year, month, day))
        except ValueError:
            uncertain = True

    text = normalize(excerpt)
    for match in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        add(*(int(part) for part in match.groups()))
    for match in re.finditer(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTH_PATTERN})\s+(\d{{4}})\b", text
    ):
        add(int(match[3]), MONTHS[match[2]], int(match[1]))
    for match in re.finditer(
        rf"\b({MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?[,]?\s+(\d{{4}})\b", text
    ):
        add(int(match[3]), MONTHS[match[1]], int(match[2]))
    source_text = normalize(source)
    dmy = bool(re.search(r"\bdd/mm/yyyy\b|\bformat\s*:?\s*dmy\b", source_text))
    mdy = bool(re.search(r"\bmm/dd/yyyy\b|\bformat\s*:?\s*mdy\b", source_text))
    for match in re.finditer(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", text):
        first, second, year = (int(part) for part in match.groups())
        if dmy and mdy:
            uncertain = True
        elif dmy or (first > 12 and not mdy):
            add(year, second, first)
        elif mdy or second > 12 or first == second:
            add(year, first, second)
        else:
            uncertain = True
    return dates, uncertain


def date_supported(value: str, excerpt: str, source: str) -> bool:
    dates, uncertain = source_dates(excerpt, source)
    if uncertain or len(dates) != 1:
        return False
    text = normalize(excerpt)
    if re.search(r"\bbusiness\s+days?\b", text):
        return False
    terms = re.findall(r"\b(\d{1,4})\s+(?:calendar\s+)?days?\s+(?:from|after)\b", text)
    expected = next(iter(dates))
    if terms:
        if len(terms) != 1:
            return False
        if re.search(r"days?\s+(?:from|after)\s+(?:receipt|delivery)\b", text):
            return False
        try:
            expected += timedelta(days=int(terms[0]))
        except OverflowError:
            return False
    elif re.search(r"\bnet\s+\d+|\b\d+\s+(?:calendar\s+)?days?\b", text):
        return False
    return expected.isoformat() == value


def ground_record(extraction: ModelExtraction, source: str) -> FinancialRecord:
    data = extraction.record.model_dump()
    normalized_source = normalize(source)
    unsupported = []
    for field in TRANSACTION_FIELDS:
        value = data[field]
        if value is None:
            continue
        excerpt = getattr(extraction.evidence, field)
        quote = normalize(excerpt or "")
        valid = bool(quote and quote in normalized_source)
        if valid:
            if field == "amount":
                valid = amount_supported(value, excerpt)
            elif field == "currency":
                valid = currency_supported(value, excerpt)
            elif field == "due_date":
                valid = date_supported(value, excerpt, source)
            else:
                valid = supported_text(value, excerpt)
        if not valid:
            data[field] = None
            unsupported.append(field)
    if unsupported:
        data["needs_human_review"] = True
        reason = "Source support is unclear for " + ", ".join(unsupported)
        original = data["review_reason"]
        if original:
            combined = reason + "; " + original.rstrip(".")
            if len(combined) < 240:
                reason = combined
        data["review_reason"] = reason + "."
    return FinancialRecord.model_validate(data)
