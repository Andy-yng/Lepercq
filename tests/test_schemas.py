import json

import pytest
from pydantic import ValidationError

from schemas import FinancialRecord, ModelExtraction, TRANSACTION_FIELDS, safe_fallback


def test_valid_record_and_numeric_serialization(record):
    parsed = FinancialRecord.model_validate(record)
    saved = json.loads(parsed.model_dump_json())
    assert saved == record
    assert len(saved) == 8
    assert type(saved["amount"]) is float


@pytest.mark.parametrize("key", tuple(FinancialRecord.model_fields))
def test_all_keys_required(record, key):
    del record[key]
    with pytest.raises(ValidationError):
        FinancialRecord.model_validate(record)


@pytest.mark.parametrize("field,value", [
    ("extra", 1), ("document_type", "payment"), ("document_type", None),
    ("currency", "ZZZ"), ("currency", "usd"), ("currency", "$"),
    ("due_date", "2026-02-29"), ("due_date", "2027-13-01"),
    ("due_date", "2027-1-15"), ("due_date", "20270115"),
    ("due_date", "2027-01-15T00:00:00"),
    ("amount", True), ("amount", False), ("amount", "1234.5"),
    ("amount", float("nan")), ("amount", float("inf")), ("amount", float("-inf")),
    ("amount", {}), ("needs_human_review", "false"),
    ("needs_human_review", 0), ("needs_human_review", 1),
    ("counterparty", " "), ("reference", 42), ("reference", ""),
    ("review_reason", "Review this record please."),
])
def test_invalid_values_rejected(record, field, value):
    record[field] = value
    with pytest.raises(ValidationError):
        FinancialRecord.model_validate(record)


@pytest.mark.parametrize("field", TRANSACTION_FIELDS)
def test_missing_value_requires_review(record, field):
    record[field] = None
    with pytest.raises(ValidationError):
        FinancialRecord.model_validate(record)
    record.update(needs_human_review=True, review_reason=f"The {field} needs verification.")
    assert FinancialRecord.model_validate(record).needs_human_review


@pytest.mark.parametrize("reason", [None, "", " ", ".", "review", "x" * 241, "Check date\nplease"])
def test_review_requires_meaningful_reason(record, reason):
    record.update(needs_human_review=True, review_reason=reason)
    with pytest.raises(ValidationError):
        FinancialRecord.model_validate(record)


def test_other_cannot_retain_incidental_transaction_values(record):
    record.update(document_type="other", needs_human_review=True, review_reason="This is a newsletter.")
    with pytest.raises(ValidationError):
        FinancialRecord.model_validate(record)


def test_negative_and_zero_amounts_are_valid(record):
    for value in (-125.25, 0, 100, 9007199254740993):
        record["amount"] = value
        assert FinancialRecord.model_validate(record).amount == value


def test_leap_day(record):
    record["due_date"] = "2028-02-29"
    assert FinancialRecord.model_validate(record).due_date == "2028-02-29"


def test_safe_fallback():
    fallback = safe_fallback("The API request failed; inspect the document manually.")
    assert fallback.document_type == "other"
    assert fallback.needs_human_review
    assert all(getattr(fallback, field) is None for field in TRANSACTION_FIELDS)
    assert FinancialRecord.model_validate_json(fallback.model_dump_json()) == fallback


def test_evidence_is_internal_and_strict(envelope):
    result = ModelExtraction.model_validate(envelope)
    assert set(result.record.model_dump()) == set(FinancialRecord.model_fields)
    envelope["evidence"]["confidence"] = 1
    with pytest.raises(ValidationError):
        ModelExtraction.model_validate(envelope)
