from datetime import date
import math
import re
from typing import Literal, Self

import pycountry
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

TRANSACTION_FIELDS = ("counterparty", "amount", "currency", "due_date", "reference")


class FinancialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    document_type: Literal["capital_call", "distribution_notice", "invoice", "other"]
    counterparty: str | None
    amount: int | float | None
    currency: str | None
    due_date: str | None
    reference: str | None
    needs_human_review: bool
    review_reason: str | None

    @field_validator("amount", mode="before")
    @classmethod
    def valid_amount(cls, value: object) -> object:
        if value is not None and (
            type(value) not in (int, float)
            or (isinstance(value, float) and not math.isfinite(value))
        ):
            raise ValueError("amount must be a finite JSON number or null")
        return value

    @field_validator("counterparty", "reference", "review_reason")
    @classmethod
    def nonblank_text(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or len(value) > 240):
            raise ValueError("text must be nonblank and at most 240 characters")
        return value

    @field_validator("currency")
    @classmethod
    def iso_currency(cls, value: str | None) -> str | None:
        if value is not None and (
            not re.fullmatch(r"[A-Z]{3}", value)
            or pycountry.currencies.get(alpha_3=value) is None
        ):
            raise ValueError("currency must be an uppercase ISO 4217 code")
        return value

    @field_validator("due_date")
    @classmethod
    def iso_date(cls, value: str | None) -> str | None:
        if value is not None:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise ValueError("due_date must use YYYY-MM-DD")
            date.fromisoformat(value)
        return value

    @model_validator(mode="after")
    def consistent_review(self) -> Self:
        missing = any(getattr(self, field) is None for field in TRANSACTION_FIELDS)
        if missing and not self.needs_human_review:
            raise ValueError("missing transaction fields require human review")
        if self.needs_human_review:
            if (
                self.review_reason is None
                or len(self.review_reason.split()) < 3
                or "\n" in self.review_reason
            ):
                raise ValueError("human review requires a short meaningful reason")
        elif self.review_reason is not None:
            raise ValueError("review_reason must be null when review is false")
        if self.document_type == "other" and any(
            getattr(self, field) is not None for field in TRANSACTION_FIELDS
        ):
            raise ValueError("other documents must have null transaction fields")
        return self


class SourceEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    counterparty: str | None
    amount: str | None
    currency: str | None
    due_date: str | None
    reference: str | None


class ModelExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    record: FinancialRecord
    evidence: SourceEvidence


def safe_fallback(reason: str) -> FinancialRecord:
    return FinancialRecord(
        document_type="other",
        counterparty=None,
        amount=None,
        currency=None,
        due_date=None,
        reference=None,
        needs_human_review=True,
        review_reason=reason,
    )
