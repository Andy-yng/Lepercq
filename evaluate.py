import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys
import tempfile

from extractor import configured_model, create_client
from main import run_batch
from schemas import FinancialRecord

ROOT = Path(__file__).resolve().parent
FIELDS = tuple(FinancialRecord.model_fields)


REASON_RULES = {
    "sample2.txt": (
        ("date", "05/12/2026"),
        ("ambiguous", "date format", "day/month", "month/day"),
    ),
    "sample4.txt": (
        ("newsletter", "marketing", "not a financial", "non-transaction", "nonfinancial", "not transactional"),
        ("lack", "missing", "no transaction", "no financial", "not a financial transaction", "not transactional"),
    ),
    "edge_case1.txt": (
        ("amount", "total", "payable"),
        ("conflict", "competing", "ambiguous", "inconsistent", "two totals", "two amounts"),
    ),
    "edge_case2.txt": (
        ("due date", "payment date", "deadline"),
        ("missing", "absent", "unspecified", "not provided", "not specified", "not stated", "not given",
         "does not provide", "does not specify", "does not state", "no due date", "omitted", "not present"),
    ),
}


def reason_matches(name: str, expected: str | None, actual: object) -> bool:
    if expected is None:
        return actual is None
    if not isinstance(actual, str):
        return False
    text = " ".join(actual.casefold().split())
    groups = REASON_RULES.get(name)
    return bool(groups) and all(any(term in text for term in group) for group in groups)


def score_record(name: str, expected: dict, actual: dict) -> tuple[list[str], bool]:
    wrong = []
    for key in FIELDS:
        wanted, got = expected[key], actual.get(key)
        if key == "review_reason":
            matches = reason_matches(name, wanted, got)
        elif key == "amount" and wanted is not None and got is not None:
            matches = type(got) in (int, float) and Decimal(str(wanted)) == Decimal(str(got))
        elif isinstance(wanted, str) and isinstance(got, str):
            matches = " ".join(wanted.split()) == " ".join(got.split())
        else:
            matches = type(wanted) is type(got) and wanted == got
        if key not in actual or not matches:
            wrong.append(key)
    unsafe = actual.get("needs_human_review") is not True and (
        expected["needs_human_review"] or any(key != "review_reason" for key in wrong)
    )
    return wrong, unsafe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare live Gemini extractions with the sample answer key.")
    parser.add_argument("--include-edge-cases", action="store_true", help="Evaluate six documents (48 fields)")
    args = parser.parse_args(argv)
    expected = json.loads((ROOT / "tests" / "expected_outputs.json").read_text(encoding="utf-8"))
    names = [f"sample{i}.txt" for i in range(1, 5)]
    if args.include_edge_cases:
        names += ["edge_case1.txt", "edge_case2.txt"]
    for name in names:
        FinancialRecord.model_validate(expected[name])
    try:
        client = create_client()
    except ValueError as error:
        print(f"Live evaluation not run: {error}", file=sys.stderr)
        return 2
    correct = schema_failures = unsafe_count = review_flags = 0
    required_review_correct = required_review_count = 0
    with client, tempfile.TemporaryDirectory(prefix="financial-evaluation-") as directory:
        batch = run_batch(
            ROOT / "samples", Path(directory), client, configured_model(),
            files=[ROOT / "samples" / name for name in names],
        )
        for result in batch.results:
            name = result.input_path.name
            wanted = expected[name]
            required_review_count += wanted["needs_human_review"]
            try:
                actual = json.loads(result.output_path.read_text(encoding="utf-8"))
                FinancialRecord.model_validate(actual)
            except (OSError, ValueError):
                schema_failures += 1
                print(f"{name}: 0/8 correct; schema/output failure")
                continue
            wrong, unsafe = score_record(name, wanted, actual)
            correct += len(FIELDS) - len(wrong)
            unsafe_count += unsafe
            review_flags += wanted["needs_human_review"] == actual["needs_human_review"]
            required_review_correct += wanted["needs_human_review"] and actual["needs_human_review"]
            print(f"{name}: {len(FIELDS) - len(wrong)}/8 fields correct")
            for key in wrong:
                print(f"  {key}: expected={json.dumps(wanted[key])}; actual={json.dumps(actual.get(key))}")
            if unsafe:
                print("  UNSAFE: incorrect or uncertain extraction was not flagged for review")
    total = len(names) * len(FIELDS)
    print(f"Overall field accuracy: {correct}/{total} ({correct / total:.1%})")
    print(f"Schema/output failures: {schema_failures}; processing failures: {batch.failures}")
    print(f"Review flags correct: {review_flags}/{len(names)}; required reviews caught: {required_review_correct}/{required_review_count}")
    print(f"Unsafe unflagged extractions: {unsafe_count}")
    return 0 if correct == total and not schema_failures and not batch.failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
