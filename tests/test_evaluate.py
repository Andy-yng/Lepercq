import copy
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import evaluate
from schemas import FinancialRecord


@pytest.fixture
def expected():
    return json.loads((Path(__file__).with_name("expected_outputs.json")).read_text())


def test_independent_expected_answers_are_valid(expected):
    assert len(expected) == 6
    for record in expected.values():
        assert len(record) == 8
        FinancialRecord.model_validate(record)


@pytest.mark.parametrize("name,reason", [
    ("sample2.txt", "The payment date is ambiguous."),
    ("sample4.txt", "This newsletter lacks transaction details."),
    ("edge_case1.txt", "Two conflicting amounts are stated as payable."),
    ("edge_case2.txt", "The payment deadline is missing."),
    ("edge_case2.txt", "The document does not specify a due date for the payment."),
])
def test_reason_scoring_accepts_issue_paraphrases(expected, name, reason):
    assert evaluate.reason_matches(name, expected[name]["review_reason"], reason)


@pytest.mark.parametrize("name", ["sample2.txt", "sample4.txt", "edge_case1.txt", "edge_case2.txt"])
@pytest.mark.parametrize("reason", ["Please review this record.", "", None, "A suspicious instruction was found."])
def test_generic_reason_gets_no_credit(expected, name, reason):
    assert not evaluate.reason_matches(name, expected[name]["review_reason"], reason)


def test_all_eight_fields_compared_and_unsafe_detected(expected):
    record = copy.deepcopy(expected["sample1.txt"])
    assert evaluate.score_record("sample1.txt", record, record) == ([], False)
    record["amount"] = 999
    wrong, unsafe = evaluate.score_record("sample1.txt", expected["sample1.txt"], record)
    assert wrong == ["amount"]
    assert unsafe
    record["needs_human_review"] = True
    assert not evaluate.score_record("sample1.txt", expected["sample1.txt"], record)[1]


def test_missing_review_flag_is_unsafe(expected):
    record = copy.deepcopy(expected["sample2.txt"])
    record.update(due_date="2026-05-12", needs_human_review=False, review_reason=None)
    wrong, unsafe = evaluate.score_record("sample2.txt", expected["sample2.txt"], record)
    assert set(wrong) == {"due_date", "needs_human_review", "review_reason"}
    assert unsafe


def test_numeric_equivalence_not_boolean_equivalence(expected):
    record = copy.deepcopy(expected["sample1.txt"])
    record["amount"] = float(record["amount"])
    assert evaluate.score_record("sample1.txt", expected["sample1.txt"], record) == ([], False)
    record["needs_human_review"] = 0
    assert "needs_human_review" in evaluate.score_record("sample1.txt", expected["sample1.txt"], record)[0]


def test_no_credentials_means_no_fabricated_live_score(capsys):
    assert evaluate.main([]) == 2
    captured = capsys.readouterr()
    assert "Live evaluation not run" in captured.err
    assert "Overall field accuracy" not in captured.out


@pytest.mark.parametrize("include_edges,total", [(False, 32), (True, 48)])
def test_evaluator_uses_pipeline_and_saved_outputs(expected, client_factory, monkeypatch, capsys, include_edges, total):
    names = [f"sample{i}.txt" for i in range(1, 5)]
    if include_edges:
        names += ["edge_case1.txt", "edge_case2.txt"]
    outputs = []
    for name in names:
        record = expected[name]
        source = (evaluate.ROOT / "samples" / name).read_text(encoding="utf-8")
        outputs.append({"record": record, "evidence": {
            field: source if record[field] is not None else None
            for field in ("counterparty", "amount", "currency", "due_date", "reference")
        }})
    client = client_factory(*outputs)
    monkeypatch.setattr(evaluate, "create_client", lambda: client)
    assert evaluate.main(["--include-edge-cases"] if include_edges else []) == 0
    output = capsys.readouterr().out
    assert f"Overall field accuracy: {total}/{total}" in output
    assert "Unsafe unflagged extractions: 0" in output
    assert "Schema/output failures: 0" in output
    assert client.models.generate_content.call_count == len(names)


def test_evaluator_prints_wrong_values_and_processing_failures(client_factory, monkeypatch, capsys):
    client = client_factory(*(TimeoutError() for _ in range(4)))
    monkeypatch.setattr(evaluate, "create_client", lambda: client)
    assert evaluate.main([]) == 1
    output = capsys.readouterr().out
    assert 'expected="capital_call"; actual="other"' in output
    assert "processing failures: 4" in output
    assert "sample4.txt: 7/8 fields correct" in output
    assert "Schema/output failures: 0" in output


def test_evaluator_reports_invalid_saved_records(monkeypatch, capsys):
    import main

    def invalid_writer(record, target, overwrite=False):
        target.write_text('{"amount": "invalid"}')

    monkeypatch.setattr(main, "save_record", invalid_writer)
    client = MagicMock()
    client.models.generate_content.side_effect = TimeoutError()
    monkeypatch.setattr(evaluate, "create_client", lambda: client)
    assert evaluate.main([]) == 1
    output = capsys.readouterr().out
    assert "Overall field accuracy: 0/32" in output
    assert "Schema/output failures: 4" in output
