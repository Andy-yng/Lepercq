import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import main
from schemas import FinancialRecord


def test_multiple_files_sorted_and_valid_json(tmp_path, document, record, envelope, client_factory):
    source = tmp_path / "input"
    source.mkdir()
    (source / "z.TXT").write_text(document, encoding="utf-8")
    (source / "a.txt").write_text(document, encoding="utf-8-sig")
    (source / "ignore.csv").write_text("ignored")
    (source / "nested").mkdir()
    (source / "nested" / "hidden.txt").write_text(document)
    output = tmp_path / "output"
    result = main.run_batch(source, output, client_factory(envelope, envelope))
    assert [item.input_path.name for item in result.results] == ["a.txt", "z.TXT"]
    assert (result.processed, result.written, result.review, result.failures) == (2, 2, 0, 0)
    assert sorted(path.name for path in output.iterdir()) == ["a.json", "z.json"]
    for path in output.iterdir():
        payload = json.loads(path.read_text())
        assert payload == record
        assert len(payload) == 8
        assert FinancialRecord.model_validate(payload)
    assert (source / "z.TXT").read_text() == document


def test_continue_after_api_error(tmp_path, document, record, envelope, client_factory):
    source = tmp_path / "input"
    source.mkdir()
    for name in ("a.txt", "b.txt"):
        (source / name).write_text(document)
    result = main.run_batch(source, tmp_path / "output", client_factory(TimeoutError("secret-canary"), envelope))
    assert result.failures == 1
    assert result.written == 2
    assert result.results[0].record.needs_human_review
    assert result.results[1].record.model_dump() == record


@pytest.mark.parametrize("bad_contents", [b"\xff\xfe\xfd", b""])
def test_unreadable_or_empty_input_gets_fallback(tmp_path, document, envelope, client_factory, bad_contents):
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.txt").write_bytes(bad_contents)
    (source / "b.txt").write_text(document)
    result = main.run_batch(source, tmp_path / "output", client_factory(envelope))
    assert result.failures == 1
    assert result.written == 2
    assert result.results[0].record.needs_human_review
    assert result.results[0].record.amount is None
    assert result.results[1].error is None


def test_unexpected_per_document_failure_does_not_stop_batch(tmp_path, document, envelope, client_factory, monkeypatch, capsys):
    source = tmp_path / "input"
    source.mkdir()
    for name in ("a.txt", "b.txt"):
        (source / name).write_text(document)
    original = main.read_document

    def reader(path):
        if path.name == "a.txt":
            raise RuntimeError("secret-canary")
        return original(path)

    monkeypatch.setattr(main, "read_document", reader)
    result = main.run_batch(source, tmp_path / "output", client_factory(envelope))
    assert result.failures == 1
    assert result.written == 2
    assert result.results[1].error is None
    assert "secret-canary" not in capsys.readouterr().out


def test_output_write_failure_reported_and_batch_continues(tmp_path, document, envelope, client_factory, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    for name in ("a.txt", "b.txt"):
        (source / name).write_text(document)
    original = main.save_record

    def writer(record, target, overwrite=False):
        if target.name == "a.json":
            raise PermissionError("sensitive-data")
        original(record, target, overwrite)

    monkeypatch.setattr(main, "save_record", writer)
    result = main.run_batch(source, tmp_path / "output", client_factory(envelope, envelope))
    assert result.failures == 1
    assert result.written == 1
    assert not result.results[0].written
    assert result.results[1].output_path.exists()


def test_cli_empty_folder_needs_no_key(tmp_path, capsys):
    source = tmp_path / "input"
    source.mkdir()
    output = tmp_path / "output"
    assert main.main(["--input", str(source), "--output", str(output)]) == 0
    assert output.is_dir()
    assert "Processed: 0" in capsys.readouterr().out


def test_cli_missing_key_is_explicit(tmp_path, document, capsys):
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.txt").write_text(document)
    assert main.main(["--input", str(source), "--output", str(tmp_path / "output")]) == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_cli_invalid_input_and_output_paths(tmp_path, capsys):
    source = tmp_path / "input"
    assert main.main(["--input", str(source), "--output", str(tmp_path / "output")]) == 2
    source.mkdir()
    output_file = tmp_path / "file"
    output_file.write_text("unrelated content")
    assert main.main(["--input", str(source), "--output", str(output_file)]) == 2
    assert output_file.read_text() == "unrelated content"
    assert main.main(["--input", str(source), "--output", str(source)]) == 2


def test_existing_outputs_protected_unless_overwrite(tmp_path, document, envelope, client_factory):
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.txt").write_text(document)
    output = tmp_path / "output"
    output.mkdir()
    target = output / "a.json"
    target.write_text("unrelated")
    with pytest.raises(ValueError, match="already exist"):
        main.run_batch(source, output, client_factory())
    assert target.read_text() == "unrelated"
    result = main.run_batch(source, output, client_factory(envelope), overwrite=True)
    assert result.written == 1
    assert FinancialRecord.model_validate_json(target.read_text()).amount == 1234.5
    assert not list(output.glob("*.tmp"))


def test_output_name_collisions_rejected(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    with pytest.raises(ValueError, match="collide"):
        main.prepare_output([source / "a.txt", source / "A.TXT"], source, tmp_path / "output", False)


def test_atomic_save_does_not_replace_newly_created_output(tmp_path, record):
    target = tmp_path / "a.json"
    target.write_text("keep this")
    with pytest.raises(FileExistsError):
        main.save_record(FinancialRecord.model_validate(record), target)
    assert target.read_text() == "keep this"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("failure,exit_code", [(False, 0), (True, 1)])
def test_cli_exit_status_and_client_closed(tmp_path, document, envelope, client_factory, monkeypatch, failure, exit_code):
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.txt").write_text(document)
    client = client_factory(TimeoutError() if failure else envelope)
    monkeypatch.setattr(main, "create_client", lambda: client)
    assert main.main(["--input", str(source), "--output", str(tmp_path / "output")]) == exit_code
    client.close.assert_called_once()


def test_input_length_is_bounded(tmp_path):
    path = tmp_path / "large.txt"
    path.write_text("x" * (main.MAX_DOCUMENT_CHARS * 2))
    assert len(main.read_document(path)) == main.MAX_DOCUMENT_CHARS + 1


def test_save_revalidates_and_never_publishes_invalid_record(tmp_path, record):
    record["amount"] = float("nan")
    unchecked = FinancialRecord.model_construct(**record)
    target = tmp_path / "invalid.json"
    with pytest.raises(ValueError):
        main.save_record(unchecked, target)
    assert not target.exists()


def test_read_permission_error_still_produces_fallback(tmp_path, document, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    (source / "a.txt").write_text(document)
    monkeypatch.setattr(main, "read_document", Mock(side_effect=PermissionError()))
    batch = main.run_batch(source, tmp_path / "output", None)
    assert batch.failures == batch.written == 1
    assert batch.results[0].record.needs_human_review
    assert batch.results[0].record.reference is None
