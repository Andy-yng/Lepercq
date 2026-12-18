import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import tempfile

from google import genai

from extractor import (
    DEFAULT_MODEL, MAX_DOCUMENT_CHARS, ExtractionResult,
    configured_model, create_client, extract_document,
)
from schemas import FinancialRecord, safe_fallback


@dataclass(frozen=True)
class DocumentResult:
    input_path: Path
    output_path: Path
    record: FinancialRecord
    error: str | None
    written: bool


@dataclass
class BatchSummary:
    results: list[DocumentResult] = field(default_factory=list)

    @property
    def processed(self) -> int:
        return len(self.results)

    @property
    def review(self) -> int:
        return sum(item.record.needs_human_review for item in self.results)

    @property
    def failures(self) -> int:
        return sum(item.error is not None for item in self.results)

    @property
    def written(self) -> int:
        return sum(item.written for item in self.results)


def discover_files(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise ValueError("Input must be an existing directory.")
    return sorted(
        (path for path in input_dir.iterdir() if path.suffix.lower() == ".txt" and not path.is_dir()),
        key=lambda path: (path.name.casefold(), path.name),
    )


def prepare_output(files: list[Path], input_dir: Path, output_dir: Path, overwrite: bool) -> None:
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Input and output directories must be different.")
    if output_dir.is_symlink():
        raise ValueError("Output directory must not be a symbolic link.")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError("Output must be a directory.")
    names = [path.stem.casefold() for path in files]
    if len(names) != len(set(names)):
        raise ValueError("Input filenames would collide in the output directory.")
    for path in files:
        target = output_dir / path.with_suffix(".json").name
        if target.is_symlink() or target.is_dir():
            raise ValueError("An output destination is a directory or symbolic link.")
        if target.exists() and not overwrite:
            raise ValueError("Output files already exist; choose another folder or use --overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)


def read_document(path: Path) -> str:
    if path.is_symlink():
        raise OSError("Symbolic-link inputs are not supported.")
    with path.open("r", encoding="utf-8-sig") as stream:
        return stream.read(MAX_DOCUMENT_CHARS + 1)


def save_record(record: FinancialRecord, target: Path, overwrite: bool = False) -> None:
    validated = FinancialRecord.model_validate(record.model_dump())
    payload = json.dumps(validated.model_dump(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=".record-", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        if overwrite:
            if target.is_symlink() or target.is_dir():
                raise OSError("Unsafe output destination.")
            os.replace(temporary, target)
        else:
            os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def process_file(
    path: Path, target: Path, client: genai.Client | None, model: str, overwrite: bool
) -> DocumentResult:
    try:
        document = read_document(path)
        if client is None:
            raise RuntimeError("Missing Gemini client")
        result = extract_document(document, client, model)
    except (OSError, UnicodeError):
        result = ExtractionResult(
            safe_fallback("The input file could not be read as UTF-8 text; inspect it manually."),
            "unreadable input",
        )
    except Exception:
        result = ExtractionResult(
            safe_fallback("An unexpected processing error occurred; inspect this document manually."),
            "unexpected processing error",
        )
    written = False
    error = result.error
    try:
        save_record(result.record, target, overwrite)
        written = True
    except (OSError, ValueError):
        error = "could not save output" if error is None else error + "; could not save output"
    return DocumentResult(path, target, result.record, error, written)


def run_batch(
    input_dir: Path,
    output_dir: Path,
    client: genai.Client | None,
    model: str = DEFAULT_MODEL,
    overwrite: bool = False,
    files: list[Path] | None = None,
) -> BatchSummary:
    files = discover_files(input_dir) if files is None else files
    prepare_output(files, input_dir, output_dir, overwrite)
    summary = BatchSummary()
    for path in files:
        target = output_dir / path.with_suffix(".json").name
        item = process_file(path, target, client, model, overwrite)
        summary.results.append(item)
        status = item.error or ("review required" if item.record.needs_human_review else "ok")
        print(f"{json.dumps(path.name, ensure_ascii=True)}: {status}")
    print(
        f"Processed: {summary.processed}; written: {summary.written}; "
        f"requiring review: {summary.review}; failures: {summary.failures}"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract financial records from a folder of text files.")
    parser.add_argument("--input", type=Path, required=True, help="Folder containing UTF-8 .txt files")
    parser.add_argument("--output", type=Path, required=True, help="Folder for JSON records")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing matching JSON outputs")
    args = parser.parse_args(argv)
    client = None
    try:
        files = discover_files(args.input)
        if files:
            client = create_client()
        summary = run_batch(args.input, args.output, client, configured_model(), args.overwrite, files)
        return 1 if summary.failures else 0
    except ValueError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    except OSError:
        print("Directory access failed; check paths and permissions.", file=sys.stderr)
        return 2
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
