# Financial document extractor

Reads UTF-8 text files and writes one JSON record per document. Missing or conflicting information triggers human review. The tool cannot send email or move funds.

## Setup

Use Python 3.11 or newer. Run these commands once from the project folder in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Set `GEMINI_API_KEY` in your local `.env`. Environment variables take precedence. The default model is `gemini-3.1-flash-lite`. To change it, set `GEMINI_MODEL` to a Gemini model that supports structured output.

## Run

```powershell
.\.venv\Scripts\python.exe main.py --input samples --output output
```

The command reads the top level of the input folder in filename order. For example, `samples/sample3.txt` becomes `output/sample3.json`. Use `--overwrite` to replace existing results. Creating new files requires a filesystem that supports hard links.

Exit code 0 means processing completed, even if some records need review. Code 1 indicates a document or write failure. Code 2 indicates a configuration or path error.

## Extraction rules

Gemini identifies the fund or supplier and returns a record with supporting excerpts. Pydantic checks the eight fields and review status. Python checks the excerpts against the document, compares monetary values and verifies supported dates. Only the record is saved.

A clear correction replaces the earlier amount. Competing totals or ambiguous dates leave the affected field empty and trigger review. Relative deadlines require a dated starting point. For distributions, `due_date` is the scheduled payment date.

Invalid responses get one retry. After two invalid responses or an API error, the tool writes a flagged `other` record with empty transaction fields. API errors are not retried.

## Tests and evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --include-edge-cases
```

Pytest runs offline. Both evaluation commands call Gemini and compare saved records with `tests/expected_outputs.json`. The four original samples cover 32 fields. The two extra cases bring the total to 48. Review reasons are scored by keywords, which can miss valid wording or negation.

## Limits

A matching excerpt can still refer to the wrong payment. Date and number formats are limited, and embedded instructions can mislead the model. Documents go to Google, so production use requires a review of privacy and retention policies.

With another week, the first priority would be a larger set of labeled notices to measure missed reviews, especially on corrected invoices and conflicting payment terms.

**AI disclosure** — OpenAI Codex generated the implementation, tests, two additional samples, expected answers and documentation. It also ran the tests and live evaluation and fixed issues found during verification.
