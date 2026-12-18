from dataclasses import dataclass
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
import httpx2
from pydantic import ValidationError

from grounding import ground_record
from prompts import SYSTEM_PROMPT
from schemas import FinancialRecord, ModelExtraction, safe_fallback

DEFAULT_MODEL = "gemini-3.1-flash-lite"
MAX_DOCUMENT_CHARS = 60_000
REQUEST_TIMEOUT_SECONDS = 30.0
MAX_OUTPUT_TOKENS = 4096


@dataclass(frozen=True)
class ExtractionResult:
    record: FinancialRecord
    error: str | None = None
    attempts: int = 0


def create_client() -> genai.Client:
    load_dotenv(Path(__file__).with_name(".env"), override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "replace-with-your-api-key":
        raise ValueError("Set GEMINI_API_KEY in the environment or the project's .env file.")
    return genai.Client(
        api_key=key,
        enterprise=False,
        http_options=types.HttpOptions(
            base_url="https://generativelanguage.googleapis.com",
            api_version="v1beta",
            timeout=int(REQUEST_TIMEOUT_SECONDS * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def configured_model() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def parse_response(text: str) -> ModelExtraction:
    def reject_constant(value: str) -> None:
        raise ValueError("non-finite JSON number")

    data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=reject_constant)
    return ModelExtraction.model_validate(data)


def request_extraction(
    document: str, client: genai.Client, model: str, feedback: str
) -> ModelExtraction:
    response = client.models.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=[types.Part.from_text(text=document)])],
        config={
            "system_instruction": SYSTEM_PROMPT + feedback,
            "response_mime_type": "application/json",
            "response_json_schema": ModelExtraction.model_json_schema(),
            "candidate_count": 1,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "automatic_function_calling": {"disable": True},
            "automatic_continuation": False,
            "store": False,
        },
    )
    if (
        not response.candidates
        or len(response.candidates) != 1
        or response.candidates[0].finish_reason != types.FinishReason.STOP
    ):
        raise ValueError("empty, refused, or incomplete response")
    content = response.candidates[0].content
    if not content or not content.parts:
        raise ValueError("missing response content")
    text = "".join(part.text for part in content.parts if part.text and not part.thought)
    return parse_response(text)


def extract_document(document: str, client: genai.Client, model: str = DEFAULT_MODEL) -> ExtractionResult:
    if not document.strip():
        return ExtractionResult(safe_fallback("The document is empty; inspect the input file."), "empty document")
    if len(document) > MAX_DOCUMENT_CHARS:
        return ExtractionResult(
            safe_fallback("The document exceeds the input size limit; review it manually."),
            "document too large",
        )
    feedback = ""
    for attempt in (1, 2):
        try:
            extraction = request_extraction(document, client, model, feedback)
        except (errors.APIError, httpx2.TransportError, TimeoutError, ConnectionError):
            reason = "The LLM request failed; check API access and retry the document."
            return ExtractionResult(safe_fallback(reason), "LLM request failed", attempt)
        except (ValueError, RecursionError) as error:
            if isinstance(error, ValidationError):
                details = [
                    f"{'.'.join(map(str, item['loc'])) or 'record'}: {item['type']}"
                    for item in error.errors(include_input=False, include_context=False)[:6]
                ]
                detail = "; ".join(details)
            else:
                detail = "response must be complete JSON with unique keys and finite numbers"
            feedback = "\nPrevious response failed local validation: " + detail + ". Return a corrected extraction."
            continue
        return ExtractionResult(ground_record(extraction, document), attempts=attempt)
    return ExtractionResult(
        safe_fallback("The LLM returned invalid output twice; extract this document manually."),
        "invalid model output after two attempts",
        2,
    )
