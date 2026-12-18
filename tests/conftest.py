import copy
import json
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

from google.genai import types
import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    if sys.platform == "win32" and config.option.basetemp is None:
        run_dir = TemporaryDirectory(prefix="lepercq-tests-")
        config.add_cleanup(run_dir.cleanup)
        config.option.basetemp = str(Path(run_dir.name) / "pytest")


@pytest.fixture
def document():
    return (
        "Invoice INV-42\nSupplier: Orion Consulting Ltd\n"
        "Total payable: USD 1,234.50.\nPayment due: 15 January 2027.\n"
    )


@pytest.fixture
def record():
    return {
        "document_type": "invoice",
        "counterparty": "Orion Consulting Ltd",
        "amount": 1234.5,
        "currency": "USD",
        "due_date": "2027-01-15",
        "reference": "INV-42",
        "needs_human_review": False,
        "review_reason": None,
    }


@pytest.fixture
def envelope(record):
    return {
        "record": copy.deepcopy(record),
        "evidence": {
            "counterparty": "Supplier: Orion Consulting Ltd",
            "amount": "Total payable: USD 1,234.50.",
            "currency": "USD",
            "due_date": "Payment due: 15 January 2027.",
            "reference": "Invoice INV-42",
        },
    }


@pytest.fixture
def client_factory():
    def make(*outputs):
        responses = []
        for output in outputs:
            if isinstance(output, (Exception, types.GenerateContentResponse)):
                responses.append(output)
            else:
                text = json.dumps(output) if isinstance(output, dict) else output
                responses.append(types.GenerateContentResponse(candidates=[
                    types.Candidate(finish_reason="STOP", content=types.Content(
                        role="model", parts=[types.Part.from_text(text=text)]
                    ))
                ]))
        client = MagicMock()
        client.models.generate_content.side_effect = responses
        return client

    return make


@pytest.fixture(autouse=True)
def isolated_configuration(monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL",
                 "GOOGLE_GENAI_USE_ENTERPRISE", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("extractor.load_dotenv", lambda *args, **kwargs: None)

    def disallow_network(*args, **kwargs):
        raise AssertionError("Network access is forbidden in deterministic tests")

    monkeypatch.setattr(socket.socket, "connect", disallow_network)
