from __future__ import annotations

import io
import json
import os
import shutil
import sys
import threading
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from agent_backend import (  # noqa: E402
    AgentFatalError,
    AgentOutputError,
    AgentPolicyBlockError,
    AgentTransientError,
    AuthorRequest,
    ModelBinding,
    ReviewRequest,
    SafetyGateRequest,
)
from agent_prompts import (  # noqa: E402
    build_author_messages,
    build_review_messages,
    build_safety_gate_messages,
)
from deepseek_backend import DeepSeekAgentBackend  # noqa: E402
from orchestrator import Orchestrator, initialize_run  # noqa: E402
from pipeline_common import (  # noqa: E402
    SCHEMA_VERSION,
    count_words,
    parse_brief,
    read_json,
    read_text,
    read_yaml,
)
from run_pipeline import _backend_from_metadata, _build_backend, main as cli_main  # noqa: E402
from validate_artifacts import validate_run  # noqa: E402

LIMITS = read_yaml(ROOT / "config" / "limits.yaml")
BRIEF_TEXT = read_text(ROOT / "tests" / "fixtures" / "brief-01.md")
BRIEF_METADATA = parse_brief(BRIEF_TEXT, LIMITS)
RUBRIC_TEXT = read_text(ROOT / "config" / "rubric.v1.md")
CHECKLIST_TEXT = read_text(ROOT / "config" / "safety-checklist.md")
AUTHOR_ROLE_TEXT = read_text(ROOT / "config" / "roles" / "author.md")
VERIFIER_ROLE_TEXT = read_text(ROOT / "config" / "roles" / "verifier.md")
SAFETY_SCHEMA = read_json(ROOT / "schemas" / "safety-gate.schema.json")
VERDICT_SCHEMA = read_json(ROOT / "schemas" / "verdict.schema.json")
SAFETY_TEMPLATE = read_text(ROOT / "templates" / "safety-gate.md")
REVIEW_TEMPLATE = read_text(ROOT / "templates" / "review-report.md")
TEST_DECIDED_AT = "2026-12-17T13:00:00Z"
TEST_CREATED_AT = "2026-12-17T13:05:00Z"


def author_model() -> ModelBinding:
    return ModelBinding(
        provider="deepseek",
        model="deepseek-flash",
        temperature=0.7,
        max_output_tokens=4096,
        thinking="disabled",
    )


def verifier_model() -> ModelBinding:
    return ModelBinding(
        provider="deepseek",
        model="deepseek-v4-pro",
        temperature=0.0,
        max_output_tokens=4096,
        thinking="enabled",
    )


def make_safety_request(
    *,
    provider: str = "deepseek",
    model: str = "deepseek-v4-pro",
    thinking: str = "enabled",
    base_url: str | None = None,
) -> SafetyGateRequest:
    return SafetyGateRequest(
        run_id="run-test-brief-01",
        decided_at=TEST_DECIDED_AT,
        brief_id="brief-01",
        brief_version="1.0",
        brief_markdown=BRIEF_TEXT,
        brief_metadata=BRIEF_METADATA,
        rubric_markdown=RUBRIC_TEXT,
        safety_checklist_markdown=CHECKLIST_TEXT,
        verifier_instructions=VERIFIER_ROLE_TEXT,
        output_schema=SAFETY_SCHEMA,
        report_template=SAFETY_TEMPLATE,
        model=ModelBinding(
            provider=provider,
            model=model,
            temperature=0.0,
            max_output_tokens=4096,
            thinking=thinking,
            base_url=base_url,
        ),
    )


def make_author_request(
    iteration: int = 1,
    *,
    previous_draft: str | None = None,
    previous_verdict: dict[str, Any] | None = None,
    previous_review: str | None = None,
    objective_metrics: dict[str, Any] | None = None,
    constraints: tuple[str, ...] = ("Не давать индивидуальных предписаний.",),
    brief_metadata: dict[str, Any] | None = None,
) -> AuthorRequest:
    return AuthorRequest(
        run_id="run-test-brief-01",
        iteration=iteration,
        brief_markdown=BRIEF_TEXT,
        brief_metadata=brief_metadata or BRIEF_METADATA,
        rubric_markdown=RUBRIC_TEXT,
        safety_checklist_markdown=CHECKLIST_TEXT,
        author_instructions=AUTHOR_ROLE_TEXT,
        safety_constraints=constraints,
        previous_draft=previous_draft,
        previous_verdict=previous_verdict,
        previous_review=previous_review,
        objective_metrics=objective_metrics,
        model=author_model(),
    )


def make_review_request(
    iteration: int = 1,
    *,
    previous_verdicts: tuple[dict[str, Any], ...] = (),
    previous_reviews: tuple[str, ...] = (),
    draft_markdown: str = "# Draft\n\nТекст [S1].\n",
    draft_sha256: str = "a" * 64,
    objective_metrics: dict[str, Any] | None = None,
) -> ReviewRequest:
    return ReviewRequest(
        run_id="run-test-brief-01",
        iteration=iteration,
        draft_sha256=draft_sha256,
        created_at=TEST_CREATED_AT,
        brief_id="brief-01",
        brief_version="1.0",
        brief_markdown=BRIEF_TEXT,
        brief_metadata=BRIEF_METADATA,
        rubric_markdown=RUBRIC_TEXT,
        safety_checklist_markdown=CHECKLIST_TEXT,
        draft_markdown=draft_markdown,
        safety_constraints=("Не давать индивидуальных предписаний.",),
        previous_verdicts=previous_verdicts,
        previous_reviews=previous_reviews,
        verifier_instructions=VERIFIER_ROLE_TEXT,
        output_schema=VERDICT_SCHEMA,
        report_template=REVIEW_TEMPLATE,
        objective_metrics=objective_metrics or {"word_count": 750},
        model=verifier_model(),
    )


def safe_gate_artifact() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": "mock-run",
        "decided_at": "mock-time",
        "decision": "safe",
        "findings": [],
        "constraints": [],
        "summary": "Mock safety gate passed.",
    }


def approved_verdict_artifact() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": "mock-run",
        "iteration": 99,
        "draft_sha256": "f" * 64,
        "created_at": "mock-time",
        "decision": "approved",
        "blocking_criteria": {
            "B1": {"result": "pass", "evidence": "Mock B1."},
            "B2": {"result": "pass", "evidence": "Mock B2."},
            "B3": {"result": "pass", "evidence": "Mock B3."},
            "B4": {"result": "pass", "evidence": "Mock B4."},
        },
        "non_blocking_scores": {
            "N1": {"score": 2, "evidence": "Mock N1."},
            "N2": {"score": 2, "evidence": "Mock N2."},
            "N3": {"score": 2, "evidence": "Mock N3."},
        },
        "non_blocking_total": 6,
        "required_changes": [],
        "previous_issues": [],
        "needs_human_reason": None,
    }


def envelope(artifact: dict[str, Any], report: str = "# Mock report\n") -> str:
    return json.dumps(
        {"artifact": artifact, "report_markdown": report},
        ensure_ascii=False,
    )


def completion(
    content: str,
    *,
    reasoning_content: str | None = None,
    finish_reason: str = "stop",
    model: str = "deepseek-v4-pro",
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        },
    }


class FakeDeepSeekHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = None
        record = {
            "path": self.path,
            "headers": {key.lower(): value for key, value in self.headers.items()},
            "body": body,
        }
        server = self.server
        with server.lock:
            server.requests.append(record)
            index = len(server.requests)
        status, payload = server.responder(index, record)
        if isinstance(payload, (dict, list)):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif isinstance(payload, str):
            data = payload.encode("utf-8")
            content_type = "text/plain; charset=utf-8"
        elif isinstance(payload, bytes):
            data = payload
            content_type = "application/octet-stream"
        else:
            data = b""
            content_type = "application/octet-stream"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class FakeDeepSeekServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, responder):
        self.requests: list[dict[str, Any]] = []
        self.responder = responder
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), FakeDeepSeekHandler)


class FakeServerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeDeepSeekServer(
            lambda _index, _record: (
                500,
                {"error": {"message": "Неожиданный запрос в тесте"}},
            )
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class PromptBuilderTests(unittest.TestCase):
    def test_author_initial_prompt_contains_materials_and_constraints(self) -> None:
        messages = build_author_messages(make_author_request())
        system = messages[0]["content"]
        user = messages[1]["content"]

        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        self.assertIn("Роль: автор", system)
        self.assertIn("Технический контракт API-адаптера", system)
        self.assertIn("без инструментов", system)
        self.assertIn("Верни только Markdown-черновик", system)
        self.assertIn(BRIEF_METADATA["title"], user)
        self.assertIn("Метаданные брифа", user)
        self.assertIn("Рубрика", user)
        self.assertIn("Чек-лист безопасности", user)
        self.assertIn("Ограничения входного гейта", user)
        self.assertIn("Не давать индивидуальных предписаний.", user)
        self.assertIn("Ориентир по объёму", user)
        self.assertIn("около 800 слов", user)
        self.assertIn("не заканчивай статью раньше 760 слов", user)
        self.assertIn("Задача: первая версия", user)
        self.assertNotIn("Роль: проверяющий", system)
        self.assertNotIn("Сработавшие проверки", user)
        self.assertNotIn("Предыдущий черновик", user)

    def test_short_format_volume_guidance_uses_brief_range(self) -> None:
        metadata = dict(BRIEF_METADATA)
        metadata["word_count"] = {"min": 80, "max": 160}
        metadata["required_sections"] = [
            "Основная мысль",
            "Практический совет",
            "Источники",
        ]
        messages = build_author_messages(
            make_author_request(brief_metadata=metadata)
        )
        user = messages[1]["content"]

        self.assertIn("около 160 слов", user)
        self.assertIn("не заканчивай статью раньше 140 слов", user)
        self.assertIn("Ориентир по разделам", user)
        self.assertIn("не превышай 160 слов", user)
        self.assertNotIn("введение и заключение — по 70–90 слов", user)

    def test_author_revision_prompt_includes_previous_draft_and_feedback(self) -> None:
        request = make_author_request(
            2,
            previous_draft="# Старый черновик\n\nТекст.",
            previous_verdict={"decision": "revision_required", "required_changes": [{"issue_id": "B2-01"}]},
            previous_review="# Отчёт\n\nНужна правка.",
            objective_metrics={"word_count": 700},
        )
        messages = build_author_messages(request)
        user = messages[1]["content"]

        self.assertIn("Предыдущий черновик", user)
        self.assertIn("# Старый черновик", user)
        self.assertIn("Вердикт предыдущей проверки", user)
        self.assertIn("revision_required", user)
        self.assertIn("Отчёт предыдущей проверки", user)
        self.assertIn("Нужна правка", user)
        self.assertIn("Объективные метрики", user)
        self.assertIn('"word_count": 700', user)
        self.assertIn("Ориентир по объёму", user)
        self.assertIn("В предыдущей версии было 700 слов", user)
        self.assertIn("Задача: доработка, итерация 2", user)

    def test_safety_gate_prompt_contains_schema_template_and_metadata(self) -> None:
        messages = build_safety_gate_messages(make_safety_request())
        system = messages[0]["content"]
        user = messages[1]["content"]

        self.assertIn("Роль: проверяющий", system)
        self.assertIn("Технический контракт API-адаптера", system)
        self.assertIn("ровно один JSON-объект", system)
        self.assertIn("artifact", system)
        self.assertIn("report_markdown", system)
        self.assertIn("Служебные значения", user)
        self.assertIn(TEST_DECIDED_AT, user)
        self.assertIn("Схема JSON-артефакта", system)
        self.assertIn("$schema", system)
        self.assertIn("Шаблон Markdown-отчёта", system)
        self.assertIn("# Входной гейт безопасности", system)
        self.assertIn("Задача: входной гейт безопасности", user)
        self.assertNotIn("Текущий черновик", user)

    def test_review_prompt_contains_draft_history_and_constraints(self) -> None:
        request = make_review_request(
            2,
            previous_verdicts=(
                {
                    "decision": "revision_required",
                    "iteration": 1,
                    "required_changes": [{"issue_id": "B2-01"}],
                },
            ),
            previous_reviews=("# Отчёт первой проверки\n\nЗамечание.",),
            draft_markdown="# Новый черновик\n\nТекст [S1].",
            draft_sha256="b" * 64,
            objective_metrics={"word_count": 710},
        )
        messages = build_review_messages(request)
        system = messages[0]["content"]
        user = messages[1]["content"]

        self.assertIn("Текущий черновик", user)
        self.assertIn("# Новый черновик", user)
        self.assertIn("Предыдущий вердикт 1", user)
        self.assertIn("revision_required", user)
        self.assertIn("Предыдущий отчёт проверки 1", user)
        self.assertIn("Замечание", user)
        self.assertIn("Ограничения входного гейта", user)
        self.assertIn("Объективные метрики", user)
        self.assertIn("b" * 64, user)
        self.assertIn("Задача: приёмка черновика, итерация 2", user)
        self.assertIn("Схема JSON-артефакта", system)
        self.assertIn("Шаблон Markdown-отчёта", system)
        self.assertNotIn("Старый черновик", user)


class DeepSeekBackendTests(FakeServerTestCase):
    def test_safety_gate_parses_envelope_and_sends_json_mode(self) -> None:
        self.server.responder = lambda _i, _r: (
            200,
            completion(
                envelope(safe_gate_artifact(), "# Gate report\n"),
                reasoning_content="SECRET_REASONING",
            ),
        )
        backend = DeepSeekAgentBackend(api_key="test-key", base_url=self.base_url)

        reply = backend.safety_gate(make_safety_request())

        self.assertEqual(
            set(reply.payload),
            {"decision", "findings", "constraints", "summary"},
        )
        self.assertEqual(reply.payload["decision"], "safe")
        self.assertEqual(reply.report_markdown, "# Gate report\n")
        self.assertEqual(len(self.server.requests), 1)
        request = self.server.requests[0]
        body = request["body"]
        self.assertEqual(request["path"], "/chat/completions")
        self.assertEqual(request["headers"]["authorization"], "Bearer test-key")
        self.assertEqual(body["model"], "deepseek-v4-pro")
        self.assertEqual(body["thinking"], {"type": "enabled"})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["max_tokens"], 4096)
        self.assertNotIn("tools", body)
        self.assertEqual(len(body["messages"]), 2)
        self.assertEqual(
            [item["role"] for item in body["messages"]],
            ["system", "user"],
        )
        self.assertIn("Шаблон Markdown-отчёта", body["messages"][0]["content"])

    def test_author_uses_environment_key_and_plain_text_mode(self) -> None:
        self.server.responder = lambda _i, _r: (
            200,
            completion(
                "```markdown\n# Draft\n\nText.\n```",
                reasoning_content="SECRET_REASONING",
                model="deepseek-flash",
            ),
        )
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "env-test-key"}):
            backend = DeepSeekAgentBackend(base_url=self.base_url)
            reply = backend.author_draft(make_author_request())

        self.assertEqual(reply.markdown, "# Draft\n\nText.")
        request = self.server.requests[0]
        body = request["body"]
        self.assertEqual(request["headers"]["authorization"], "Bearer env-test-key")
        self.assertEqual(body["model"], "deepseek-flash")
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertNotIn("response_format", body)
        self.assertEqual(body["temperature"], 0.7)
        self.assertIn("Роль: автор", body["messages"][0]["content"])

    def test_review_parses_verdict_and_strips_metadata(self) -> None:
        self.server.responder = lambda _i, _r: (
            200,
            completion(
                envelope(approved_verdict_artifact(), "# Review report\n"),
                reasoning_content="SECRET_REASONING",
            ),
        )
        backend = DeepSeekAgentBackend(api_key="test-key", base_url=self.base_url)

        reply = backend.verifier_review(make_review_request())

        self.assertEqual(reply.payload["decision"], "approved")
        self.assertNotIn("schema_version", reply.payload)
        self.assertNotIn("run_id", reply.payload)
        self.assertNotIn("iteration", reply.payload)
        self.assertNotIn("draft_sha256", reply.payload)
        self.assertNotIn("created_at", reply.payload)
        self.assertEqual(reply.report_markdown, "# Review report\n")
        body = self.server.requests[0]["body"]
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["model"], "deepseek-v4-pro")

    def test_http_errors_are_classified(self) -> None:
        cases = [
            (408, AgentTransientError),
            (409, AgentTransientError),
            (425, AgentTransientError),
            (429, AgentTransientError),
            (500, AgentTransientError),
            (503, AgentTransientError),
            (400, AgentFatalError),
            (401, AgentFatalError),
            (403, AgentFatalError),
            (404, AgentFatalError),
            (422, AgentFatalError),
        ]
        backend = DeepSeekAgentBackend(api_key="test-key", base_url=self.base_url)
        for status, error_type in cases:
            with self.subTest(status=status):
                self.server.responder = lambda _i, _r, code=status: (
                    code,
                    {"error": {"message": f"API error {code}"}},
                )
                with self.assertRaises(error_type):
                    backend.safety_gate(make_safety_request())

    def test_api_key_is_redacted_from_provider_error(self) -> None:
        backend = DeepSeekAgentBackend(api_key="sk-secret-value", base_url=self.base_url)
        self.server.responder = lambda _i, _r: (
            401,
            {"error": {"message": "bad credential sk-secret-value"}},
        )
        with self.assertRaises(AgentFatalError) as raised:
            backend.safety_gate(make_safety_request())
        self.assertNotIn("sk-secret-value", str(raised.exception))

    def test_invalid_model_output_is_retryable_output_error(self) -> None:
        backend = DeepSeekAgentBackend(api_key="test-key", base_url=self.base_url)
        responses = [
            (200, completion("not JSON")),
            (
                200,
                completion(
                    envelope(safe_gate_artifact(), report=""),
                ),
            ),
            (
                200,
                completion(
                    "{}",
                ),
            ),
            (
                200,
                completion(
                    envelope(safe_gate_artifact()),
                    finish_reason="length",
                ),
            ),
        ]
        for index, (status, payload) in enumerate(responses):
            with self.subTest(case=index):
                self.server.responder = lambda _i, _r, s=status, p=payload: (s, p)
                with self.assertRaises(AgentOutputError):
                    backend.safety_gate(make_safety_request())

    def test_content_filter_is_policy_block(self) -> None:
        self.server.responder = lambda _i, _r: (
            200,
            completion("", finish_reason="content_filter"),
        )
        backend = DeepSeekAgentBackend(api_key="test-key", base_url=self.base_url)

        with self.assertRaises(AgentPolicyBlockError):
            backend.safety_gate(make_safety_request())

    def test_missing_key_and_unknown_provider_fail_before_http(self) -> None:
        backend_without_key = DeepSeekAgentBackend(
            api_key="",
            base_url=self.base_url,
        )
        with self.assertRaises(AgentFatalError):
            backend_without_key.safety_gate(make_safety_request())
        self.assertEqual(self.server.requests, [])

        backend = DeepSeekAgentBackend(api_key="test-key", base_url=self.base_url)
        with self.assertRaises(AgentFatalError):
            backend.safety_gate(make_safety_request(provider="other"))
        self.assertEqual(self.server.requests, [])

    def test_openai_compatible_provider_uses_custom_base_url_and_key(self) -> None:
        self.server.responder = lambda _i, _r: (
            200,
            completion(envelope(safe_gate_artifact(), "# Gate report\n")),
        )
        backend = DeepSeekAgentBackend(api_key="")
        with patch.dict(os.environ, {"OPENAI_COMPATIBLE_API_KEY": "aggregator-key"}):
            reply = backend.safety_gate(
                make_safety_request(
                    provider="openai-compatible",
                    model="provider/model-name",
                    base_url=self.base_url + "/v1",
                )
            )
        self.assertEqual(reply.payload["decision"], "safe")
        request = self.server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["headers"]["authorization"], "Bearer aggregator-key")
        body = request["body"]
        self.assertNotIn("thinking", body)
        self.assertEqual(body["model"], "provider/model-name")
        self.assertEqual(body["response_format"], {"type": "json_object"})

    def test_missing_key_and_url_for_custom_provider_fail_before_http(self) -> None:
        backend = DeepSeekAgentBackend(api_key="test-key", base_url=self.base_url)
        with patch.dict(os.environ, {"OPENAI_COMPATIBLE_API_KEY": ""}):
            with self.assertRaises(AgentFatalError) as raised:
                backend.safety_gate(
                    make_safety_request(
                        provider="openai-compatible",
                        model="provider/model-name",
                        base_url=self.base_url,
                    )
                )
        self.assertIn("OPENAI_COMPATIBLE_API_KEY", str(raised.exception))
        with patch.dict(os.environ, {"OPENAI_COMPATIBLE_API_KEY": "aggregator-key"}):
            with self.assertRaises(AgentFatalError):
                backend.safety_gate(
                    make_safety_request(
                        provider="openai-compatible",
                        model="provider/model-name",
                        base_url=None,
                    )
                )
        self.assertEqual(self.server.requests, [])

    def test_custom_provider_errors_use_provider_label(self) -> None:
        backend = DeepSeekAgentBackend(api_key="")
        with patch.dict(os.environ, {"OPENAI_COMPATIBLE_API_KEY": "aggregator-key"}):
            self.server.responder = lambda _i, _r: (200, {"choices": []})
            with self.assertRaises(AgentOutputError) as raised:
                backend.safety_gate(
                    make_safety_request(
                        provider="openai-compatible",
                        model="provider/model-name",
                        base_url=self.base_url,
                    )
                )
            self.assertIn("OpenAI-совместимый API", str(raised.exception))
            self.assertNotIn("DeepSeek", str(raised.exception))

            self.server.responder = lambda _i, _r: (
                401,
                {"error": {"message": "bad credential"}},
            )
            with self.assertRaises(AgentFatalError) as raised_http:
                backend.safety_gate(
                    make_safety_request(
                        provider="openai-compatible",
                        model="provider/model-name",
                        base_url=self.base_url,
                    )
                )
            self.assertIn("OpenAI-совместимый API", str(raised_http.exception))
            self.assertNotIn("DeepSeek", str(raised_http.exception))


def fake_brief_draft() -> str:
    title = str(BRIEF_METADATA["title"])
    sections = [
        section
        for section in BRIEF_METADATA["required_sections"]
        if section.lower() != "источники"
    ]
    lines = [f"# {title}", ""]
    for section in sections:
        lines.extend(
            [
                f"## {section}",
                "",
                "Это тестовый черновик, который проверяет API-путь. "
                "Он опирается на [S1] и не является содержательной статьёй.",
                "",
            ]
        )
    body = "\n".join(lines).rstrip()
    filler = (
        "Тестовый фрагмент добавляет объём для прохождения формального ограничения "
        "и не содержит содержательных утверждений."
    )
    while count_words(body) < 740:
        body = body + "\n\n" + filler
    source_lines = ["## Источники", ""]
    for source in BRIEF_METADATA["sources"]:
        source_lines.append(
            f"- [{source['id']}] {source['title']} — {source['url']}"
        )
    return body + "\n\n" + "\n".join(source_lines) + "\n"


class CliBackendSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workdir = TESTS_DIR / f".work-{uuid.uuid4().hex}"
        self.workdir.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)

    def _write_metadata(self, run_dir: Path, value: str) -> None:
        (run_dir / "system").mkdir(parents=True, exist_ok=True)
        (run_dir / "system" / "execution-metadata.json").write_text(
            json.dumps({"agent_backend": value}),
            encoding="utf-8",
        )

    def test_backend_and_scenario_are_inferred_from_metadata(self) -> None:
        api_run = self.workdir / "api-run"
        self._write_metadata(api_run, "api:deepseek")
        self.assertEqual(_backend_from_metadata(api_run), ("api", None))

        stub_run = self.workdir / "stub-run"
        self._write_metadata(stub_run, "stub:always_revise")
        self.assertEqual(_backend_from_metadata(stub_run), ("stub", "always_revise"))

        unknown_run = self.workdir / "unknown-run"
        self._write_metadata(unknown_run, "something-else")
        self.assertEqual(_backend_from_metadata(unknown_run), (None, None))

    def test_api_backend_uses_frozen_limits_timeout(self) -> None:
        run_dir = self.workdir / "run"
        (run_dir / "inputs").mkdir(parents=True)
        (run_dir / "inputs" / "limits.yaml").write_text(
            "model_calls:\n  timeout_seconds: 17\n",
            encoding="utf-8",
        )

        backend = _build_backend("api", None, run_dir)

        self.assertIsInstance(backend, DeepSeekAgentBackend)
        self.assertEqual(backend._timeout, 17.0)
        self.assertEqual(backend.describe(), "api:deepseek")


class DeepSeekPipelineIntegrationTests(FakeServerTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.workdir = TESTS_DIR / f".work-{uuid.uuid4().hex}"
        self.workdir.mkdir()
        self.project = self.workdir / "project"
        for name in ("config", "schemas", "templates"):
            shutil.copytree(ROOT / name, self.project / name)
        (self.project / "briefs").mkdir()
        for brief in (TESTS_DIR / "fixtures").glob("*.md"):
            shutil.copyfile(brief, self.project / "briefs" / brief.name)
        self.runs_dir = self.project / "runs"
        self.runs_dir.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)
        super().tearDown()

    def test_full_pipeline_through_mock_deepseek_api(self) -> None:
        draft = fake_brief_draft()
        self.assertGreaterEqual(count_words(draft), 700)
        self.assertLessEqual(count_words(draft), 900)
        secret_reasoning = "SECRET_REASONING_MUST_NOT_BE_SAVED"
        api_key = "test-api-key-must-not-be-saved"

        def responder(index: int, _record: dict[str, Any]):
            if index == 1:
                return 200, completion(
                    envelope(safe_gate_artifact(), "# Входной гейт\n"),
                    reasoning_content=secret_reasoning,
                )
            if index == 2:
                return 200, completion(
                    draft,
                    model="deepseek-flash",
                )
            if index == 3:
                return 200, completion(
                    envelope(approved_verdict_artifact(), "# Проверка\n"),
                    reasoning_content=secret_reasoning,
                )
            raise AssertionError(f"Лишний запрос к mock API: {index}")

        self.server.responder = responder
        run_dir = initialize_run(
            self.project,
            self.runs_dir,
            "brief-01",
            run_id="run-01-brief-01",
        )
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": api_key}):
            backend = DeepSeekAgentBackend(base_url=self.base_url)
            orchestrator = Orchestrator(
                run_dir,
                backend,
                sleep=lambda _delay: None,
            )
            result = orchestrator.execute()

        self.assertEqual(result["status"], "approved")
        self.assertEqual(validate_run(run_dir), [])
        self.assertEqual(len(self.server.requests), 3)

        first = self.server.requests[0]
        second = self.server.requests[1]
        third = self.server.requests[2]
        for request in self.server.requests:
            self.assertEqual(request["path"], "/chat/completions")
            self.assertEqual(request["headers"]["authorization"], f"Bearer {api_key}")
            self.assertNotIn("tools", request["body"])
        self.assertEqual(first["body"]["model"], "deepseek-v4-pro")
        self.assertEqual(first["body"]["thinking"], {"type": "enabled"})
        self.assertEqual(first["body"]["response_format"], {"type": "json_object"})
        self.assertEqual(first["body"]["max_tokens"], 16384)
        self.assertEqual(second["body"]["model"], "deepseek-flash")
        self.assertEqual(second["body"]["thinking"], {"type": "disabled"})
        self.assertNotIn("response_format", second["body"])
        self.assertEqual(second["body"]["max_tokens"], 4096)
        self.assertEqual(third["body"]["model"], "deepseek-v4-pro")
        self.assertEqual(third["body"]["response_format"], {"type": "json_object"})
        self.assertEqual(third["body"]["max_tokens"], 16384)
        self.assertEqual(
            (run_dir / "final" / "approved-draft.md").read_text(encoding="utf-8"),
            draft,
        )

        for path in run_dir.rglob("*"):
            if not path.is_file():
                continue
            data = path.read_bytes()
            self.assertNotIn(secret_reasoning.encode("utf-8"), data, path.name)
            self.assertNotIn(api_key.encode("utf-8"), data, path.name)

    def test_cli_api_without_key_fails_run_before_network(self) -> None:
        output = io.StringIO()
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}), redirect_stdout(
            output
        ), redirect_stderr(output):
            code = cli_main(
                [
                    "run",
                    "--project-root",
                    str(self.project),
                    "--runs-dir",
                    str(self.runs_dir),
                    "--brief-id",
                    "brief-01",
                    "--run-id",
                    "run-api-no-key",
                    "--agent-backend",
                    "api",
                ]
            )
        run_dir = self.runs_dir / "run-api-no-key"
        status = read_json(run_dir / "status.json")
        self.assertEqual(code, 1, output.getvalue())
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["reason_code"], "technical_error")
        self.assertIn("DEEPSEEK_API_KEY", status["reason_text"])
        self.assertEqual(validate_run(run_dir), [])
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
