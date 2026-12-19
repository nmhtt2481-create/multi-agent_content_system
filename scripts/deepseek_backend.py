"""API-бэкенд агентов для DeepSeek и OpenAI-совместимых агрегаторов.

Ключ DeepSeek читается только из DEEPSEEK_API_KEY (или передаётся тестом явно),
ключ другого OpenAI-совместимого провайдера — из OPENAI_COMPATIBLE_API_KEY.
Ключи не записываются в проектные файлы. Скрытое поле reasoning_content
отбрасывается: оркестратор получает только содержательный ответ и отчёт.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import urllib.error
import urllib.request
from collections.abc import Mapping
from urllib.parse import urlsplit

from agent_backend import (
    AgentFatalError,
    AgentOutputError,
    AgentPolicyBlockError,
    AgentReply,
    AgentTransientError,
    AuthorReply,
    AuthorRequest,
    ModelBinding,
    ReviewRequest,
    SafetyGateRequest,
)
from agent_prompts import (
    build_author_messages,
    build_review_messages,
    build_safety_gate_messages,
)
from pipeline_common import ORCHESTRATOR_VERSION

PROVIDER_ID = "deepseek"
CUSTOM_PROVIDER_ID = "openai-compatible"
API_KEY_ENV = "DEEPSEEK_API_KEY"
CUSTOM_API_KEY_ENV = "OPENAI_COMPATIBLE_API_KEY"
PROVIDER_LABELS = {
    PROVIDER_ID: "DeepSeek API",
    CUSTOM_PROVIDER_ID: "OpenAI-совместимый API",
}
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_TIMEOUT_SECONDS = 180.0
MAX_RESPONSE_BYTES = 4_000_000

_SAFETY_METADATA_FIELDS = frozenset({"schema_version", "run_id", "decided_at"})
_VERDICT_METADATA_FIELDS = frozenset(
    {"schema_version", "run_id", "iteration", "draft_sha256", "created_at"}
)


class DeepSeekAgentBackend:
    """Вызовы Chat Completions выбранного провайдера без инструментов и файлов."""

    name = "api"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url должен быть непустой строкой")
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url должен быть http(s)-адресом")
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout должен быть положительным числом")
        self._api_key = (
            api_key
            if api_key is not None
            else os.environ.get(API_KEY_ENV, "")
        ).strip()
        self._base_url = base_url.rstrip("/")
        self._timeout = float(timeout)
        self._endpoint = self._base_url + "/chat/completions"

    def describe(self) -> str:
        return f"api:{PROVIDER_ID}"

    # -- публичные методы ролей -------------------------------------------

    def safety_gate(self, request: SafetyGateRequest) -> AgentReply:
        content = self._chat(
            request.model,
            build_safety_gate_messages(request),
            json_mode=True,
        )
        artifact, report = self._parse_envelope(content)
        return AgentReply(
            payload=self._content_payload(artifact, _SAFETY_METADATA_FIELDS),
            report_markdown=report,
        )

    def author_draft(self, request: AuthorRequest) -> AuthorReply:
        content = self._chat(
            request.model,
            build_author_messages(request),
            json_mode=False,
        )
        return AuthorReply(markdown=_clean_author_markdown(content))

    def verifier_review(self, request: ReviewRequest) -> AgentReply:
        content = self._chat(
            request.model,
            build_review_messages(request),
            json_mode=True,
        )
        artifact, report = self._parse_envelope(content)
        return AgentReply(
            payload=self._content_payload(artifact, _VERDICT_METADATA_FIELDS),
            report_markdown=report,
        )

    # -- транспорт ---------------------------------------------------------

    def _chat(
        self,
        model: ModelBinding,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
    ) -> str:
        if model.provider == PROVIDER_ID:
            api_key = self._api_key
            if not api_key:
                raise AgentFatalError(
                    f"Не задана переменная окружения {API_KEY_ENV}. "
                    "API-ключ не хранится в проекте."
                )
            endpoint = self._endpoint
            provider_label = PROVIDER_LABELS[PROVIDER_ID]
            include_thinking = True
        elif model.provider == CUSTOM_PROVIDER_ID:
            api_key = os.environ.get(CUSTOM_API_KEY_ENV, "").strip()
            if not api_key:
                raise AgentFatalError(
                    f"Не задана переменная окружения {CUSTOM_API_KEY_ENV}. "
                    "API-ключ не хранится в проекте."
                )
            if not model.base_url:
                raise AgentFatalError(
                    "Для провайдера openai-compatible не указан base_url."
                )
            endpoint = _chat_endpoint(model.base_url)
            provider_label = PROVIDER_LABELS[CUSTOM_PROVIDER_ID]
            include_thinking = False
        else:
            raise AgentFatalError(
                f"API-бэкенд поддерживает провайдеров {PROVIDER_ID!r} и "
                f"{CUSTOM_PROVIDER_ID!r}, а в манифесте указан {model.provider!r}"
            )
        body: dict[str, object] = {
            "model": model.model,
            "messages": messages,
            "temperature": model.temperature,
            "max_tokens": model.max_output_tokens,
            "stream": False,
        }
        if include_thinking:
            body["thinking"] = {"type": model.thinking}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        raw = self._post(
            body,
            endpoint=endpoint,
            api_key=api_key,
            provider_label=provider_label,
        )
        return self._extract_content(raw, provider_label)

    def _post(
        self,
        body: Mapping[str, object],
        *,
        endpoint: str,
        api_key: str,
        provider_label: str,
    ) -> bytes:
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": f"content-pipeline/{ORCHESTRATOR_VERSION}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            detail = self._http_error_detail(exc, api_key)
            status = exc.code
            exc.close()
            suffix = f": {detail}" if detail else ""
            if status in (408, 409, 425, 429) or 500 <= status <= 599:
                raise AgentTransientError(
                    f"{provider_label} временно недоступен (HTTP {status}){suffix}"
                ) from None
            raise AgentFatalError(
                f"{provider_label} отклонил запрос (HTTP {status}){suffix}"
            ) from None
        except (
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            ConnectionError,
            http.client.HTTPException,
        ) as exc:
            reason = getattr(exc, "reason", exc)
            raise AgentTransientError(
                f"Сетевая ошибка при обращении к {provider_label}: {reason}"
            ) from exc

    def _http_error_detail(self, exc: urllib.error.HTTPError, api_key: str) -> str:
        try:
            raw = exc.read(65536)
        except Exception:
            return ""
        if not raw:
            return ""
        text = raw.decode("utf-8", errors="replace")
        message = _extract_error_message(text)
        if api_key:
            message = message.replace(api_key, "[REDACTED]")
        return message[:800]

    @staticmethod
    def _extract_content(raw: bytes, provider_label: str) -> str:
        if len(raw) > MAX_RESPONSE_BYTES:
            raise AgentOutputError(
                f"{provider_label}: ответ превысил допустимый размер"
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AgentOutputError(
                f"{provider_label}: ответ не является корректным UTF-8"
            ) from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AgentOutputError(
                f"{provider_label}: ответ не является корректным JSON"
            ) from exc
        if not isinstance(data, Mapping):
            raise AgentOutputError(
                f"{provider_label}: ответ должен быть JSON-объектом"
            )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AgentOutputError(f"{provider_label}: в ответе нет choices")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise AgentOutputError(
                f"{provider_label}: элемент choices имеет неверный формат"
            )
        finish_reason = choice.get("finish_reason")
        if finish_reason in ("insufficient_system_resource", "aborted"):
            raise AgentTransientError(
                f"{provider_label} прервал генерацию: {finish_reason}"
            )
        if finish_reason == "length":
            raise AgentOutputError(
                f"{provider_label} обрезал ответ по лимиту токенов"
            )
        if finish_reason == "content_filter":
            raise AgentPolicyBlockError(
                f"{provider_label} заблокировал ответ политикой содержимого"
            )
        if finish_reason not in ("stop", None):
            raise AgentOutputError(
                f"{provider_label} завершил ответ с "
                f"finish_reason={finish_reason!r}"
            )
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise AgentOutputError(f"{provider_label}: в ответе нет message")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AgentOutputError(
                f"{provider_label} вернул пустой содержательный ответ"
            )
        return content

    # -- разбор структурированных ответов ---------------------------------

    @staticmethod
    def _parse_envelope(content: str) -> tuple[dict[str, object], str]:
        data = _extract_json_object(content)
        if set(data) != {"artifact", "report_markdown"}:
            raise AgentOutputError(
                "JSON-конверт агента должен содержать ровно artifact и report_markdown"
            )
        artifact = data.get("artifact")
        report = data.get("report_markdown")
        if not isinstance(artifact, Mapping):
            raise AgentOutputError("artifact в ответе агента должен быть объектом")
        if not isinstance(report, str) or not report.strip():
            raise AgentOutputError("report_markdown в ответе агента должен быть непустой строкой")
        return dict(artifact), report

    @staticmethod
    def _content_payload(artifact: Mapping[str, object], metadata: frozenset[str]) -> dict[str, object]:
        return {key: value for key, value in artifact.items() if key not in metadata}


def _chat_endpoint(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise AgentFatalError("base_url должен быть непустой строкой")
    normalized = base_url.strip().rstrip("/")
    parsed = urlsplit(normalized)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise AgentFatalError("base_url должен быть http(s)-адресом")
    if normalized.endswith("/chat/completions"):
        return normalized
    return normalized + "/chat/completions"


def _extract_json_object(text: str) -> dict[str, object]:
    text = text.strip()
    if not text:
        raise AgentOutputError("Агент вернул пустой JSON-ответ")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise AgentOutputError("В ответе агента не найден JSON-объект") from None
        try:
            data, _end = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError as exc:
            raise AgentOutputError("Не удалось разобрать JSON-ответ агента") from exc
    if not isinstance(data, dict):
        raise AgentOutputError("Ответ агента должен быть JSON-объектом")
    return data


def _extract_error_message(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return " ".join(stripped.split())[:500]
    if isinstance(data, Mapping):
        error = data.get("error")
        if isinstance(error, Mapping):
            message = error.get("message")
            if isinstance(message, str):
                return " ".join(message.split())[:500]
        if isinstance(error, str):
            return " ".join(error.split())[:500]
        message = data.get("message")
        if isinstance(message, str):
            return " ".join(message.split())[:500]
    return "Ошибка API без текстового описания."


def _clean_author_markdown(content: str) -> str:
    text = content.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].strip() in ("```", "```markdown", "```md"):
            text = "\n".join(lines[1:-1]).strip()
    if not text:
        raise AgentOutputError("Автор вернул пустой черновик")
    return text
