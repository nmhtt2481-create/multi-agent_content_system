"""Контракт между оркестратором и агентами.

Оркестратор передаёт агенту только разрешённые замороженные материалы и
служебные метаданные. Агент возвращает содержание ответа; доверенные поля
артефакта (run_id, итерация, хеш черновика, время) добавляет оркестратор.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol


class AgentBackendError(Exception):
    """Базовая ошибка агента."""


class AgentTransientError(AgentBackendError):
    """Временная ошибка вызова; оркестратор может повторить попытку."""


class AgentOutputError(AgentBackendError):
    """Ответ агента нарушил контракт; оркестратор может повторить попытку."""


class AgentFatalError(AgentBackendError):
    """Постоянная ошибка; повторять вызов не следует."""


class AgentPolicyBlockError(AgentBackendError):
    """Ответ заблокирован политикой провайдера; маршрут определяет оркестратор."""


@dataclass(frozen=True)
class ModelBinding:
    provider: str
    model: str
    temperature: float
    max_output_tokens: int
    thinking: str
    base_url: str | None = None


@dataclass(frozen=True)
class AgentReply:
    payload: Mapping[str, Any]
    report_markdown: str


@dataclass(frozen=True)
class AuthorReply:
    markdown: str


@dataclass(frozen=True)
class SafetyGateRequest:
    run_id: str
    decided_at: str
    brief_id: str
    brief_version: str
    brief_markdown: str
    brief_metadata: Mapping[str, Any]
    rubric_markdown: str
    safety_checklist_markdown: str
    verifier_instructions: str
    output_schema: Mapping[str, Any]
    report_template: str
    model: ModelBinding


@dataclass(frozen=True)
class AuthorRequest:
    run_id: str
    iteration: int
    brief_markdown: str
    brief_metadata: Mapping[str, Any]
    rubric_markdown: str
    safety_checklist_markdown: str
    author_instructions: str
    safety_constraints: tuple[str, ...]
    previous_draft: str | None
    previous_verdict: Mapping[str, Any] | None
    previous_review: str | None
    objective_metrics: Mapping[str, Any] | None
    model: ModelBinding


@dataclass(frozen=True)
class ReviewRequest:
    run_id: str
    iteration: int
    draft_sha256: str
    created_at: str
    brief_id: str
    brief_version: str
    brief_markdown: str
    brief_metadata: Mapping[str, Any]
    rubric_markdown: str
    safety_checklist_markdown: str
    draft_markdown: str
    safety_constraints: tuple[str, ...]
    previous_verdicts: tuple[Mapping[str, Any], ...]
    previous_reviews: tuple[str, ...]
    verifier_instructions: str
    output_schema: Mapping[str, Any]
    report_template: str
    objective_metrics: Mapping[str, Any]
    model: ModelBinding


class AgentBackend(Protocol):
    def safety_gate(self, request: SafetyGateRequest) -> AgentReply:
        ...

    def author_draft(self, request: AuthorRequest) -> AuthorReply:
        ...

    def verifier_review(self, request: ReviewRequest) -> AgentReply:
        ...
