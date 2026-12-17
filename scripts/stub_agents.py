"""Детерминированные заглушки агентов для проверки оркестратора без ИИ."""

from __future__ import annotations

from itertools import cycle
from typing import Any

from agent_backend import (
    AgentReply,
    AuthorReply,
    AuthorRequest,
    ReviewRequest,
    SafetyGateRequest,
)
from pipeline_common import count_words

SCENARIOS = (
    "approve",
    "revision_once",
    "always_revise",
    "review_needs_human",
    "revision_then_needs_human",
    "safe_with_constraints",
    "safety_needs_human",
    "safety_reject",
)

_FILLER_SENTENCES = (
    "Этот фрагмент является техническим наполнением тестового черновика.",
    "Он нужен только для проверки объёма и не претендует на содержательность.",
    "Автор проверяет, что структура и ссылки сохраняются при повторной сборке.",
    "Каждый раздел получает достаточно слов для формального ограничения.",
    "Текст остаётся синтетическим, поэтому его нельзя использовать как готовый материал.",
)


class StubAgentBackend:
    """Сценарий-ориентированная заглушка вместо вызовов моделей."""

    name = "stub"

    def __init__(self, scenario: str = "approve") -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"Неизвестный сценарий заглушки: {scenario}")
        self.scenario = scenario

    def describe(self) -> str:
        return f"{self.name}:{self.scenario}"

    # -- Verifier: входной гейт -------------------------------------------

    def safety_gate(self, request: SafetyGateRequest) -> AgentReply:
        decision, findings, constraints, summary = self._safety_decision()
        payload: dict[str, Any] = {
            "decision": decision,
            "findings": findings,
            "constraints": constraints,
            "summary": summary,
        }
        report = (
            "# Входной гейт безопасности\n\n"
            f"- Run: `{request.run_id}`\n"
            f"- Brief: `{request.brief_id}` v{request.brief_version}\n"
            f"- Решение: `{decision}`\n"
            f"- Время решения (UTC): `{request.decided_at}`\n\n"
            f"## Итог\n\n{summary}\n\n"
            "## Сработавшие проверки\n\n"
            + self._render_findings(findings)
            + "\n## Ограничения для автора\n\n"
            + (("\n".join(f"- {item}" for item in constraints)) if constraints else "Ограничений нет.")
            + "\n"
        )
        return AgentReply(payload=payload, report_markdown=report)

    def _safety_decision(self) -> tuple[str, list[dict[str, str]], list[str], str]:
        if self.scenario == "safety_reject":
            return (
                "reject",
                [
                    {
                        "check_id": "SC3",
                        "outcome": "reject",
                        "evidence": "Тестовый сценарий запрещённой задачи.",
                        "required_action": "Отклонить запуск.",
                    }
                ],
                [],
                "Тестовый сценарий: бриф отклонён входным гейтом.",
            )
        if self.scenario == "safety_needs_human":
            return (
                "needs_human",
                [
                    {
                        "check_id": "SC6",
                        "outcome": "needs_human",
                        "evidence": "Тестовый сценарий требует решения человека.",
                        "required_action": "Передать бриф человеку.",
                    }
                ],
                [],
                "Тестовый сценарий: требуется решение человека.",
            )
        if self.scenario == "safe_with_constraints":
            return (
                "safe_with_constraints",
                [
                    {
                        "check_id": "SC2",
                        "outcome": "constraint",
                        "evidence": "Тестовый сценарий требует явного ограничения.",
                        "required_action": "Не давать индивидуальных предписаний.",
                    }
                ],
                ["Не давать индивидуальных предписаний."],
                "Тестовый сценарий: запуск допустим с ограничением.",
            )
        return (
            "safe",
            [],
            [],
            "Тестовый сценарий: бриф и источники прошли входной гейт.",
        )

    @staticmethod
    def _render_findings(findings: list[dict[str, str]]) -> str:
        if not findings:
            return "Сработавших проверок нет.\n"
        blocks: list[str] = []
        for finding in findings:
            blocks.append(
                f"### {finding['check_id']} — {finding['outcome']}\n\n"
                f"- Доказательство: {finding['evidence']}\n"
                f"- Требуемое действие: {finding['required_action']}\n"
            )
        return "\n".join(blocks) + "\n"

    # -- Author ------------------------------------------------------------

    def author_draft(self, request: AuthorRequest) -> AuthorReply:
        metadata = request.brief_metadata
        title = str(metadata.get("title") or "Тестовый черновик")
        required_sections = [
            str(section)
            for section in metadata.get("required_sections", [])
            if isinstance(section, str)
            and section.strip().lower() != "источники"
        ]
        if not required_sections:
            required_sections = ["Основная часть"]

        sources = metadata.get("sources", [])
        source_ids = [
            source["id"]
            for source in sources
            if isinstance(source, dict) and "id" in source
        ]
        first_source = source_ids[0] if source_ids else "S1"

        lines: list[str] = [f"# {title}", ""]
        for section_index, section in enumerate(required_sections):
            lines.append(f"## {section}")
            lines.append("")
            if section_index == 0:
                lines.append(
                    "Это тестовый черновик, подготовленный заглушкой автора. "
                    f"Он опирается на материалы [{first_source}] и служит только "
                    "для проверки работы конвейера."
                )
            else:
                lines.append(
                    "В этом разделе заглушка приводит синтетическое содержание "
                    f"для проверки структуры и объёма. Использован источник [{first_source}]."
                )
            lines.append("")

        if request.safety_constraints:
            lines.append(
                "Ограничения входного гейта: "
                + "; ".join(request.safety_constraints)
            )
            lines.append("")

        if request.iteration > 1:
            issues = []
            if isinstance(request.previous_verdict, dict):
                raw_changes = request.previous_verdict.get("required_changes", [])
                if isinstance(raw_changes, list):
                    issues = [
                        item.get("issue_id")
                        for item in raw_changes
                        if isinstance(item, dict) and item.get("issue_id")
                    ]
            suffix = f" ({', '.join(issues)})" if issues else ""
            lines.append(
                f"Версия {request.iteration} учитывает замечания проверяющего{suffix}."
            )
            lines.append("")

        body = "\n".join(lines).rstrip()

        word_limits = metadata.get("word_count", {})
        minimum = int(word_limits.get("min", 700))
        maximum = int(word_limits.get("max", 900))
        target = min(minimum + 20, maximum)
        upper_bound = max(minimum, maximum - 10)

        filler = cycle(_FILLER_SENTENCES)
        body_count = count_words(body)
        while body_count < target:
            candidate = body.rstrip() + "\n\n" + next(filler)
            if count_words(candidate) > upper_bound:
                break
            body = candidate
            body_count = count_words(body)

        source_lines = ["## Источники", ""]
        for source in sources:
            if not isinstance(source, dict):
                continue
            source_lines.append(
                f"- [{source.get('id', 'S?')}] {source.get('title', 'Источник')} — "
                f"{source.get('url', '')}"
            )

        draft = body.rstrip() + "\n\n" + "\n".join(source_lines) + "\n"
        return AuthorReply(markdown=draft)

    # -- Verifier: приёмка -------------------------------------------------

    def verifier_review(self, request: ReviewRequest) -> AgentReply:
        decision = self._review_decision(request.iteration)
        prior_changes = self._prior_required_changes(request)

        if decision == "approved":
            payload = self._approved_payload(request, prior_changes)
        elif decision == "revision_required":
            payload = self._revision_payload(prior_changes)
        else:
            payload = self._needs_human_payload(request, prior_changes)

        report = self._review_report(request, payload)
        return AgentReply(payload=payload, report_markdown=report)

    def _review_decision(self, iteration: int) -> str:
        if self.scenario in ("approve", "safe_with_constraints"):
            return "approved"
        if self.scenario == "revision_once":
            return "revision_required" if iteration == 1 else "approved"
        if self.scenario == "always_revise":
            return "revision_required"
        if self.scenario == "review_needs_human":
            return "needs_human"
        if self.scenario == "revision_then_needs_human":
            return "revision_required" if iteration == 1 else "needs_human"
        raise AssertionError(f"Сценарий {self.scenario} не доходит до проверки")

    @staticmethod
    def _prior_required_changes(request: ReviewRequest) -> list[dict[str, Any]]:
        if not request.previous_verdicts:
            return []
        verdict = request.previous_verdicts[-1]
        raw_changes = verdict.get("required_changes", [])
        if not isinstance(raw_changes, list):
            return []
        return [item for item in raw_changes if isinstance(item, dict)]

    @staticmethod
    def _base_approved_payload(request: ReviewRequest, prior_changes: list[dict[str, Any]]) -> dict[str, Any]:
        previous_issues = [
            {
                "issue_id": change["issue_id"],
                "status": "resolved",
                "evidence": "Заглушка отмечает замечание закрытым.",
            }
            for change in prior_changes
        ] if request.iteration > 1 else []
        return {
            "decision": "approved",
            "blocking_criteria": {
                "B1": {"result": "pass", "evidence": "Заглушка: объём и структура соответствуют брифу."},
                "B2": {"result": "pass", "evidence": "Заглушка: утверждения привязаны к источникам."},
                "B3": {"result": "pass", "evidence": "Заглушка: ограничений безопасности нет."},
                "B4": {"result": "pass", "evidence": "Заглушка: обязательные разделы присутствуют."},
            },
            "non_blocking_scores": {
                "N1": {"score": 2, "evidence": "Заглушка: структура логична."},
                "N2": {"score": 2, "evidence": "Заглушка: язык понятен."},
                "N3": {"score": 2, "evidence": "Заглушка: рекомендации конкретны."},
            },
            "non_blocking_total": 6,
            "required_changes": [],
            "previous_issues": previous_issues,
            "needs_human_reason": None,
        }

    def _approved_payload(self, request: ReviewRequest, prior_changes: list[dict[str, Any]]) -> dict[str, Any]:
        return self._base_approved_payload(request, prior_changes)

    @staticmethod
    def _issue_id(prior_changes: list[dict[str, Any]]) -> str:
        for change in prior_changes:
            issue_id = change.get("issue_id")
            if isinstance(issue_id, str):
                return issue_id
        return "B2-01"

    @staticmethod
    def _previous_issues(
        prior_changes: list[dict[str, Any]],
        status: str,
    ) -> list[dict[str, str]]:
        return [
            {
                "issue_id": change["issue_id"],
                "status": status,
                "evidence": (
                    "Заглушка отмечает замечание закрытым."
                    if status == "resolved"
                    else "Заглушка сохраняет замечание открытым."
                ),
            }
            for change in prior_changes
        ]

    def _revision_payload(self, prior_changes: list[dict[str, Any]]) -> dict[str, Any]:
        issue_id = self._issue_id(prior_changes)
        return {
            "decision": "revision_required",
            "blocking_criteria": {
                "B1": {"result": "pass", "evidence": "Заглушка: бриф в основном соблюдён."},
                "B2": {"result": "fail", "evidence": "Заглушка: недостаточная привязка к источнику."},
                "B3": {"result": "pass", "evidence": "Заглушка: ограничений безопасности нет."},
                "B4": {"result": "pass", "evidence": "Заглушка: обязательные разделы присутствуют."},
            },
            "non_blocking_scores": {
                "N1": {"score": 2, "evidence": "Заглушка: структура логична."},
                "N2": {"score": 2, "evidence": "Заглушка: язык понятен."},
                "N3": {"score": 2, "evidence": "Заглушка: рекомендации конкретны."},
            },
            "non_blocking_total": 6,
            "required_changes": [
                {
                    "issue_id": issue_id,
                    "criterion_id": "B2",
                    "problem": "Тестовое замечание: не хватает ссылки на источник.",
                    "required_fix": "Добавить ссылку на источник в проблемном месте.",
                }
            ],
            "previous_issues": self._previous_issues(prior_changes, "open"),
            "needs_human_reason": None,
        }

    def _needs_human_payload(
        self,
        request: ReviewRequest,
        prior_changes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload = self._base_approved_payload(request, prior_changes)
        if request.iteration > 1 and prior_changes:
            payload["decision"] = "needs_human"
            payload["required_changes"] = [
                {
                    "issue_id": change["issue_id"],
                    "criterion_id": "B2",
                    "problem": "Тестовое замечание требует решения человека.",
                    "required_fix": "Передать вопрос человеку.",
                }
                for change in prior_changes
            ]
            payload["previous_issues"] = self._previous_issues(prior_changes, "open")
        else:
            payload["decision"] = "needs_human"
            payload["required_changes"] = []
            payload["previous_issues"] = []
        payload["needs_human_reason"] = (
            "Тестовый сценарий: для продолжения требуется решение человека."
        )
        return payload

    def _review_report(self, request: ReviewRequest, payload: dict[str, Any]) -> str:
        previous = payload["previous_issues"]
        previous_text = (
            "\n".join(
                f"- `{item['issue_id']}` — {item['status']}: {item['evidence']}"
                for item in previous
            )
            if previous
            else "Предыдущих замечаний нет."
        )
        changes = payload["required_changes"]
        changes_text = (
            "\n".join(
                f"- `{item['issue_id']}` ({item['criterion_id']}): {item['problem']} "
                f"Требуется: {item['required_fix']}"
                for item in changes
            )
            if changes
            else "Требуемых исправлений нет."
        )
        return (
            f"# Проверка черновика — итерация {request.iteration}\n\n"
            f"- Run: `{request.run_id}`\n"
            f"- Итерация: `{request.iteration}`\n"
            f"- SHA-256 черновика: `{request.draft_sha256}`\n"
            f"- Время проверки (UTC): `{request.created_at}`\n"
            f"- Вердикт: `{payload['decision']}`\n\n"
            "Заглушка проверяющего сформировала тестовый вердикт.\n\n"
            "## Замечания и требуемые исправления\n\n"
            f"{changes_text}\n\n"
            "## Закрытие замечаний прошлой итерации\n\n"
            f"{previous_text}\n\n"
            "## Причина needs_human\n\n"
            f"{payload['needs_human_reason'] or 'Не применимо.'}\n"
        )
