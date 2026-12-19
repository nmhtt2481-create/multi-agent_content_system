"""Проверка целостности и контрактов одного запуска конвейера."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pipeline_common import (
    AuditValidationError,
    PipelineCommonError,
    SchemaValidationError,
    count_words,
    load_audit_events,
    parse_brief,
    read_json,
    read_yaml,
    sha256_file,
    validate_against_schema,
)

_TERMINAL_ACTIONS = {
    "run_approved": "approved",
    "run_needs_human": "needs_human",
    "run_failed": "failed",
    "run_cancelled": "cancelled",
}
_TERMINAL_STATUSES = frozenset(_TERMINAL_ACTIONS.values())


def _safe_join(run_dir: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"недопустимый относительный путь {relative!r}")
    root = run_dir.resolve()
    full = (root / candidate).resolve()
    if not full.is_relative_to(root):
        raise ValueError(f"путь выходит за пределы запуска: {relative!r}")
    return full


def _artifact_rel(pipeline: Mapping[str, Any], key: str, field: str, iteration: int | None = None) -> str:
    value = pipeline["artifacts"][key][field]
    if iteration is not None and "{iteration" in value:
        value = value.format(iteration=iteration)
    return value


def _artifact_path(
    run_dir: Path,
    pipeline: Mapping[str, Any],
    key: str,
    field: str,
    iteration: int | None = None,
) -> Path:
    return _safe_join(run_dir, _artifact_rel(pipeline, key, field, iteration))


def _input_path_map(
    run_dir: Path,
    manifest: Mapping[str, Any],
    errors: list[str],
) -> dict[str, Path]:
    result: dict[str, Path] = {}
    raw_inputs = manifest.get("inputs")
    if not isinstance(raw_inputs, list):
        errors.append("manifest.json: inputs должен быть списком")
        return result
    for index, entry in enumerate(raw_inputs, start=1):
        if not isinstance(entry, Mapping):
            errors.append(f"manifest.json: inputs[{index}] должен быть объектом")
            continue
        input_id = entry.get("id")
        snapshot = entry.get("snapshot")
        if not isinstance(input_id, str) or not isinstance(snapshot, str):
            errors.append(f"manifest.json: inputs[{index}] без id или snapshot")
            continue
        if input_id in result:
            errors.append(f"manifest.json: вход {input_id!r} указан дважды")
            continue
        try:
            path = _safe_join(run_dir, snapshot)
        except ValueError as exc:
            errors.append(f"manifest.json: {exc}")
            continue
        result[input_id] = path
    return result


def _read_input_json(
    input_paths: Mapping[str, Path],
    input_id: str,
    errors: list[str],
) -> Mapping[str, Any] | None:
    path = input_paths.get(input_id)
    if path is None:
        errors.append(f"В manifest.json отсутствует вход {input_id}")
        return None
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        errors.append(f"Не удалось прочитать вход {input_id}: {exc}")
        return None
    if not isinstance(data, Mapping):
        errors.append(f"Вход {input_id} должен быть JSON-объектом")
        return None
    return data


def _read_input_yaml(
    input_paths: Mapping[str, Path],
    input_id: str,
    errors: list[str],
) -> Mapping[str, Any] | None:
    path = input_paths.get(input_id)
    if path is None:
        errors.append(f"В manifest.json отсутствует вход {input_id}")
        return None
    try:
        data = read_yaml(path)
    except PipelineCommonError as exc:
        errors.append(f"Не удалось прочитать вход {input_id}: {exc}")
        return None
    if not isinstance(data, Mapping):
        errors.append(f"Вход {input_id} должен быть YAML-объектом")
        return None
    return data


def _check_json(
    instance: Any,
    schema: Mapping[str, Any] | None,
    label: str,
    errors: list[str],
) -> None:
    if schema is None:
        return
    try:
        validate_against_schema(instance, schema, label)
    except SchemaValidationError as exc:
        errors.append(str(exc))


def _read_json_file(path: Path, label: str, errors: list[str]) -> Any:
    try:
        return read_json(path)
    except (OSError, ValueError) as exc:
        errors.append(f"{label}: не удалось прочитать: {exc}")
        return None


def validate_run(run_dir: Path) -> list[str]:
    """Вернуть список найденных ошибок; пустой список означает успех."""
    run_dir = Path(run_dir)
    errors: list[str] = []
    if not run_dir.is_dir():
        return [f"Каталог запуска не найден: {run_dir}"]

    manifest = _read_json_file(run_dir / "manifest.json", "manifest.json", errors)
    if manifest is None:
        return errors
    if not isinstance(manifest, Mapping):
        errors.append("manifest.json должен быть JSON-объектом")
        return errors

    input_paths = _input_path_map(run_dir, manifest, errors)
    manifest_schema = _read_input_json(input_paths, "schema_manifest", errors)
    _check_json(manifest, manifest_schema, "manifest.json", errors)

    pipeline = _read_input_yaml(input_paths, "pipeline", errors)
    limits = _read_input_yaml(input_paths, "limits", errors)
    if pipeline is None or limits is None:
        return errors

    brief_metadata = None
    brief_path = input_paths.get("brief")
    if isinstance(brief_path, Path):
        try:
            brief_metadata = parse_brief(
                brief_path.read_text(encoding="utf-8"), limits
            )
        except (OSError, UnicodeDecodeError, PipelineCommonError) as exc:
            errors.append(f"Бриф не прошёл проверку: {exc}")

    status_schema = _read_input_json(input_paths, "schema_status", errors)
    safety_gate_schema = _read_input_json(input_paths, "schema_safety_gate", errors)
    verdict_schema = _read_input_json(input_paths, "schema_verdict", errors)
    approval_schema = _read_input_json(input_paths, "schema_approval", errors)
    log_schema = _read_input_json(input_paths, "schema_log_entry", errors)

    # Входы и хеши.
    required_inputs = []
    raw_required = pipeline.get("inputs", {}).get("required", [])
    if isinstance(raw_required, list):
        required_inputs = [
            item.get("id")
            for item in raw_required
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
        ]
    for input_id in required_inputs:
        if input_id not in input_paths:
            errors.append(f"manifest.json: отсутствует обязательный вход {input_id!r}")
    for entry in manifest.get("inputs", []) if isinstance(manifest.get("inputs"), list) else []:
        if not isinstance(entry, Mapping):
            continue
        input_id = entry.get("id")
        path = input_paths.get(input_id) if isinstance(input_id, str) else None
        sha = entry.get("sha256")
        if path is None:
            continue
        if not path.is_file():
            errors.append(f"Замороженный вход отсутствует: {path}")
            continue
        if not isinstance(sha, str) or sha256_file(path) != sha:
            errors.append(f"Хеш входа не совпадает: {input_id}")

    # Статус.
    status = _read_json_file(run_dir / "status.json", "status.json", errors)
    if status is not None and not isinstance(status, Mapping):
        errors.append("status.json должен быть JSON-объектом")
        status = None
    _check_json(status, status_schema, "status.json", errors)
    if isinstance(status, Mapping) and manifest.get("run_id") != status.get("run_id"):
        errors.append("run_id в status.json не совпадает с manifest.json")

    # Аудит.
    events: list[dict[str, Any]] = []
    audit_path = _artifact_path(run_dir, pipeline, "audit_log", "path")
    if log_schema is not None:
        try:
            events = load_audit_events(
                audit_path,
                log_schema,
                expected_run_id=manifest.get("run_id")
                if isinstance(manifest.get("run_id"), str)
                else None,
            )
        except (AuditValidationError, SchemaValidationError, OSError) as exc:
            errors.append(f"audit/run.jsonl: {exc}")
    if not events:
        errors.append("Журнал аудита пуст или не прочитан")

    if events and isinstance(status, Mapping):
        last_event = events[-1]
        if status.get("last_event_id") != last_event.get("event_id"):
            errors.append("status.last_event_id не указывает на последнее событие аудита")
        if status.get("last_event_hash") != last_event.get("event_hash"):
            errors.append("status.last_event_hash не совпадает с последним событием аудита")

        terminal_event = next(
            (event for event in reversed(events) if event.get("action") in _TERMINAL_ACTIONS),
            None,
        )
        if status.get("status") in _TERMINAL_STATUSES:
            if terminal_event is None:
                errors.append("Терминальный статус без терминального события аудита")
            elif terminal_event.get("event_id") != last_event.get("event_id"):
                errors.append("Терминальный статус, но последнее событие аудита не терминальное")
            else:
                expected_status = _TERMINAL_ACTIONS[terminal_event["action"]]
                if status.get("status") != expected_status:
                    errors.append(
                        f"Статус {status.get('status')!r} не соответствует событию "
                        f"{terminal_event['action']!r}"
                    )
        elif terminal_event is not None:
            errors.append("Есть терминальное событие, но статус не терминальный")

    # Входной гейт.
    gate_artifact: Mapping[str, Any] | None = None
    gate_path = _artifact_path(run_dir, pipeline, "safety_gate", "decision")
    if gate_path.exists():
        raw = _read_json_file(gate_path, "safety/intake-gate.json", errors)
        if isinstance(raw, Mapping):
            gate_artifact = raw
            _check_json(raw, safety_gate_schema, "safety/intake-gate.json", errors)
            if raw.get("run_id") != manifest.get("run_id"):
                errors.append("safety/intake-gate.json относится к другому run_id")
        report_path = _artifact_path(run_dir, pipeline, "safety_gate", "report")
        if not report_path.is_file() or not report_path.read_text(encoding="utf-8").strip():
            errors.append("Не найден или пуст safety/intake-gate.md")

    # Черновики и вердикты.
    max_drafts = int(limits["iteration"]["max_drafts"])
    verdicts: dict[int, Mapping[str, Any]] = {}
    for iteration in range(1, max_drafts + 1):
        draft_path = _artifact_path(run_dir, pipeline, "author_draft", "path", iteration)
        verdict_path = _artifact_path(run_dir, pipeline, "verifier_review", "verdict", iteration)
        report_path = _artifact_path(run_dir, pipeline, "verifier_review", "report", iteration)
        draft_exists = draft_path.is_file()
        verdict_exists = verdict_path.is_file()

        if verdict_exists and not draft_exists:
            errors.append(f"Нет черновика для вердикта итерации {iteration}")
        if verdict_exists:
            raw = _read_json_file(
                verdict_path,
                f"verifier/verdicts/iteration-{iteration:02d}.json",
                errors,
            )
            if isinstance(raw, Mapping):
                verdicts[iteration] = raw
                _check_json(
                    raw,
                    verdict_schema,
                    f"verdict[{iteration}]",
                    errors,
                )
                if raw.get("run_id") != manifest.get("run_id"):
                    errors.append(f"Вердикт итерации {iteration} относится к другому run_id")
                if raw.get("iteration") != iteration:
                    errors.append(f"Вердикт итерации {iteration} указывает другой iteration")
                if draft_exists and raw.get("draft_sha256") != sha256_file(draft_path):
                    errors.append(f"draft_sha256 не совпадает с черновиком итерации {iteration}")
                if not report_path.is_file() or not report_path.read_text(encoding="utf-8").strip():
                    errors.append(f"Не найден или пуст отчёт проверки итерации {iteration}")
                if raw.get("decision") == "approved" and draft_exists:
                    words = count_words(draft_path.read_text(encoding="utf-8"))
                    if isinstance(brief_metadata, Mapping):
                        word_block = brief_metadata.get("word_count", {})
                        minimum = int(word_block.get("min", 0))
                        maximum = int(word_block.get("max", 0))
                        if not minimum <= words <= maximum:
                            errors.append(
                                f"approved-вердикт итерации {iteration} при объёме "
                                f"{words} слов вне диапазона {minimum}–{maximum}"
                            )
                try:
                    own_total = sum(
                        item["score"]
                        for item in raw.get("non_blocking_scores", {}).values()
                    )
                    if raw.get("non_blocking_total") != own_total:
                        errors.append(f"non_blocking_total не равен сумме оценок в вердикте {iteration}")
                except (TypeError, AttributeError, KeyError):
                    pass

    # Соответствие событий и артефактов.
    for event in events:
        action = event.get("action")
        iteration = event.get("iteration")
        if action == "safety_gate_completed":
            if gate_artifact is None:
                errors.append("Событие гейта без safety/intake-gate.json")
            elif event.get("decision") != gate_artifact.get("decision"):
                errors.append("Решение события гейта не совпадает с safety/intake-gate.json")
        elif action == "draft_created" and isinstance(iteration, int):
            try:
                draft_path = _artifact_path(run_dir, pipeline, "author_draft", "path", iteration)
            except (KeyError, ValueError):
                errors.append(f"Некорректный путь черновика для итерации {iteration}")
            else:
                if not draft_path.is_file():
                    errors.append(f"Событие draft_created без черновика итерации {iteration}")
        elif action == "review_completed" and isinstance(iteration, int):
            verdict = verdicts.get(iteration)
            if verdict is None:
                errors.append(f"Событие review_completed без вердикта итерации {iteration}")
            elif event.get("decision") != verdict.get("decision"):
                errors.append(
                    f"Решение события review_completed не совпадает с вердиктом итерации {iteration}"
                )
        elif action == "run_approved":
            if not _artifact_path(run_dir, pipeline, "approval", "path").is_file():
                errors.append("Событие run_approved без final/approval.json")

    # Акт утверждения.
    approval_path = _artifact_path(run_dir, pipeline, "approval", "path")
    final_path = _artifact_path(run_dir, pipeline, "final_draft", "path")
    approval: Mapping[str, Any] | None = None
    if approval_path.exists():
        raw = _read_json_file(approval_path, "final/approval.json", errors)
        if isinstance(raw, Mapping):
            approval = raw
            _check_json(raw, approval_schema, "final/approval.json", errors)
            if raw.get("run_id") != manifest.get("run_id"):
                errors.append("final/approval.json относится к другому run_id")
            iteration = raw.get("iteration")
            if isinstance(iteration, int):
                try:
                    reviewed = _artifact_path(
                        run_dir,
                        pipeline,
                        "author_draft",
                        "path",
                        iteration,
                    )
                    verdict_path = _artifact_path(
                        run_dir,
                        pipeline,
                        "verifier_review",
                        "verdict",
                        iteration,
                    )
                except (KeyError, ValueError):
                    errors.append("approval.json: некорректные ссылки на артефакты")
                else:
                    approved_ref = raw.get("approved_draft", {})
                    reviewed_ref = raw.get("reviewed_draft", {})
                    verdict_ref = raw.get("verdict", {})
                    if not final_path.is_file():
                        errors.append("approval.json есть, а final/approved-draft.md отсутствует")
                    else:
                        final_sha = sha256_file(final_path)
                        if approved_ref.get("sha256") != final_sha:
                            errors.append("approval.json: хеш approved_draft не совпадает с финальным файлом")
                    if not reviewed.is_file():
                        errors.append("approval.json ссылается на отсутствующий черновик")
                    else:
                        reviewed_sha = sha256_file(reviewed)
                        if reviewed_ref.get("sha256") != reviewed_sha:
                            errors.append("approval.json: хеш reviewed_draft не совпадает")
                        if approved_ref.get("sha256") != reviewed_sha:
                            errors.append("approval.json: approved_draft и reviewed_draft различаются")
                    if not verdict_path.is_file():
                        errors.append("approval.json ссылается на отсутствующий вердикт")
                    elif verdict_ref.get("sha256") != sha256_file(verdict_path):
                        errors.append("approval.json: хеш вердикта не совпадает")
            if isinstance(status, Mapping) and status.get("status") != "approved":
                errors.append("approval.json существует, но статус запуска не approved")

    if isinstance(status, Mapping) and status.get("status") == "approved":
        if approval is None:
            errors.append("Статус approved без final/approval.json")
        if not final_path.is_file():
            errors.append("Статус approved без final/approved-draft.md")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверить артефакты запуска конвейера.")
    parser.add_argument("run_dir", type=Path, help="Каталог runs/<run_id>")
    args = parser.parse_args(argv)
    errors = validate_run(args.run_dir)
    if errors:
        print(f"Проверка не пройдена: {len(errors)} ошибок")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Проверка пройдена.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
