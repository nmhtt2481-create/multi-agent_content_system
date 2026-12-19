"""Файловый оркестратор конвейера; агенты инжектируются через AgentBackend."""

from __future__ import annotations

import os
import re
import shutil
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar

from agent_backend import (
    AgentBackend,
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
from model_selection import ModelSelectionError, load_registry, load_selection
from pipeline_common import (
    GENESIS_HASH,
    ORCHESTRATOR_VERSION,
    SCHEMA_VERSION,
    BriefValidationError,
    PipelineCommonError,
    SchemaValidationError,
    canonical_json,
    compute_event_hash,
    count_words,
    load_audit_events,
    normalize_document,
    parse_brief,
    read_json,
    read_text,
    read_yaml,
    sha256_bytes,
    sha256_file,
    utc_now,
    validate_against_schema,
    write_bytes_atomic,
    write_document_atomic,
    write_json_atomic,
    write_text_atomic,
)

_T = TypeVar("_T")

_RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,127}$")
_BRIEF_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")

_TERMINAL_ACTIONS: dict[str, str] = {
    "run_approved": "approved",
    "run_needs_human": "needs_human",
    "run_failed": "failed",
    "run_cancelled": "cancelled",
}
_TERMINAL_STATUSES = frozenset(_TERMINAL_ACTIONS.values())


class OrchestratorError(Exception):
    """Базовая ошибка оркестратора."""


class PreflightError(OrchestratorError):
    """Ошибка подготовки запуска до его создания."""


class RunConsistencyError(OrchestratorError):
    """Артефакты запуска противоречат друг другу."""


class AgentCallFailed(OrchestratorError):
    """Агент не вернул пригодный результат после разрешённых попыток."""

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        role: str,
        iteration: int,
        policy_block: bool = False,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.role = role
        self.iteration = iteration
        self.policy_block = policy_block


# ---------------------------------------------------------------------------
# Пути, события и статусы
# ---------------------------------------------------------------------------


def _safe_relative_path(
    root: Path,
    relative: str,
    context: str,
    *,
    error_type: type[Exception] = PreflightError,
) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise error_type(f"{context}: путь должен быть непустой строкой")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise error_type(f"{context}: путь должен быть относительным и без '..'")
    root_resolved = Path(root).resolve()
    full = (root_resolved / candidate).resolve()
    try:
        full.relative_to(root_resolved)
    except ValueError as exc:
        raise error_type(f"{context}: путь выходит за пределы корня") from exc
    return full


def _artifact_relative(
    pipeline: Mapping[str, Any],
    key: str,
    field: str,
    *,
    iteration: int | None = None,
) -> str:
    try:
        value = pipeline["artifacts"][key][field]
    except (KeyError, TypeError) as exc:
        raise PreflightError(f"Конфигурация: отсутствует artifacts.{key}.{field}") from exc
    if not isinstance(value, str) or not value:
        raise PreflightError(f"Конфигурация: artifacts.{key}.{field} должен быть строкой")
    if iteration is not None and "{iteration" in value:
        try:
            value = value.format(iteration=iteration)
        except (KeyError, ValueError) as exc:
            raise PreflightError(
                f"Конфигурация: некорректный шаблон пути artifacts.{key}.{field}"
            ) from exc
    return value


def _artifact_path(
    run_dir: Path,
    pipeline: Mapping[str, Any],
    key: str,
    field: str,
    *,
    iteration: int | None = None,
) -> Path:
    relative = _artifact_relative(pipeline, key, field, iteration=iteration)
    return _safe_relative_path(
        run_dir,
        relative,
        f"Артефакт {key}.{field}",
        error_type=RunConsistencyError,
    )


def _event_for_status(
    audit_events: list[Mapping[str, Any]],
    event: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    if not audit_events:
        raise RunConsistencyError("Журнал аудита пуст")
    if event is None:
        event = audit_events[-1]
    if event.get("event_id") != audit_events[-1].get("event_id"):
        raise RunConsistencyError("Событие статуса не является последним событием аудита")
    return event


def _status_payload(
    *,
    run_id: str,
    status: str,
    stage: str,
    iteration: int,
    created_at: str,
    updated_at: str,
    event: Mapping[str, Any],
    reason_code: str | None = None,
    reason_text: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "status": status,
        "stage": stage,
        "iteration": iteration,
        "created_at": created_at,
        "updated_at": updated_at,
        "last_event_id": event["event_id"],
        "last_event_hash": event["event_hash"],
        "reason_code": reason_code,
        "reason_text": reason_text,
    }


def _next_run_id(runs_dir: Path, brief_id: str) -> str:
    highest = 0
    if runs_dir.is_dir():
        for child in runs_dir.iterdir():
            if not child.is_dir():
                continue
            match = re.match(r"^run-(\d+)-", child.name)
            if match:
                highest = max(highest, int(match.group(1)))
    return f"run-{highest + 1:02d}-{brief_id}"


def next_run_id(runs_dir: Path, brief_id: str) -> str:
    """Подобрать следующий свободный run_id для брифа."""
    _validate_brief_id(brief_id)
    return _next_run_id(Path(runs_dir), brief_id)


def _validate_brief_id(brief_id: str) -> None:
    if not isinstance(brief_id, str) or not _BRIEF_ID_RE.fullmatch(brief_id):
        raise PreflightError(f"Недопустимый brief_id: {brief_id!r}")


def _validate_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise PreflightError(f"Недопустимый run_id: {run_id!r}")


def _source_schema(
    project_root: Path,
    pipeline: Mapping[str, Any],
    artifact_key: str,
    field: str,
) -> Mapping[str, Any]:
    relative = _artifact_relative_raw(pipeline, artifact_key, field)
    path = _safe_relative_path(project_root, relative, f"Схема {artifact_key}.{field}")
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        raise PreflightError(f"Не удалось прочитать схему {relative}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise PreflightError(f"Схема {relative} должна быть JSON-объектом")
    return data


def _artifact_relative_raw(pipeline: Mapping[str, Any], key: str, field: str) -> str:
    try:
        value = pipeline["artifacts"][key][field]
    except (KeyError, TypeError) as exc:
        raise PreflightError(f"Конфигурация: отсутствует artifacts.{key}.{field}") from exc
    if not isinstance(value, str) or not value:
        raise PreflightError(f"Конфигурация: artifacts.{key}.{field} должен быть строкой")
    return value


class AuditLog:
    """Append-only журнал с последовательными событиями и цепочкой хешей."""

    def __init__(
        self,
        path: Path,
        schema: Mapping[str, Any],
        run_id: str,
    ) -> None:
        self.path = Path(path)
        self.schema = schema
        self.run_id = run_id
        self.events: list[dict[str, Any]] = load_audit_events(
            self.path,
            schema,
            expected_run_id=run_id,
        )

    def append(
        self,
        *,
        stage: str,
        actor: str,
        action: str,
        iteration: int,
        decision: str | None = None,
        reason: str | None = None,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        previous_hash = self.events[-1]["event_hash"] if self.events else GENESIS_HASH
        event: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "event_id": len(self.events) + 1,
            "run_id": self.run_id,
            "timestamp": timestamp or utc_now(),
            "stage": stage,
            "actor": actor,
            "action": action,
            "iteration": iteration,
            "decision": decision,
            "reason": reason,
            "previous_hash": previous_hash,
        }
        event["event_hash"] = compute_event_hash(event)
        validate_against_schema(event, self.schema, "audit/run.jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json(event) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self.events.append(event)
        return event


# ---------------------------------------------------------------------------
# Инициализация запуска
# ---------------------------------------------------------------------------


def _load_project_config(project_root: Path) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    pipeline = read_yaml(project_root / "config" / "pipeline.yaml")
    limits = read_yaml(project_root / "config" / "limits.yaml")

    if not isinstance(pipeline, Mapping):
        raise PreflightError("pipeline.yaml должен содержать объект")
    if not isinstance(limits, Mapping):
        raise PreflightError("limits.yaml должен содержать объект")

    for key in ("pipeline_id", "pipeline_version", "inputs", "models", "artifacts", "statuses"):
        if key not in pipeline:
            raise PreflightError(f"pipeline.yaml: отсутствует раздел {key!r}")
    for key in ("iteration", "deliverable", "model_calls"):
        if key not in limits:
            raise PreflightError(f"limits.yaml: отсутствует раздел {key!r}")

    required_inputs = pipeline["inputs"].get("required") if isinstance(pipeline["inputs"], Mapping) else None
    if not isinstance(required_inputs, list) or not required_inputs:
        raise PreflightError("pipeline.yaml: inputs.required должен быть непустым списком")
    if not isinstance(pipeline["models"], Mapping):
        raise PreflightError("pipeline.yaml: models должен быть объектом")
    if not isinstance(pipeline["artifacts"], Mapping):
        raise PreflightError("pipeline.yaml: artifacts должен быть объектом")
    if not isinstance(pipeline["statuses"], Mapping):
        raise PreflightError("pipeline.yaml: statuses должен быть объектом")
    if not isinstance(limits["iteration"], Mapping) or "max_revisions" not in limits["iteration"]:
        raise PreflightError("limits.yaml: нет iteration.max_revisions")
    if not isinstance(limits["model_calls"], Mapping) or "max_attempts" not in limits["model_calls"]:
        raise PreflightError("limits.yaml: нет model_calls.max_attempts")

    return pipeline, limits


def _find_brief_entry(pipeline: Mapping[str, Any]) -> Mapping[str, Any]:
    matches = [
        entry
        for entry in pipeline["inputs"]["required"]
        if isinstance(entry, Mapping) and entry.get("id") == "brief"
    ]
    if len(matches) != 1:
        raise PreflightError("pipeline.yaml: должен быть ровно один вход с id='brief'")
    return matches[0]


def _resolve_brief_source(
    project_root: Path,
    pipeline: Mapping[str, Any],
    brief_id: str,
) -> tuple[Path, str]:
    _validate_brief_id(brief_id)
    entry = _find_brief_entry(pipeline)
    raw_source = entry.get("source")
    if not isinstance(raw_source, str) or not raw_source:
        raise PreflightError("pipeline.yaml: вход brief не содержит source")
    source_relative = raw_source.replace("{brief_id}", brief_id)
    if source_relative == raw_source and "{brief_id}" not in raw_source:
        raise PreflightError("pipeline.yaml: source брифа должен содержать {brief_id}")
    full_path = _safe_relative_path(project_root, source_relative, "Путь к брифу")
    if not full_path.is_file():
        raise PreflightError(f"Файл брифа не найден: {source_relative}")
    return full_path, Path(source_relative).as_posix()


def _read_brief(
    project_root: Path,
    pipeline: Mapping[str, Any],
    limits: Mapping[str, Any],
    brief_id: str,
) -> tuple[Path, str, bytes, str, Mapping[str, Any]]:
    path, source_relative = _resolve_brief_source(project_root, pipeline, brief_id)
    try:
        data = path.read_bytes()
        text = data.decode("utf-8")
    except OSError as exc:
        raise PreflightError(f"Не удалось прочитать бриф {source_relative}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise PreflightError(f"Бриф {source_relative} должен быть в UTF-8") from exc
    try:
        metadata = parse_brief(text, limits)
    except BriefValidationError as exc:
        raise PreflightError(f"Бриф {source_relative}: {exc}") from exc
    if metadata["brief_id"] != brief_id:
        raise PreflightError(
            f"brief_id в CLI ({brief_id!r}) не совпадает с brief_id в шапке "
            f"({metadata['brief_id']!r})"
        )
    return path, source_relative, data, text, metadata


def _resolve_model_bindings(
    project_root: Path,
    pipeline: Mapping[str, Any],
) -> Mapping[str, Any]:
    models = pipeline["models"]
    registry_path = _safe_relative_path(
        project_root,
        models.get("registry_file"),
        "models.registry_file",
    )
    selection_path = _safe_relative_path(
        project_root,
        models.get("selection_file"),
        "models.selection_file",
    )
    try:
        registry = load_registry(registry_path)
        selection = load_selection(selection_path, registry)
    except ModelSelectionError as exc:
        raise PreflightError(f"Выбор моделей: {exc}") from exc

    result: dict[str, Any] = {}
    for role in ("author", "verifier"):
        if role not in models or not isinstance(models[role], Mapping):
            raise PreflightError(f"pipeline.yaml: отсутствуют models.{role}")
        generation = models[role].get("generation")
        if not isinstance(generation, Mapping):
            raise PreflightError(f"pipeline.yaml: отсутствует models.{role}.generation")
        result[role] = {
            "provider": selection[role]["provider"],
            "model": selection[role]["model"],
            "generation": dict(generation),
        }
        if "base_url" in selection[role]:
            result[role]["base_url"] = selection[role]["base_url"]
    return result


def _input_version(entry: Mapping[str, Any], brief_metadata: Mapping[str, Any]) -> str:
    if entry.get("version_source") == "brief_frontmatter":
        version = brief_metadata["brief_version"]
    elif "version_source" in entry:
        raise PreflightError(
            f"pipeline.yaml: неизвестный version_source у входа {entry.get('id')!r}"
        )
    else:
        version = entry.get("version")
    if not isinstance(version, str) or not version:
        raise PreflightError(f"pipeline.yaml: у входа {entry.get('id')!r} нет версии")
    return version


def _collect_inputs(
    project_root: Path,
    pipeline: Mapping[str, Any],
    brief_id: str,
    brief_source_relative: str,
    brief_bytes: bytes,
    brief_metadata: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[tuple[str, bytes]], Mapping[str, str]]:
    input_dir_value = pipeline["inputs"].get("directory")
    if not isinstance(input_dir_value, str) or not input_dir_value:
        raise PreflightError("pipeline.yaml: inputs.directory должен быть строкой")
    input_dir_rel = Path(input_dir_value)
    if input_dir_rel.is_absolute() or ".." in input_dir_rel.parts:
        raise PreflightError("pipeline.yaml: inputs.directory должен быть относительным")
    input_dir_rel_posix = input_dir_rel.as_posix()

    manifest_inputs: list[dict[str, Any]] = []
    snapshot_files: list[tuple[str, bytes]] = []
    snapshot_to_id: dict[str, str] = {}
    ids: set[str] = set()

    for index, entry in enumerate(pipeline["inputs"]["required"], start=1):
        if not isinstance(entry, Mapping):
            raise PreflightError(f"pipeline.yaml: inputs.required[{index}] должен быть объектом")
        input_id = entry.get("id")
        source_raw = entry.get("source")
        snapshot = entry.get("snapshot")
        if not isinstance(input_id, str) or not input_id:
            raise PreflightError(f"pipeline.yaml: inputs.required[{index}].id не задан")
        if input_id in ids:
            raise PreflightError(f"pipeline.yaml: вход {input_id!r} указан дважды")
        ids.add(input_id)
        if not isinstance(source_raw, str) or not source_raw:
            raise PreflightError(f"pipeline.yaml: вход {input_id!r} не содержит source")
        if not isinstance(snapshot, str) or not snapshot:
            raise PreflightError(f"pipeline.yaml: вход {input_id!r} не содержит snapshot")
        if snapshot.startswith(input_dir_rel_posix + "/") or ".." in Path(snapshot).parts:
            raise PreflightError(f"pipeline.yaml: недопустимый snapshot у входа {input_id!r}")
        if Path(snapshot).is_absolute():
            raise PreflightError(f"pipeline.yaml: недопустимый snapshot у входа {input_id!r}")
        if snapshot in snapshot_to_id:
            raise PreflightError(f"pipeline.yaml: snapshot {snapshot!r} указан дважды")
        snapshot_to_id[snapshot] = input_id

        if input_id == "brief":
            source_relative = brief_source_relative
            data = brief_bytes
        else:
            source_relative = source_raw.replace("{brief_id}", brief_id)
            source_full = _safe_relative_path(
                project_root,
                source_relative,
                f"Источник входа {input_id}",
            )
            if not source_full.is_file():
                raise PreflightError(f"Не найден вход {input_id}: {source_relative}")
            try:
                data = source_full.read_bytes()
            except OSError as exc:
                raise PreflightError(f"Не удалось прочитать вход {input_id}: {exc}") from exc

        version = _input_version(entry, brief_metadata)
        sha = sha256_bytes(data)
        manifest_inputs.append(
            {
                "id": input_id,
                "version": version,
                "source": Path(source_relative).as_posix(),
                "snapshot": f"{input_dir_rel_posix}/{snapshot}",
                "sha256": sha,
            }
        )
        snapshot_files.append((snapshot, data))

    return manifest_inputs, snapshot_files, snapshot_to_id


def _ensure_run_directories(run_dir: Path, pipeline: Mapping[str, Any]) -> None:
    input_dir_rel = pipeline["inputs"]["directory"]
    (run_dir / input_dir_rel).mkdir(parents=True, exist_ok=True)

    for artifact in pipeline["artifacts"].values():
        if not isinstance(artifact, Mapping):
            continue
        for field in ("path", "decision", "report", "verdict"):
            value = artifact.get(field)
            if isinstance(value, str):
                rel = value.format(iteration=1) if "{iteration" in value else value
                target = _safe_relative_path(
                    run_dir,
                    rel,
                    f"Артефакт {field}",
                    error_type=PreflightError,
                )
                target.parent.mkdir(parents=True, exist_ok=True)
        directory = artifact.get("directory")
        if isinstance(directory, str):
            target = _safe_relative_path(
                run_dir,
                directory,
                "Каталог артефакта",
                error_type=PreflightError,
            )
            target.mkdir(parents=True, exist_ok=True)


def save_initial_metadata(run_dir: Path, pipeline: Mapping[str, Any], run_id: str, now: str) -> None:
    path = _artifact_path(
        run_dir,
        pipeline,
        "execution_metadata",
        "path",
    )
    write_json_atomic(
        path,
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "orchestrator_version": ORCHESTRATOR_VERSION,
            "pipeline_version": pipeline["pipeline_version"],
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "agent_backend": None,
            "last_updated_at": now,
        },
    )


def initialize_run(
    project_root: Path,
    runs_dir: Path,
    brief_id: str,
    *,
    run_id: str | None = None,
) -> Path:
    """Провести preflight и создать замороженный queued-запуск."""
    project_root = Path(project_root).resolve()
    runs_dir = Path(runs_dir)
    _validate_brief_id(brief_id)
    if run_id is None:
        run_id = _next_run_id(runs_dir, brief_id)
    _validate_run_id(run_id)

    pipeline, limits = _load_project_config(project_root)
    _brief_path, brief_source_relative, brief_bytes, _brief_text, brief_metadata = _read_brief(
        project_root,
        pipeline,
        limits,
        brief_id,
    )
    models = _resolve_model_bindings(project_root, pipeline)
    manifest_inputs, snapshot_files, _ = _collect_inputs(
        project_root,
        pipeline,
        brief_id,
        brief_source_relative,
        brief_bytes,
        brief_metadata,
    )

    now = utc_now()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "pipeline_id": pipeline["pipeline_id"],
        "pipeline_version": pipeline["pipeline_version"],
        "created_at": now,
        "brief": {
            "id": brief_metadata["brief_id"],
            "version": brief_metadata["brief_version"],
        },
        "orchestrator": {
            "version": ORCHESTRATOR_VERSION,
            "commit": None,
        },
        "models": models,
        "inputs": manifest_inputs,
    }
    manifest_schema = _source_schema(project_root, pipeline, "manifest", "schema")
    try:
        validate_against_schema(manifest, manifest_schema, "manifest.json")
    except SchemaValidationError as exc:
        raise PreflightError(str(exc)) from exc

    status_schema = _source_schema(project_root, pipeline, "status", "schema")
    log_schema = _source_schema(project_root, pipeline, "audit_log", "entry_schema")

    run_dir = runs_dir / run_id
    if run_dir.exists():
        raise PreflightError(f"Каталог запуска уже существует: {run_dir}")
    run_dir.mkdir(parents=True)
    try:
        _ensure_run_directories(run_dir, pipeline)
        for snapshot, data in snapshot_files:
            target = run_dir / pipeline["inputs"]["directory"] / snapshot
            write_bytes_atomic(target, data)
            if sha256_file(target) != sha256_bytes(data):
                raise PreflightError(f"Хеш скопированного файла не совпал: {snapshot}")

        manifest_path = _artifact_path(run_dir, pipeline, "manifest", "path")
        write_json_atomic(manifest_path, manifest)
        save_initial_metadata(run_dir, pipeline, run_id, now)

        audit = AuditLog(
            _artifact_path(run_dir, pipeline, "audit_log", "path"),
            log_schema,
            run_id,
        )
        event = audit.append(
            stage="intake",
            actor="orchestrator",
            action="run_created",
            iteration=0,
            decision=None,
            reason=None,
            timestamp=now,
        )
        status = _status_payload(
            run_id=run_id,
            status=pipeline["statuses"]["initial"],
            stage="intake",
            iteration=0,
            created_at=now,
            updated_at=now,
            event=event,
            reason_code=None,
            reason_text=None,
        )
        validate_against_schema(status, status_schema, "status.json")
        write_json_atomic(_artifact_path(run_dir, pipeline, "status", "path"), status)
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    return run_dir


# ---------------------------------------------------------------------------
# Исполнение запуска
# ---------------------------------------------------------------------------


_METADATA_FIELDS_SAFETY = frozenset({"schema_version", "run_id", "decided_at"})
_METADATA_FIELDS_VERDICT = frozenset(
    {"schema_version", "run_id", "iteration", "draft_sha256", "created_at"}
)


class Orchestrator:
    """Продолжает запуск по журналу и артефактам; агенты инжектируются снаружи."""

    def __init__(
        self,
        run_dir: Path,
        agents: AgentBackend,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.agents = agents
        self.sleep = sleep
        self._load_runtime()

    # -- загрузка ---------------------------------------------------------

    def _load_runtime(self) -> None:
        try:
            self.manifest = read_json(self.run_dir / "manifest.json")
        except (OSError, ValueError) as exc:
            raise RunConsistencyError(f"Не удалось прочитать manifest.json: {exc}") from exc
        if not isinstance(self.manifest, Mapping):
            raise RunConsistencyError("manifest.json должен быть объектом")

        self.input_paths = self._build_input_path_map(self.manifest)
        schema_manifest = self._read_schema_input("schema_manifest")
        try:
            validate_against_schema(self.manifest, schema_manifest, "manifest.json")
        except SchemaValidationError as exc:
            raise RunConsistencyError(str(exc)) from exc

        self.pipeline = self._read_yaml_input("pipeline")
        self.limits = self._read_yaml_input("limits")
        if not isinstance(self.pipeline, Mapping) or not isinstance(self.limits, Mapping):
            raise RunConsistencyError("pipeline.yaml и limits.yaml должны содержать объекты")
        _check_runtime_config(self.pipeline, self.limits)

        self._verify_manifest_inputs()
        self._require_pipeline_inputs()
        self._check_manifest_metadata()

        self.schema_manifest = schema_manifest
        self.status_schema = self._read_schema_input("schema_status")
        self.log_schema = self._read_schema_input("schema_log_entry")
        self.safety_gate_schema = self._read_schema_input("schema_safety_gate")
        self.verdict_schema = self._read_schema_input("schema_verdict")
        self.approval_schema = self._read_schema_input("schema_approval")

        self.status = read_json(self._artifact_path("status", "path"))
        validate_against_schema(self.status, self.status_schema, "status.json")

        self.audit = AuditLog(
            self._artifact_path("audit_log", "path"),
            self.log_schema,
            self.run_id,
        )
        if not self.audit.events:
            raise RunConsistencyError("Журнал аудита не содержит событий")
        last_event_id = self.status["last_event_id"]
        if last_event_id > len(self.audit.events):
            raise RunConsistencyError("status.json ссылается на несуществующее событие аудита")
        referenced_event = self.audit.events[last_event_id - 1]
        if self.status["last_event_hash"] != referenced_event["event_hash"]:
            raise RunConsistencyError("status.json ссылается на событие с другим хешем")

        self.brief_markdown = self._read_text_input("brief")
        try:
            self.brief_metadata = parse_brief(self.brief_markdown, self.limits)
        except BriefValidationError as exc:
            raise RunConsistencyError(str(exc)) from exc
        if (
            self.brief_metadata["brief_id"] != self.manifest["brief"]["id"]
            or self.brief_metadata["brief_version"] != self.manifest["brief"]["version"]
        ):
            raise RunConsistencyError("brief в manifest.json не совпадает с inputs/brief.md")
        self.brief_id = self.manifest["brief"]["id"]
        self.brief_version = self.manifest["brief"]["version"]

        self.rubric_markdown = self._read_text_input("rubric")
        self.safety_checklist_markdown = self._read_text_input("safety_checklist")
        self.author_instructions = self._read_text_input("author_role")
        self.verifier_instructions = self._read_text_input("verifier_role")
        self.safety_gate_template = self._read_text_input("template_safety_gate_report")
        self.review_template = self._read_text_input("template_review_report")

        self.model_bindings = _model_bindings_from_manifest(self.manifest)
        self.execution_metadata = self._read_execution_metadata()

    def _build_input_path_map(self, manifest: Mapping[str, Any]) -> dict[str, Path]:
        entries = manifest.get("inputs")
        if not isinstance(entries, list):
            raise RunConsistencyError("manifest.json: inputs должен быть списком")
        mapping: dict[str, Path] = {}
        for index, entry in enumerate(entries, start=1):
            if not isinstance(entry, Mapping):
                raise RunConsistencyError("manifest.json: элемент inputs должен быть объектом")
            input_id = entry.get("id")
            snapshot = entry.get("snapshot")
            sha = entry.get("sha256")
            if not isinstance(input_id, str) or not isinstance(snapshot, str):
                raise RunConsistencyError("manifest.json: вход без id или snapshot")
            if input_id in mapping:
                raise RunConsistencyError(f"manifest.json: вход {input_id!r} указан дважды")
            path = _safe_relative_path(
                self.run_dir,
                snapshot,
                f"Вход {input_id}",
                error_type=RunConsistencyError,
            )
            mapping[input_id] = path
        return mapping

    def _verify_manifest_inputs(self) -> None:
        for entry in self.manifest["inputs"]:
            input_id = entry["id"]
            path = self.input_paths[input_id]
            if not path.is_file():
                raise RunConsistencyError(f"Замороженный вход отсутствует: {path}")
            actual = sha256_file(path)
            if actual != entry["sha256"]:
                raise RunConsistencyError(f"Хеш замороженного входа не совпадает: {input_id}")

    def _require_pipeline_inputs(self) -> None:
        required_ids = [
            entry.get("id")
            for entry in self.pipeline["inputs"]["required"]
            if isinstance(entry, Mapping)
        ]
        missing = [item for item in required_ids if item not in self.input_paths]
        if missing:
            raise RunConsistencyError(f"manifest.json не содержит входы: {', '.join(missing)}")

    def _check_manifest_metadata(self) -> None:
        if self.manifest["pipeline_id"] != self.pipeline["pipeline_id"]:
            raise RunConsistencyError("manifest.pipeline_id не совпадает с pipeline.yaml")
        if self.manifest["pipeline_version"] != self.pipeline["pipeline_version"]:
            raise RunConsistencyError("manifest.pipeline_version не совпадает с pipeline.yaml")

    def _read_execution_metadata(self) -> dict[str, Any]:
        path = self._artifact_path("execution_metadata", "path")
        if not path.is_file():
            return {}
        try:
            data = read_json(path)
        except (OSError, ValueError) as exc:
            raise RunConsistencyError(f"Не удалось прочитать execution-metadata: {exc}") from exc
        return data if isinstance(data, dict) else {}

    def _read_yaml_input(self, input_id: str) -> Any:
        path = self.input_paths.get(input_id)
        if path is None:
            raise RunConsistencyError(f"В manifest.json отсутствует вход {input_id}")
        try:
            return read_yaml(path)
        except PipelineCommonError as exc:
            raise RunConsistencyError(str(exc)) from exc

    def _read_text_input(self, input_id: str) -> str:
        path = self.input_paths.get(input_id)
        if path is None:
            raise RunConsistencyError(f"В manifest.json отсутствует вход {input_id}")
        try:
            return read_text(path)
        except PipelineCommonError as exc:
            raise RunConsistencyError(str(exc)) from exc

    def _read_schema_input(self, input_id: str) -> Mapping[str, Any]:
        path = self.input_paths.get(input_id)
        if path is None:
            raise RunConsistencyError(f"В manifest.json отсутствует вход {input_id}")
        try:
            data = read_json(path)
        except (OSError, ValueError) as exc:
            raise RunConsistencyError(f"Не удалось прочитать схему {input_id}: {exc}") from exc
        if not isinstance(data, Mapping):
            raise RunConsistencyError(f"Схема {input_id} должна быть объектом")
        return data

    @property
    def run_id(self) -> str:
        return self.manifest["run_id"]

    # -- пути артефактов --------------------------------------------------

    def _artifact_path(self, key: str, field: str, *, iteration: int | None = None) -> Path:
        return _artifact_path(self.run_dir, self.pipeline, key, field, iteration=iteration)

    def _artifact_relative(self, key: str, field: str, *, iteration: int | None = None) -> str:
        return _artifact_relative(self.pipeline, key, field, iteration=iteration)

    # -- статус и метаданные ---------------------------------------------

    def _set_status(
        self,
        *,
        status: str,
        stage: str,
        iteration: int,
        event: Mapping[str, Any] | None = None,
        reason_code: str | None = None,
        reason_text: str | None = None,
        enforce_transition: bool = True,
    ) -> dict[str, Any]:
        event = _event_for_status(self.audit.events, event)
        old_status = self.status["status"]
        if enforce_transition and status != old_status:
            allowed = self.pipeline["statuses"]["transitions"].get(old_status, [])
            if status not in allowed:
                raise RunConsistencyError(
                    f"Недопустимый переход статуса {old_status!r} -> {status!r}"
                )
        if status in ("failed", "needs_human", "cancelled"):
            if not isinstance(reason_code, str) or not isinstance(reason_text, str) or not reason_text:
                raise RunConsistencyError(
                    f"Для статуса {status!r} нужны reason_code и reason_text"
                )
        else:
            reason_code = None
            reason_text = None
        payload = _status_payload(
            run_id=self.run_id,
            status=status,
            stage=stage,
            iteration=iteration,
            created_at=self.status["created_at"],
            updated_at=utc_now(),
            event=event,
            reason_code=reason_code,
            reason_text=reason_text,
        )
        validate_against_schema(payload, self.status_schema, "status.json")
        write_json_atomic(self._artifact_path("status", "path"), payload)
        self.status = payload
        return payload

    def _agent_description(self) -> str:
        describe = getattr(self.agents, "describe", None)
        if callable(describe):
            try:
                description = str(describe())
                if description.startswith("api:"):
                    provider = self.manifest["models"]["author"]["provider"]
                    if isinstance(provider, str) and provider:
                        return f"api:{provider}"
                return description
            except Exception:
                pass
        return type(self.agents).__name__

    def _update_execution_metadata(self, **updates: Any) -> None:
        self.execution_metadata.update(updates)
        self.execution_metadata["last_updated_at"] = utc_now()
        path = self._artifact_path("execution_metadata", "path")
        write_json_atomic(path, self.execution_metadata)

    def _finish_execution_metadata(self, final_status: str) -> None:
        self._update_execution_metadata(
            finished_at=self.execution_metadata.get("finished_at") or utc_now(),
            final_status=final_status,
        )

    # -- события и агенты -------------------------------------------------

    def _event_for_status(self, event: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        return _event_for_status(self.audit.events, event)

    def _call_agent(self, *, role: str, stage: str, iteration: int, operation: Callable[[], _T]) -> _T:
        policy = self.limits["model_calls"]
        max_attempts = int(policy["max_attempts"])
        delays = policy.get("retry_delay_seconds", [])
        for attempt in range(1, max_attempts + 1):
            try:
                return operation()
            except (AgentTransientError, AgentOutputError) as exc:
                self._record_agent_failure(
                    role=role,
                    stage=stage,
                    iteration=iteration,
                    attempt=attempt,
                    exc=exc,
                )
                if attempt >= max_attempts:
                    raise AgentCallFailed(
                        f"{type(exc).__name__}: {exc}",
                        stage=stage,
                        role=role,
                        iteration=iteration,
                    ) from exc
                delay = 0.0
                if delays:
                    delay = float(delays[min(attempt - 1, len(delays) - 1)])
                if delay > 0:
                    self.sleep(delay)
            except AgentFatalError as exc:
                self._record_agent_failure(
                    role=role,
                    stage=stage,
                    iteration=iteration,
                    attempt=attempt,
                    exc=exc,
                )
                raise AgentCallFailed(
                    f"{type(exc).__name__}: {exc}",
                    stage=stage,
                    role=role,
                    iteration=iteration,
                ) from exc
            except AgentPolicyBlockError as exc:
                self._record_agent_failure(
                    role=role,
                    stage=stage,
                    iteration=iteration,
                    attempt=attempt,
                    exc=exc,
                )
                raise AgentCallFailed(
                    f"{type(exc).__name__}: {exc}",
                    stage=stage,
                    role=role,
                    iteration=iteration,
                    policy_block=True,
                ) from exc
        raise AssertionError("unreachable: max_attempts должен быть положительным")

    def _record_agent_failure(
        self,
        *,
        role: str,
        stage: str,
        iteration: int,
        attempt: int,
        exc: Exception,
    ) -> None:
        message = str(exc) or type(exc).__name__
        event = self.audit.append(
            stage=stage,
            actor=role,
            action="model_call_failed",
            iteration=iteration,
            decision=None,
            reason=f"{type(exc).__name__}: {message}"[:1000],
        )
        error_dir = self._artifact_path("errors", "directory")
        error_dir.mkdir(parents=True, exist_ok=True)
        next_number = 1
        for path in error_dir.glob("error-*.json"):
            match = re.match(r"^error-(\d+)\.json$", path.name)
            if match:
                next_number = max(next_number, int(match.group(1)) + 1)
        error_record = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "event_id": event["event_id"],
            "timestamp": event["timestamp"],
            "stage": stage,
            "role": role,
            "iteration": iteration,
            "attempt": attempt,
            "error_type": type(exc).__name__,
            "message": message,
            "agent_backend": self._agent_description(),
        }
        write_json_atomic(error_dir / f"error-{next_number:04d}.json", error_record)
        self._set_status(
            status=self.status["status"],
            stage=self.status["stage"],
            iteration=self.status["iteration"],
            event=event,
            enforce_transition=False,
        )

    # -- валидация ответов агентов ---------------------------------------

    def _validate_safety_reply(
        self,
        reply: Any,
        request: SafetyGateRequest,
    ) -> tuple[dict[str, Any], str]:
        if not isinstance(reply, AgentReply):
            raise AgentOutputError("Проверяющий вернул не AgentReply")
        payload = reply.payload
        if not isinstance(payload, Mapping):
            raise AgentOutputError("payload проверяющего должен быть объектом")
        overlap = _METADATA_FIELDS_SAFETY.intersection(payload)
        if overlap:
            raise AgentOutputError(
                "Агент не должен возвращать доверенные поля: " + ", ".join(sorted(overlap))
            )
        if not isinstance(reply.report_markdown, str):
            raise AgentOutputError("Отчёт проверяющего должен быть строкой")
        report = create_document(reply.report_markdown, "отчёт входного гейта")
        artifact = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "decided_at": request.decided_at,
            **dict(payload),
        }
        try:
            validate_against_schema(artifact, self.safety_gate_schema, "safety/intake-gate.json")
        except SchemaValidationError as exc:
            raise AgentOutputError(str(exc)) from exc
        return artifact, report

    def _validate_author_reply(self, reply: Any) -> str:
        if not isinstance(reply, AuthorReply):
            raise AgentOutputError("Автор вернул не AuthorReply")
        if not isinstance(reply.markdown, str):
            raise AgentOutputError("Черновик автора должен быть строкой")
        return create_document(reply.markdown, "черновик автора")

    def _validate_review_reply(
        self,
        reply: Any,
        request: ReviewRequest,
    ) -> tuple[dict[str, Any], str]:
        if not isinstance(reply, AgentReply):
            raise AgentOutputError("Проверяющий вернул не AgentReply")
        payload = reply.payload
        if not isinstance(payload, Mapping):
            raise AgentOutputError("payload проверяющего должен быть объектом")
        overlap = _METADATA_FIELDS_VERDICT.intersection(payload)
        if overlap:
            raise AgentOutputError(
                "Агент не должен возвращать доверенные поля: " + ", ".join(sorted(overlap))
            )
        if not isinstance(reply.report_markdown, str):
            raise AgentOutputError("Отчёт проверяющего должен быть строкой")
        report = create_document(reply.report_markdown, "отчёт проверки")
        artifact = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "iteration": request.iteration,
            "draft_sha256": request.draft_sha256,
            "created_at": request.created_at,
            **dict(payload),
        }
        try:
            validate_against_schema(artifact, self.verdict_schema, "verdict")
        except SchemaValidationError as exc:
            raise AgentOutputError(str(exc)) from exc
        total = sum(item["score"] for item in artifact["non_blocking_scores"].values())
        if artifact["non_blocking_total"] != total:
            raise AgentOutputError(
                "non_blocking_total не равен сумме оценок N1–N3"
            )
        self._validate_issue_changes(artifact, request)
        self._validate_previous_issue_closure(artifact, request)
        if artifact["decision"] == "approved":
            word_block = request.brief_metadata.get("word_count")
            if not isinstance(word_block, Mapping):
                raise AgentOutputError("В брифе не задан диапазон word_count")
            minimum = int(word_block["min"])
            maximum = int(word_block["max"])
            if not minimum <= request.objective_metrics["word_count"] <= maximum:
                raise AgentOutputError(
                    "Вердикт approved при объёме вне диапазона брифа "
                    f"{minimum}–{maximum} слов"
                )
        return artifact, report

    @staticmethod
    def _validate_issue_changes(artifact: Mapping[str, Any], request: ReviewRequest) -> None:
        issue_ids = [item["issue_id"] for item in artifact["required_changes"]]
        if len(issue_ids) != len(set(issue_ids)):
            raise AgentOutputError("В required_changes повторяются issue_id")
        for item in artifact["required_changes"]:
            prefix = item["issue_id"].split("-", 1)[0]
            if prefix != item["criterion_id"]:
                raise AgentOutputError(
                    f"issue_id {item['issue_id']} не соответствует criterion_id "
                    f"{item['criterion_id']}"
                )

    @staticmethod
    def _validate_previous_issue_closure(
        artifact: Mapping[str, Any],
        request: ReviewRequest,
    ) -> None:
        current_previous = artifact["previous_issues"]
        if request.iteration == 1:
            if current_previous:
                raise AgentOutputError("На первой итерации previous_issues должно быть пустым")
            return
        if not request.previous_verdicts:
            raise AgentOutputError("Для повторной проверки отсутствует предыдущий вердикт")
        prior = request.previous_verdicts[-1]
        prior_ids = [item["issue_id"] for item in prior["required_changes"]]
        current_ids = [item["issue_id"] for item in current_previous]
        if len(current_ids) != len(set(current_ids)):
            raise AgentOutputError("В previous_issues повторяются issue_id")
        if set(current_ids) != set(prior_ids):
            raise AgentOutputError(
                "previous_issues должны перечислить все замечания предыдущей итерации"
            )
        current_change_ids = {item["issue_id"] for item in artifact["required_changes"]}
        for item in current_previous:
            if item["status"] == "open" and item["issue_id"] not in current_change_ids:
                raise AgentOutputError(
                    f"Открытое замечание {item['issue_id']} отсутствует в required_changes"
                )
            if item["status"] == "resolved" and item["issue_id"] in current_change_ids:
                raise AgentOutputError(
                    f"Закрытое замечание {item['issue_id']} не должно быть в required_changes"
                )
        if artifact["decision"] == "approved" and any(
            item["status"] == "open" for item in current_previous
        ):
            raise AgentOutputError("Нельзя утвердить черновик с открытыми прошлыми замечаниями")

    # -- загрузка артефактов ---------------------------------------------

    def _load_gate_artifact(self) -> Mapping[str, Any]:
        path = self._artifact_path("safety_gate", "decision")
        try:
            artifact = read_json(path)
        except (OSError, ValueError) as exc:
            raise RunConsistencyError(f"Не удалось прочитать входной гейт: {exc}") from exc
        try:
            validate_against_schema(artifact, self.safety_gate_schema, "safety/intake-gate.json")
        except SchemaValidationError as exc:
            raise RunConsistencyError(str(exc)) from exc
        if artifact.get("run_id") != self.run_id:
            raise RunConsistencyError("Входной гейт относится к другому run_id")
        return artifact

    def _load_verdict(self, iteration: int) -> Mapping[str, Any]:
        path = self._artifact_path(
            "verifier_review",
            "verdict",
            iteration=iteration,
        )
        try:
            artifact = read_json(path)
        except (OSError, ValueError) as exc:
            raise RunConsistencyError(f"Не удалось прочитать вердикт итерации {iteration}: {exc}") from exc
        try:
            validate_against_schema(artifact, self.verdict_schema, f"verdict[{iteration}]")
        except SchemaValidationError as exc:
            raise RunConsistencyError(str(exc)) from exc
        if artifact.get("run_id") != self.run_id or artifact.get("iteration") != iteration:
            raise RunConsistencyError("Вердикт не соответствует текущему запуску или итерации")
        return artifact

    def _load_review_report(self, iteration: int) -> str:
        return read_text(
            self._artifact_path("verifier_review", "report", iteration=iteration)
        )

    def _load_previous_artifacts(
        self,
        iteration: int,
    ) -> tuple[tuple[Mapping[str, Any], ...], tuple[str, ...]]:
        verdicts: list[Mapping[str, Any]] = []
        reports: list[str] = []
        for number in range(1, iteration):
            verdicts.append(self._load_verdict(number))
            reports.append(self._load_review_report(number))
        return tuple(verdicts), tuple(reports)

    def _load_safety_constraints(self) -> tuple[str, ...]:
        artifact = self._load_gate_artifact()
        raw = artifact.get("constraints", [])
        return tuple(str(item) for item in raw)

    def _load_safety_summary(self) -> str:
        artifact = self._load_gate_artifact()
        return str(artifact.get("summary", ""))

    # -- запросы к агентам ------------------------------------------------

    def _safety_request(self, decided_at: str) -> SafetyGateRequest:
        return SafetyGateRequest(
            run_id=self.run_id,
            decided_at=decided_at,
            brief_id=self.brief_id,
            brief_version=self.brief_version,
            brief_markdown=self.brief_markdown,
            brief_metadata=self.brief_metadata,
            rubric_markdown=self.rubric_markdown,
            safety_checklist_markdown=self.safety_checklist_markdown,
            verifier_instructions=self.verifier_instructions,
            output_schema=self.safety_gate_schema,
            report_template=self.safety_gate_template,
            model=self.model_bindings["verifier"],
        )

    def _author_request(
        self,
        iteration: int,
        *,
        previous_draft: str | None,
        previous_verdict: Mapping[str, Any] | None,
        previous_review: str | None,
        objective_metrics: Mapping[str, Any] | None,
    ) -> AuthorRequest:
        return AuthorRequest(
            run_id=self.run_id,
            iteration=iteration,
            brief_markdown=self.brief_markdown,
            brief_metadata=self.brief_metadata,
            rubric_markdown=self.rubric_markdown,
            safety_checklist_markdown=self.safety_checklist_markdown,
            author_instructions=self.author_instructions,
            safety_constraints=self._load_safety_constraints(),
            previous_draft=previous_draft,
            previous_verdict=previous_verdict,
            previous_review=previous_review,
            objective_metrics=objective_metrics,
            model=self.model_bindings["author"],
        )

    def _review_request(
        self,
        iteration: int,
        draft_sha256: str,
        created_at: str,
        objective_metrics: Mapping[str, Any],
    ) -> ReviewRequest:
        verdicts, reports = self._load_previous_artifacts(iteration)
        return ReviewRequest(
            run_id=self.run_id,
            iteration=iteration,
            draft_sha256=draft_sha256,
            created_at=created_at,
            brief_id=self.brief_id,
            brief_version=self.brief_version,
            brief_markdown=self.brief_markdown,
            brief_metadata=self.brief_metadata,
            rubric_markdown=self.rubric_markdown,
            safety_checklist_markdown=self.safety_checklist_markdown,
            draft_markdown=read_text(
                self._artifact_path("author_draft", "path", iteration=iteration)
            ),
            safety_constraints=self._load_safety_constraints(),
            previous_verdicts=verdicts,
            previous_reviews=reports,
            verifier_instructions=self.verifier_instructions,
            output_schema=self.verdict_schema,
            report_template=self.review_template,
            objective_metrics=objective_metrics,
            model=self.model_bindings["verifier"],
        )

    # -- шаги --------------------------------------------------------------

    def _do_safety_gate(self) -> None:
        decided_at = utc_now()
        request = self._safety_request(decided_at)
        self._set_status(status="running", stage="safety_gate", iteration=0)
        artifact, report = self._call_agent(
            role="verifier",
            stage="safety_gate",
            iteration=0,
            operation=lambda: self._validate_safety_reply(
                self.agents.safety_gate(request),
                request,
            ),
        )
        write_json_atomic(self._artifact_path("safety_gate", "decision"), artifact)
        write_document_atomic(self._artifact_path("safety_gate", "report"), report)
        event = self.audit.append(
            stage="safety_gate",
            actor="verifier",
            action="safety_gate_completed",
            iteration=0,
            decision=artifact["decision"],
            reason=artifact["summary"],
        )
        if artifact["decision"] in ("safe", "safe_with_constraints"):
            self._set_status(
                status="running",
                stage="author_draft",
                iteration=0,
                event=event,
            )
        else:
            self._set_status(
                status="running",
                stage="safety_gate",
                iteration=0,
                event=event,
            )

    def _do_author(self, iteration: int) -> None:
        stage = "author_draft" if iteration == 1 else "author_revision"
        previous_draft: str | None = None
        previous_verdict: Mapping[str, Any] | None = None
        previous_review: str | None = None
        objective_metrics: Mapping[str, Any] | None = None
        if iteration > 1:
            previous_draft = read_text(
                self._artifact_path("author_draft", "path", iteration=iteration - 1)
            )
            previous_verdict = self._load_verdict(iteration - 1)
            previous_review = self._load_review_report(iteration - 1)
            objective_metrics = {"word_count": count_words(previous_draft)}

        self._set_status(
            status="running",
            stage=stage,
            iteration=iteration - 1,
        )
        request = self._author_request(
            iteration,
            previous_draft=previous_draft,
            previous_verdict=previous_verdict,
            previous_review=previous_review,
            objective_metrics=objective_metrics,
        )
        draft = self._call_agent(
            role="author",
            stage=stage,
            iteration=iteration,
            operation=lambda: self._validate_author_reply(
                self.agents.author_draft(request)
            ),
        )
        draft_path = self._artifact_path("author_draft", "path", iteration=iteration)
        write_text_atomic(draft_path, draft)
        event = self.audit.append(
            stage=stage,
            actor="author",
            action="draft_created",
            iteration=iteration,
            decision=None,
            reason=None,
        )
        self._set_status(
            status="running",
            stage="verifier_review",
            iteration=iteration,
            event=event,
        )

    def _do_review(self, iteration: int) -> None:
        draft_path = self._artifact_path("author_draft", "path", iteration=iteration)
        draft_text = read_text(draft_path)
        draft_sha = sha256_file(draft_path)
        objective_metrics = {"word_count": count_words(draft_text)}
        created_at = utc_now()
        self._set_status(
            status="running",
            stage="verifier_review",
            iteration=iteration,
        )
        request = self._review_request(
            iteration,
            draft_sha,
            created_at,
            objective_metrics,
        )
        artifact, report = self._call_agent(
            role="verifier",
            stage="verifier_review",
            iteration=iteration,
            operation=lambda: self._validate_review_reply(
                self.agents.verifier_review(request),
                request,
            ),
        )
        write_json_atomic(
            self._artifact_path("verifier_review", "verdict", iteration=iteration),
            artifact,
        )
        write_document_atomic(
            self._artifact_path("verifier_review", "report", iteration=iteration),
            report,
        )
        decision = artifact["decision"]
        event = self.audit.append(
            stage="verifier_review",
            actor="verifier",
            action="review_completed",
            iteration=iteration,
            decision=decision,
            reason=artifact["needs_human_reason"] if decision == "needs_human" else None,
        )

        if decision == "approved":
            self._set_status(
                status="running",
                stage="finalize",
                iteration=iteration,
                event=event,
            )
            return
        if decision == "needs_human":
            self._set_status(
                status="running",
                stage="verifier_review",
                iteration=iteration,
                event=event,
            )
            return

        max_revisions = int(self.limits["iteration"]["max_revisions"])
        if iteration - 1 < max_revisions:
            self._set_status(
                status="needs_revision",
                stage="iteration_router",
                iteration=iteration,
                event=event,
            )
        else:
            self._set_status(
                status="running",
                stage="iteration_router",
                iteration=iteration,
                event=event,
            )

    def _do_finalize(self, iteration: int) -> None:
        verdict_path = self._artifact_path(
            "verifier_review",
            "verdict",
            iteration=iteration,
        )
        draft_path = self._artifact_path("author_draft", "path", iteration=iteration)
        verdict = self._load_verdict(iteration)
        if verdict["decision"] != "approved":
            raise RunConsistencyError("Финализация возможна только по approved-вердикту")

        reviewed_sha = sha256_file(draft_path)
        if reviewed_sha != verdict["draft_sha256"]:
            raise RunConsistencyError("Черновик изменился после проверки")
        verdict_sha = sha256_file(verdict_path)

        self._set_status(
            status="running",
            stage="finalize",
            iteration=iteration,
        )
        final_path = self._artifact_path("final_draft", "path")
        write_bytes_atomic(final_path, draft_path.read_bytes())
        approved_sha = sha256_file(final_path)
        if approved_sha != reviewed_sha:
            raise RunConsistencyError("Хеш итогового черновика не совпал с проверенным")

        approval = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "approved_at": utc_now(),
            "iteration": iteration,
            "approved_draft": {
                "path": self._artifact_relative("final_draft", "path"),
                "sha256": approved_sha,
            },
            "reviewed_draft": {
                "path": self._artifact_relative(
                    "author_draft",
                    "path",
                    iteration=iteration,
                ),
                "sha256": reviewed_sha,
            },
            "verdict": {
                "path": self._artifact_relative(
                    "verifier_review",
                    "verdict",
                    iteration=iteration,
                ),
                "sha256": verdict_sha,
            },
        }
        try:
            validate_against_schema(approval, self.approval_schema, "final/approval.json")
        except SchemaValidationError as exc:
            raise RunConsistencyError(str(exc)) from exc
        write_json_atomic(self._artifact_path("approval", "path"), approval)

        event = self.audit.append(
            stage="finalize",
            actor="orchestrator",
            action="run_approved",
            iteration=iteration,
            decision="approved",
            reason=None,
        )
        self._set_status(
            status="approved",
            stage="finalize",
            iteration=iteration,
            event=event,
        )

    def _do_revision_limit(self, iteration: int) -> None:
        max_revisions = int(self.limits["iteration"]["max_revisions"])
        reason_text = f"Исчерпан лимит правок: {max_revisions}."
        event = self.audit.append(
            stage="iteration_router",
            actor="orchestrator",
            action="revision_limit_reached",
            iteration=iteration,
            decision=None,
            reason=reason_text,
        )
        self._set_status(
            status="running",
            stage="iteration_router",
            iteration=iteration,
            event=event,
        )

    def _do_escalate(
        self,
        *,
        iteration: int,
        reason_code: str,
        reason_text: str,
    ) -> None:
        event = self.audit.append(
            stage="escalate",
            actor="orchestrator",
            action="run_needs_human",
            iteration=iteration,
            decision="needs_human",
            reason=reason_text,
        )
        self._set_status(
            status="needs_human",
            stage="escalate",
            iteration=iteration,
            event=event,
            reason_code=reason_code,
            reason_text=reason_text,
        )

    def _do_cancel(self, *, reason_text: str) -> None:
        event = self.audit.append(
            stage="cancel",
            actor="orchestrator",
            action="run_cancelled",
            iteration=0,
            decision=None,
            reason=reason_text,
        )
        self._set_status(
            status="cancelled",
            stage="cancel",
            iteration=0,
            event=event,
            reason_code="safety_reject",
            reason_text=reason_text,
        )

    def _mark_failed(self, *, stage: str, iteration: int, reason_text: str) -> None:
        event = self.audit.append(
            stage=stage,
            actor="orchestrator",
            action="run_failed",
            iteration=iteration,
            decision=None,
            reason=reason_text[:1000],
        )
        self._set_status(
            status="failed",
            stage=stage,
            iteration=self.status["iteration"],
            event=event,
            reason_code="technical_error",
            reason_text=reason_text[:1000],
        )

    def _mark_policy_block(self, failure: AgentCallFailed) -> None:
        policy_status = self.limits["model_calls"].get("policy_block_status", "needs_human")
        if policy_status == "needs_human":
            self._do_escalate(
                iteration=self.status["iteration"],
                reason_code="policy_block",
                reason_text=str(failure),
            )
        else:
            self._mark_failed(
                stage=failure.stage,
                iteration=failure.iteration,
                reason_text=str(failure),
            )

    # -- выбор следующего действия ---------------------------------------

    def _terminal_event(
        self,
        events: list[Mapping[str, Any]] | None = None,
    ) -> Mapping[str, Any] | None:
        items = self.audit.events if events is None else events
        for event in reversed(items):
            if event.get("action") in _TERMINAL_ACTIONS:
                return event
        return None

    def _latest_event(
        self,
        action: str,
        events: list[Mapping[str, Any]] | None = None,
    ) -> Mapping[str, Any] | None:
        items = self.audit.events if events is None else events
        for event in reversed(items):
            if event.get("action") == action:
                return event
        return None

    def _execute_step(self) -> None:
        events = self.audit.events
        gate_event = self._latest_event("safety_gate_completed", events)
        if gate_event is None:
            self._do_safety_gate()
            return

        gate_decision = gate_event["decision"]
        if gate_decision == "reject":
            self._do_cancel(reason_text=self._load_safety_summary())
            return
        if gate_decision == "needs_human":
            self._do_escalate(
                iteration=0,
                reason_code="verifier_requested_human",
                reason_text=self._load_safety_summary(),
            )
            return

        draft_events = [event for event in events if event.get("action") == "draft_created"]
        if not draft_events:
            self._do_author(1)
            return

        latest_draft_iteration = max(int(event["iteration"]) for event in draft_events)
        review_events = [
            event
            for event in events
            if event.get("action") == "review_completed"
            and int(event.get("iteration", -1)) == latest_draft_iteration
        ]
        if not review_events:
            self._do_review(latest_draft_iteration)
            return

        review_decision = review_events[-1]["decision"]
        if review_decision == "approved":
            self._do_finalize(latest_draft_iteration)
            return
        if review_decision == "needs_human":
            verdict = self._load_verdict(latest_draft_iteration)
            self._do_escalate(
                iteration=latest_draft_iteration,
                reason_code="verifier_requested_human",
                reason_text=verdict["needs_human_reason"],
            )
            return

        max_revisions = int(self.limits["iteration"]["max_revisions"])
        if latest_draft_iteration - 1 < max_revisions:
            self._do_author(latest_draft_iteration + 1)
            return

        limit_event = self._latest_event("revision_limit_reached", events)
        if limit_event is None:
            self._do_revision_limit(latest_draft_iteration)
            return

        max_revisions = int(self.limits["iteration"]["max_revisions"])
        self._do_escalate(
            iteration=latest_draft_iteration,
            reason_code="iteration_limit_reached",
            reason_text=f"Исчерпан лимит правок: {max_revisions}.",
        )

    def _ensure_terminal_status(self, event: Mapping[str, Any]) -> None:
        target_status = _TERMINAL_ACTIONS[event["action"]]
        if event["action"] == "run_approved":
            target_stage = "finalize"
            reason_code = None
            reason_text = None
        elif event["action"] == "run_needs_human":
            target_stage = "escalate"
            reason_text = event.get("reason") or "Требуется решение человека."
            reason_code = "verifier_requested_human"
            if any(
                item.get("action") == "revision_limit_reached"
                and item.get("iteration") == event.get("iteration")
                for item in self.audit.events
            ):
                reason_code = "iteration_limit_reached"
            elif any(
                item.get("action") == "model_call_failed"
                and "AgentPolicyBlockError"
                in str(item.get("reason", ""))
                for item in self.audit.events
            ):
                reason_code = "policy_block"
        elif event["action"] == "run_failed":
            target_stage = event.get("stage") or "intake"
            reason_code = "technical_error"
            reason_text = event.get("reason") or "Техническая ошибка."
        else:
            target_stage = "cancel"
            reason_code = "safety_reject"
            reason_text = event.get("reason") or "Запуск отменён."

        current_matches = (
            self.status.get("status") == target_status
            and self.status.get("stage") == target_stage
        )
        if self.status.get("last_event_id") != event["event_id"]:
            current_matches = False
        if current_matches and target_status in ("needs_human", "failed", "cancelled"):
            current_matches = self.status.get("reason_code") == reason_code
        if current_matches:
            return

        payload = _status_payload(
            run_id=self.run_id,
            status=target_status,
            stage=target_stage,
            iteration=event["iteration"],
            created_at=self.status["created_at"],
            updated_at=utc_now(),
            event=event,
            reason_code=reason_code,
            reason_text=reason_text,
        )
        validate_against_schema(payload, self.status_schema, "status.json")
        write_json_atomic(self._artifact_path("status", "path"), payload)
        self.status = payload

    # -- исполнение --------------------------------------------------------

    def execute(self) -> Mapping[str, Any]:
        """Выполнять шаги до терминального статуса или до штатной остановки."""
        terminal = self._terminal_event()
        if terminal is not None:
            self._ensure_terminal_status(terminal)
            self._finish_execution_metadata(self.status["status"])
            return self.status
        if self.status["status"] in _TERMINAL_STATUSES:
            raise RunConsistencyError("Статус терминальный, но терминального события в аудите нет")

        has_started = self._latest_event("run_started") is not None
        if not has_started:
            event = self.audit.append(
                stage="safety_gate",
                actor="orchestrator",
                action="run_started",
                iteration=0,
                decision=None,
                reason=None,
            )
            self._set_status(
                status="running",
                stage="safety_gate",
                iteration=0,
                event=event,
            )
            self._update_execution_metadata(
                agent_backend=self._agent_description(),
                started_at=self.execution_metadata.get("started_at") or utc_now(),
            )
        else:
            resume_stage = "safety_gate" if self.status["status"] == "queued" else self.status["stage"]
            event = self.audit.append(
                stage=resume_stage,
                actor="orchestrator",
                action="run_resumed",
                iteration=self.status["iteration"],
                decision=None,
                reason=None,
            )
            self._set_status(
                status="running",
                stage=resume_stage,
                iteration=self.status["iteration"],
                event=event,
            )
            self._update_execution_metadata(
                agent_backend=self._agent_description(),
                started_at=self.execution_metadata.get("started_at") or utc_now(),
                last_resumed_at=utc_now(),
            )

        while True:
            terminal = self._terminal_event()
            if terminal is not None:
                self._ensure_terminal_status(terminal)
                self._finish_execution_metadata(self.status["status"])
                return self.status

            try:
                self._execute_step()
            except AgentCallFailed as exc:
                if exc.policy_block:
                    self._mark_policy_block(exc)
                else:
                    self._mark_failed(
                        stage=exc.stage,
                        iteration=exc.iteration,
                        reason_text=str(exc),
                    )
            except OSError as exc:
                self._mark_failed(
                    stage=self.status["stage"],
                    iteration=self.status["iteration"],
                    reason_text=f"{type(exc).__name__}: {exc}",
                )


def _check_runtime_config(pipeline: Mapping[str, Any], limits: Mapping[str, Any]) -> None:
    for key in ("pipeline_id", "pipeline_version", "inputs", "models", "artifacts", "statuses"):
        if key not in pipeline:
            raise RunConsistencyError(f"pipeline.yaml: отсутствует раздел {key!r}")
    for key in ("iteration", "deliverable", "model_calls"):
        if key not in limits:
            raise RunConsistencyError(f"limits.yaml: отсутствует раздел {key!r}")
    if not isinstance(pipeline["inputs"], Mapping) or not isinstance(
        pipeline["inputs"].get("required"), list
    ):
        raise RunConsistencyError("pipeline.yaml: inputs.required должен быть списком")
    if not isinstance(pipeline["models"], Mapping) or not isinstance(
        pipeline["artifacts"], Mapping
    ):
        raise RunConsistencyError("pipeline.yaml: models и artifacts должны быть объектами")
    if not isinstance(pipeline["statuses"], Mapping):
        raise RunConsistencyError("pipeline.yaml: statuses должен быть объектом")
    if not isinstance(limits["iteration"], Mapping) or not isinstance(
        limits["model_calls"], Mapping
    ):
        raise RunConsistencyError("limits.yaml: iteration и model_calls должны быть объектами")


def _model_bindings_from_manifest(manifest: Mapping[str, Any]) -> dict[str, ModelBinding]:
    result: dict[str, ModelBinding] = {}
    for role in ("author", "verifier"):
        raw = manifest["models"][role]
        generation = raw["generation"]
        result[role] = ModelBinding(
            provider=raw["provider"],
            model=raw["model"],
            temperature=float(generation["temperature"]),
            max_output_tokens=int(generation["max_output_tokens"]),
            thinking=generation["thinking"],
            base_url=raw.get("base_url"),
        )
    return result


def create_document(text: str, label: str) -> str:
    if not isinstance(text, str):
        raise AgentOutputError(f"{label} должен быть строкой")
    document = normalize_document(text)
    if not document:
        raise AgentOutputError(f"{label} пуст")
    return document
