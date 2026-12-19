"""Общие примитивы оркестратора: файлы, хеши, JSON Schema, брифы."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from jsonschema import Draft202012Validator, FormatChecker

SCHEMA_VERSION = "1.0"
ORCHESTRATOR_VERSION = "0.2.1"

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,127}$")
_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)*$")
_SOURCE_ID_RE = re.compile(r"^S[1-9][0-9]*$")
_CITATION_RE = re.compile(r"\[\s*S\d+\s*\]", re.IGNORECASE)
_H1_RE = re.compile(r"^#\s+")
_SOURCES_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+Источники\s*#*\s*$", re.IGNORECASE)


class PipelineCommonError(Exception):
    """Базовая ошибка общих функций."""


class SchemaValidationError(PipelineCommonError):
    """JSON-артефакт не соответствует схеме."""


class BriefValidationError(PipelineCommonError):
    """Бриф не соответствует контракту."""


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_document(text: str) -> str:
    normalized = normalize_text(text).strip()
    return normalized + "\n" if normalized else ""


def canonical_json(value: Any) -> str:
    """Каноническая JSON-строка для хешей аудита."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PipelineCommonError(f"Не удалось прочитать файл {path}: {exc}") from exc


def read_json(path: Path) -> Any:
    return json.loads(read_text(path))


def read_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(read_text(path))
    except yaml.YAMLError as exc:
        raise PipelineCommonError(f"Некорректный YAML в {path}: {exc}") from exc


def _replace_file(source: str, target: Path) -> None:
    """Заменить файл; на Windows повторить при кратковременной блокировке чтением."""
    attempts = 100 if os.name == "nt" else 1
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.02)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_file(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_text_atomic(path: Path, text: str) -> None:
    write_bytes_atomic(path, text.encode("utf-8"))


def write_document_atomic(path: Path, text: str) -> None:
    write_text_atomic(path, normalize_document(text))


def write_json_atomic(path: Path, data: Any) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    write_text_atomic(path, text)


_FORMAT_CHECKER = FormatChecker()


@_FORMAT_CHECKER.checks("date-time")
def _is_rfc3339_datetime(value: object) -> bool:
    if not isinstance(value, str):
        return True
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None


def validate_against_schema(instance: Any, schema: Mapping[str, Any], label: str) -> None:
    validator = Draft202012Validator(schema, format_checker=_FORMAT_CHECKER)
    errors = sorted(
        validator.iter_errors(instance),
        key=lambda error: list(error.absolute_path),
    )
    if errors:
        first = errors[0]
        path = ".".join(str(part) for part in first.absolute_path) or "$"
        suffix = f" (ещё ошибок: {len(errors) - 1})" if len(errors) > 1 else ""
        raise SchemaValidationError(f"{label}: {path}: {first.message}{suffix}")


def split_front_matter(text: str) -> tuple[Mapping[str, Any] | None, str]:
    normalized = normalize_text(text).lstrip("\ufeff")
    lines = normalized.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, normalized
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            front = "\n".join(lines[1:index])
            body = "\n".join(lines[index + 1 :])
            try:
                parsed = yaml.safe_load(front) if front.strip() else None
            except yaml.YAMLError as exc:
                raise BriefValidationError(
                    f"Некорректный YAML в шапке: {exc}"
                ) from exc
            if parsed is None:
                return {}, body
            if not isinstance(parsed, Mapping):
                raise BriefValidationError("Шапка брифа должна быть YAML-объектом")
            return parsed, body
    raise BriefValidationError("Не закрыта YAML-шапка брифа")


def _require_string(obj: Mapping[str, Any], key: str, context: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise BriefValidationError(f"{context}: поле {key!r} должно быть непустой строкой")
    return value


def _validate_word_count(metadata: Mapping[str, Any], limits: Mapping[str, Any]) -> None:
    block = metadata.get("word_count")
    if not isinstance(block, Mapping):
        raise BriefValidationError("Бриф: word_count должен быть объектом")
    minimum = block.get("min")
    maximum = block.get("max")
    if (
        type(minimum) is not int
        or type(maximum) is not int
        or minimum <= 0
        or maximum < minimum
    ):
        raise BriefValidationError("Бриф: word_count.min/max должны быть корректными целыми")

    allowed = limits["deliverable"].get("allowed_word_count")
    if not isinstance(allowed, Mapping):
        allowed = limits["deliverable"]["word_count"]
    allowed_min = allowed.get("min")
    allowed_max = allowed.get("max")
    if (
        type(allowed_min) is not int
        or type(allowed_max) is not int
        or allowed_min <= 0
        or allowed_max < allowed_min
    ):
        raise BriefValidationError(
            "Лимиты: допустимый диапазон word_count задан некорректно"
        )
    if minimum < allowed_min or maximum > allowed_max:
        raise BriefValidationError(
            "Бриф: word_count должен быть в допустимом диапазоне "
            f"({allowed_min}–{allowed_max})"
        )


def _validate_sources(
    metadata: Mapping[str, Any],
    limits: Mapping[str, Any],
) -> None:
    sources = metadata.get("sources")
    if not isinstance(sources, list):
        raise BriefValidationError("Бриф: sources должен быть списком")
    source_limits = limits["sources"]
    if not source_limits["min_per_brief"] <= len(sources) <= source_limits["max_per_brief"]:
        raise BriefValidationError(
            "Бриф: число источников должно быть в диапазоне "
            f"{source_limits['min_per_brief']}–{source_limits['max_per_brief']}"
        )

    seen_ids: set[str] = set()
    for index, raw_source in enumerate(sources, start=1):
        context = f"Бриф: sources[{index}]"
        if not isinstance(raw_source, Mapping):
            raise BriefValidationError(f"{context} должен быть объектом")
        source_id = _require_string(raw_source, "id", context)
        if not _SOURCE_ID_RE.fullmatch(source_id):
            raise BriefValidationError(f"{context}: id должен иметь вид S1, S2, ...")
        if source_id in seen_ids:
            raise BriefValidationError(f"Бриф: источник {source_id} указан более одного раза")
        seen_ids.add(source_id)

        for key in ("title", "publisher", "url", "excerpt"):
            _require_string(raw_source, key, context)

        url = raw_source["url"]
        parsed_url = urlsplit(url)
        if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
            raise BriefValidationError(f"{context}: поле 'url' должно быть http(s)-адресом")

        retrieved_at = raw_source.get("retrieved_at")
        if isinstance(retrieved_at, date) and not isinstance(retrieved_at, datetime):
            # YAML может распознать незакавыченную дату; это допустимо.
            raw_source["retrieved_at"] = retrieved_at.isoformat()
        elif not isinstance(retrieved_at, str) or not retrieved_at.strip():
            raise BriefValidationError(
                f"{context}: поле 'retrieved_at' должно быть строкой с датой"
            )


def parse_brief(text: str, limits: Mapping[str, Any]) -> Mapping[str, Any]:
    """Проверить YAML-шапку брифа и вернуть её метаданные."""
    metadata, _body = split_front_matter(text)
    if metadata is None:
        raise BriefValidationError("В брифе отсутствует YAML-шапка")

    brief_id = _require_string(metadata, "brief_id", "Бриф")
    if not _ID_RE.fullmatch(brief_id):
        raise BriefValidationError("Бриф: brief_id имеет недопустимый формат")

    brief_version = _require_string(metadata, "brief_version", "Бриф")
    if not _VERSION_RE.fullmatch(brief_version):
        raise BriefValidationError("Бриф: brief_version имеет недопустимый формат")

    for key in ("title", "language", "format", "audience", "goal", "tone"):
        _require_string(metadata, key, "Бриф")

    if metadata["language"] != limits["deliverable"]["language"]:
        raise BriefValidationError("Бриф: язык не совпадает с замороженными лимитами")
    if metadata["format"] != limits["deliverable"]["format"]:
        raise BriefValidationError("Бриф: формат не совпадает с замороженными лимитами")

    _validate_word_count(metadata, limits)

    sections = metadata.get("required_sections")
    if not isinstance(sections, list) or not sections:
        raise BriefValidationError("Бриф: required_sections должен быть непустым списком")
    for index, section in enumerate(sections, start=1):
        if not isinstance(section, str) or not section.strip():
            raise BriefValidationError(
                f"Бриф: required_sections[{index}] должен быть непустой строкой"
            )

    _validate_sources(metadata, limits)
    return metadata


GENESIS_HASH = "0" * 64


class AuditValidationError(PipelineCommonError):
    """Ошибка целостности журнала аудита."""


def compute_event_hash(event: Mapping[str, Any]) -> str:
    payload = dict(event)
    payload.pop("event_hash", None)
    return sha256_text(canonical_json(payload))


def validate_audit_events(
    events: list[Mapping[str, Any]],
    schema: Mapping[str, Any],
    *,
    expected_run_id: str | None = None,
) -> None:
    previous_hash = GENESIS_HASH
    for index, event in enumerate(events, start=1):
        validate_against_schema(event, schema, f"Аудит, событие {index}")
        if event["event_id"] != index:
            raise AuditValidationError(
                f"Аудит: ожидался event_id={index}, получен {event['event_id']}"
            )
        if event["previous_hash"] != previous_hash:
            raise AuditValidationError(
                f"Аудит: разорвана цепочка хешей на событии {index}"
            )
        expected_hash = compute_event_hash(event)
        if event["event_hash"] != expected_hash:
            raise AuditValidationError(
                f"Аудит: event_hash события {index} не совпадает с содержимым"
            )
        if expected_run_id is not None and event["run_id"] != expected_run_id:
            raise AuditValidationError(
                f"Аудит: событие {index} относится к другому run_id"
            )
        previous_hash = event["event_hash"]


def load_audit_events(
    path: Path,
    schema: Mapping[str, Any],
    *,
    expected_run_id: str | None = None,
) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise AuditValidationError(f"Не удалось прочитать журнал {path}: {exc}") from exc

    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditValidationError(
                f"Аудит: некорректный JSON в строке {line_number}: {exc}"
            ) from exc
        if not isinstance(event, dict):
            raise AuditValidationError(
                f"Аудит: строка {line_number} должна содержать JSON-объект"
            )
        events.append(event)

    validate_audit_events(events, schema, expected_run_id=expected_run_id)
    return events


def count_words(markdown: str) -> int:
    """Посчитать слова по правилу limits.yaml.

    Исключаются YAML-шапка, H1-заголовок, финальный раздел «Источники»,
    Markdown-разметка как самостоятельные токены и метки [S#].
    """
    try:
        _metadata, body = split_front_matter(markdown)
    except BriefValidationError:
        body = normalize_text(markdown)

    counted_lines: list[str] = []
    for line in normalize_text(body).splitlines():
        if _H1_RE.match(line):
            continue
        if _SOURCES_HEADING_RE.match(line):
            break
        counted_lines.append(line)

    content = "\n".join(counted_lines)
    content = _CITATION_RE.sub("", content)
    words = content.split()
    return sum(1 for word in words if any(char.isalnum() for char in word))
