"""Загрузка и проверка статического реестра моделей и выбора ролей.

Файл выбора содержит только идентификаторы провайдера и модели. API-ключи
в нём не хранятся. Оркестратор переносит эти идентификаторы в manifest.json
при старте нового запуска.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SCHEMA_VERSION = "1.0"
ROLES = ("author", "verifier")
ROLE_LABELS = {
    "author": "Автор",
    "verifier": "Проверяющий",
}

# Идентификаторы провайдеров и моделей могут содержать слэш (модели
# OpenRouter), двоеточие, @ и +, но не пробелы и не управляющие символы.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")


class ModelSelectionError(ValueError):
    """Ошибка чтения или проверки реестра либо выбора моделей."""


def _read_json(path: Path, what: str) -> Any:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise ModelSelectionError(f"{what} не найден: {path}") from exc
    except OSError as exc:
        raise ModelSelectionError(f"Не удалось прочитать {what.lower()} {path}: {exc}") from exc

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelSelectionError(
            f"{what} содержит некорректный JSON ({path}): "
            f"строка {exc.lineno}, столбец {exc.colno}"
        ) from exc


def _as_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ModelSelectionError(f"{context}: ожидается JSON-объект")
    return value


def _required_string(obj: Mapping[str, Any], key: str, context: str) -> str:
    if key not in obj:
        raise ModelSelectionError(f"{context}: отсутствует поле {key!r}")
    value = obj[key]
    if not isinstance(value, str) or not value.strip():
        raise ModelSelectionError(f"{context}: поле {key!r} должно быть непустой строкой")
    return value


def _identifier(obj: Mapping[str, Any], key: str, context: str) -> str:
    value = _required_string(obj, key, context)
    if not _IDENTIFIER_RE.fullmatch(value):
        raise ModelSelectionError(
            f"{context}: поле {key!r} содержит недопустимый идентификатор {value!r}"
        )
    return value


def _label(obj: Mapping[str, Any], key: str, context: str) -> str:
    value = _required_string(obj, key, context).strip()
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ModelSelectionError(
            f"{context}: поле {key!r} не должно содержать управляющие символы"
        )
    return value


def validate_registry(data: Any) -> dict[str, Any]:
    """Проверить реестр и вернуть его нормализованную копию."""
    registry = _as_mapping(data, "Реестр моделей")
    if registry.get("schema_version") != SCHEMA_VERSION:
        raise ModelSelectionError(
            f"Реестр моделей: поддерживается schema_version {SCHEMA_VERSION!r}"
        )

    providers_raw = registry.get("providers")
    if not isinstance(providers_raw, list) or not providers_raw:
        raise ModelSelectionError("Реестр моделей: список providers должен быть непустым")

    providers: list[dict[str, Any]] = []
    seen_providers: set[str] = set()

    for provider_index, provider_raw in enumerate(providers_raw, start=1):
        context = f"Реестр моделей, providers[{provider_index}]"
        provider = _as_mapping(provider_raw, context)
        provider_id = _identifier(provider, "id", context)
        if provider_id in seen_providers:
            raise ModelSelectionError(
                f"Реестр моделей: провайдер {provider_id!r} указан более одного раза"
            )
        seen_providers.add(provider_id)

        allow_any_model = provider.get("allow_any_model", False)
        if not isinstance(allow_any_model, bool):
            raise ModelSelectionError(
                f"Реестр моделей, провайдер {provider_id!r}: "
                "поле allow_any_model должно быть true или false"
            )

        models_raw = provider.get("models")
        if not isinstance(models_raw, list) or (not models_raw and not allow_any_model):
            raise ModelSelectionError(
                f"Реестр моделей, провайдер {provider_id!r}: список models должен быть непустым"
            )

        models: list[dict[str, str]] = []
        seen_models: set[str] = set()
        for model_index, model_raw in enumerate(models_raw, start=1):
            model_context = f"Реестр моделей, {provider_id}/models[{model_index}]"
            model = _as_mapping(model_raw, model_context)
            model_id = _identifier(model, "id", model_context)
            if model_id in seen_models:
                raise ModelSelectionError(
                    f"Реестр моделей, провайдер {provider_id!r}: "
                    f"модель {model_id!r} указана более одного раза"
                )
            seen_models.add(model_id)
            models.append(
                {
                    "id": model_id,
                    "label": _label(model, "label", model_context),
                }
            )

        normalized_provider: dict[str, Any] = {
            "id": provider_id,
            "label": _label(provider, "label", context),
            "models": models,
        }
        if allow_any_model:
            normalized_provider["allow_any_model"] = True
        providers.append(normalized_provider)

    return {
        "schema_version": SCHEMA_VERSION,
        "providers": providers,
    }


def load_registry(path: Path) -> dict[str, Any]:
    """Прочитать и проверить статический реестр моделей."""
    return validate_registry(_read_json(path, "Реестр моделей"))


def validate_selection(data: Any, registry: Mapping[str, Any]) -> dict[str, Any]:
    """Проверить выбор ролей по реестру и вернуть нормализованную копию."""
    selection = _as_mapping(data, "Выбор моделей")
    if selection.get("schema_version") != SCHEMA_VERSION:
        raise ModelSelectionError(
            f"Выбор моделей: поддерживается schema_version {SCHEMA_VERSION!r}"
        )

    providers = {
        provider["id"]: provider
        for provider in registry["providers"]
    }

    normalized: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
    for role in ROLES:
        role_label = ROLE_LABELS[role]
        role_raw = selection.get(role)
        if not isinstance(role_raw, Mapping):
            raise ModelSelectionError(f"Не выбран вариант для роли «{role_label}»")

        provider_id = role_raw.get("provider")
        model_id = role_raw.get("model")
        if not isinstance(provider_id, str) or not provider_id:
            raise ModelSelectionError(f"Для роли «{role_label}» не указан провайдер")
        if not isinstance(model_id, str) or not model_id:
            raise ModelSelectionError(f"Для роли «{role_label}» не указана модель")

        provider = providers.get(provider_id)
        if provider is None:
            raise ModelSelectionError(
                f"Для роли «{role_label}» выбран неизвестный провайдер {provider_id!r}"
            )
        if provider.get("allow_any_model"):
            if not _IDENTIFIER_RE.fullmatch(model_id):
                raise ModelSelectionError(
                    f"Для роли «{role_label}» недопустимый идентификатор модели {model_id!r}"
                )
            base_url = role_raw.get("base_url")
            if not isinstance(base_url, str) or not base_url.strip():
                raise ModelSelectionError(
                    f"Для роли «{role_label}» не указан адрес API (base_url)"
                )
            normalized[role] = {
                "provider": provider_id,
                "model": model_id,
                "base_url": _normalize_base_url(base_url, role_label),
            }
        else:
            model_ids = {model["id"] for model in provider["models"]}
            if model_id not in model_ids:
                raise ModelSelectionError(
                    f"Для роли «{role_label}» модель {model_id!r} не найдена "
                    f"у провайдера {provider_id!r}"
                )
            normalized[role] = {
                "provider": provider_id,
                "model": model_id,
            }

    return normalized


def _normalize_base_url(value: str, role_label: str) -> str:
    base_url = value.strip()
    if len(base_url) > 2048:
        raise ModelSelectionError(
            f"Для роли «{role_label}» адрес API слишком длинный"
        )
    if any(char.isspace() for char in base_url):
        raise ModelSelectionError(
            f"Для роли «{role_label}» адрес API не должен содержать пробелы"
        )
    parsed = urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ModelSelectionError(
            f"Для роли «{role_label}» адрес API должен быть http(s)-адресом"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ModelSelectionError(
            f"Для роли «{role_label}» адрес API не должен содержать логин или пароль"
        )
    if parsed.query or parsed.fragment:
        raise ModelSelectionError(
            f"Для роли «{role_label}» адрес API не должен содержать параметры или якорь"
        )
    return base_url.rstrip("/")


def load_selection(path: Path, registry: Mapping[str, Any]) -> dict[str, Any]:
    """Прочитать и проверить текущий выбор моделей."""
    return validate_selection(_read_json(path, "Файл выбора моделей"), registry)


def fallback_selection(registry: Mapping[str, Any]) -> dict[str, Any]:
    """Выбрать первые доступные модели, если файла выбора ещё нет."""
    options = [
        {"provider": provider["id"], "model": model["id"]}
        for provider in registry["providers"]
        for model in provider["models"]
    ]
    if not options:
        raise ModelSelectionError("В реестре нет ни одной доступной модели")

    author = options[0]
    verifier = options[1] if len(options) > 1 else options[0]
    return {
        "schema_version": SCHEMA_VERSION,
        "author": dict(author),
        "verifier": dict(verifier),
    }


def save_selection(
    path: Path,
    data: Any,
    registry: Mapping[str, Any],
) -> dict[str, Any]:
    """Проверить выбор и атомарно записать его в JSON-файл."""
    selection = validate_selection(data, registry)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(selection, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        attempts = 100 if os.name == "nt" else 1
        for attempt in range(attempts):
            try:
                os.replace(temporary_name, path)
                break
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(0.02)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return selection
