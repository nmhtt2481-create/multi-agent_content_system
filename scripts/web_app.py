"""Локальный веб-сервис для запуска контентного конвейера.

Сервер слушает только loopback-интерфейс, показывает одну HTML-страницу и
вызывает существующий ``run_pipeline.py``. API-ключ передаётся дочернему
процессу только через переменные окружения и не записывается в файлы, логи
или артефакты запуска.
"""

from __future__ import annotations

import argparse
import html
import http.client
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import yaml

from deepseek_backend import CUSTOM_PROVIDER_ID, API_KEY_ENV as DEEPSEEK_API_KEY_ENV
from deepseek_backend import CUSTOM_API_KEY_ENV
from model_selection import (
    SCHEMA_VERSION,
    ModelSelectionError,
    fallback_selection,
    load_registry,
    load_selection,
    save_selection,
    validate_selection,
)
from orchestrator import initialize_run, next_run_id
from pipeline_common import (
    ORCHESTRATOR_VERSION,
    BriefValidationError,
    PipelineCommonError,
    parse_brief,
    read_yaml,
    utc_now,
    write_json_atomic,
    write_text_atomic,
)

def _default_project_root() -> Path:
    override = os.environ.get("CONTENT_PIPELINE_HOME")
    if override:
        return Path(override).expanduser().resolve()
    if getattr(sys, "frozen", False):
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(Path.home())
        return (Path(base) / "ContentPipeline").resolve()
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _default_project_root()
DEFAULT_PAGE_PATH = PROJECT_ROOT / "web" / "app.html"
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "config" / "model-registry.json"
DEFAULT_SELECTION_PATH = PROJECT_ROOT / "config" / "model-selection.json"
DEFAULT_LIMITS_PATH = PROJECT_ROOT / "config" / "limits.yaml"
DEFAULT_TEMPLATE_PATH = PROJECT_ROOT / "templates" / "brief.md"
RUN_PIPELINE_SCRIPT = Path(__file__).resolve().parent / "run_pipeline.py"
APP_ID = "content-pipeline-web"
SERVER_FEATURES = ["convert-brief", "browser-probe", "profiles"]
MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_BRIEF_CHARS = 1 * 1024 * 1024
MAX_OUTPUT_TAIL = 8000
BROWSER_WAIT_SECONDS = 6.0
DEFAULT_PORT = 8765
_RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,127}$")
_PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")

STATUS_TEXT = {
    "queued": "В очереди",
    "running": "Выполняется",
    "needs_revision": "Нужна доработка",
    "approved": "Готово",
    "needs_human": "Нужно решение человека",
    "failed": "Ошибка",
    "cancelled": "Отменён",
}
STAGE_TEXT = {
    "intake": "Подготовка запуска",
    "safety_gate": "Проверка безопасности брифа",
    "author_draft": "Автор пишет черновик",
    "author_revision": "Автор дорабатывает черновик",
    "verifier_review": "Проверяющий оценивает черновик",
    "iteration_router": "Решение о доработке",
    "finalize": "Сохранение итога",
    "escalate": "Требуется решение человека",
    "cancel": "Отмена",
}
TERMINAL_STATUSES = frozenset(
    {"approved", "needs_human", "failed", "cancelled"}
)
RESUMABLE_STATUSES = frozenset({"queued", "running", "needs_revision"})


@dataclass
class AppContext:
    project_root: Path
    registry_path: Path
    selection_path: Path
    runs_dir: Path
    limits_path: Path
    page_path: Path
    brief_template_path: Path
    script_path: Path = RUN_PIPELINE_SCRIPT
    csrf_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    allowed_hosts: set[str] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)
    active_process: subprocess.Popen[str] | None = None
    active_run_id: str | None = None
    active_mode: str | None = None
    output_tail: str = ""
    exit_code: int | None = None
    page_opened: threading.Event = field(default_factory=threading.Event)
    browser_probe: str | None = None

    @property
    def briefs_dir(self) -> Path:
        return self.project_root / "briefs"

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"


def create_context(
    project_root: Path = PROJECT_ROOT,
    *,
    page_path: Path | None = None,
) -> AppContext:
    root = Path(project_root).resolve()
    return AppContext(
        project_root=root,
        registry_path=root / "config" / "model-registry.json",
        selection_path=root / "config" / "model-selection.json",
        runs_dir=root / "runs",
        limits_path=root / "config" / "limits.yaml",
        page_path=page_path or DEFAULT_PAGE_PATH,
        brief_template_path=root / "templates" / "brief.md",
        script_path=RUN_PIPELINE_SCRIPT,
    )


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------


def _read_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_status(run_dir: Path) -> dict[str, Any] | None:
    data = _read_json_file(run_dir / "status.json")
    return data if isinstance(data, dict) else None


def _read_manifest(run_dir: Path) -> dict[str, Any] | None:
    data = _read_json_file(run_dir / "manifest.json")
    return data if isinstance(data, dict) else None


def _brief_title(run_dir: Path) -> str:
    try:
        limits = read_yaml(run_dir / "inputs" / "limits.yaml")
        text = (run_dir / "inputs" / "brief.md").read_text(encoding="utf-8")
        metadata = parse_brief(text, limits)
    except (OSError, PipelineCommonError, BriefValidationError, KeyError, TypeError):
        return ""
    title = metadata.get("title")
    return title if isinstance(title, str) else ""


def _provider_for_run(run_dir: Path) -> str | None:
    manifest = _read_manifest(run_dir)
    try:
        provider = manifest["models"]["author"]["provider"]
    except (KeyError, TypeError):
        return None
    return provider if isinstance(provider, str) else None


def _mode_from_metadata(run_dir: Path) -> str | None:
    metadata = _read_json_file(run_dir / "system" / "execution-metadata.json")
    if not isinstance(metadata, dict):
        return None
    backend = metadata.get("agent_backend")
    if isinstance(backend, str):
        if backend == "api" or backend.startswith("api:"):
            return "api"
        if backend == "stub" or backend.startswith("stub:"):
            return "stub"
    return None


def _runs_index_path(context: AppContext) -> Path:
    return context.logs_dir / "web-runs.json"


def _register_run_mode(
    context: AppContext,
    run_id: str,
    mode: str,
    provider: str | None,
) -> None:
    path = _runs_index_path(context)
    data = _read_json_file(path)
    if not isinstance(data, dict):
        data = {}
    data[run_id] = {
        "mode": mode,
        "provider": provider,
        "started_at": utc_now(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, data)


def _run_mode(context: AppContext, run_id: str) -> tuple[str | None, str | None]:
    data = _read_json_file(_runs_index_path(context))
    if isinstance(data, dict):
        entry = data.get(run_id)
        if isinstance(entry, dict):
            mode = entry.get("mode")
            provider = entry.get("provider")
            return (
                mode if mode in ("stub", "api") else None,
                provider if isinstance(provider, str) else None,
            )
    return None, None


def _latest_run_id(context: AppContext) -> str | None:
    if not context.runs_dir.is_dir():
        return None
    best_id: str | None = None
    best_key = ""
    for child in context.runs_dir.iterdir():
        if not child.is_dir() or not _RUN_ID_RE.fullmatch(child.name):
            continue
        manifest = _read_manifest(child)
        created = ""
        if isinstance(manifest, dict):
            value = manifest.get("created_at")
            if isinstance(value, str):
                created = value
        try:
            mtime = child.stat().st_mtime_ns
        except OSError:
            mtime = 0
        key = f"{created}-{mtime:020d}-{child.name}"
        if key > best_key:
            best_key = key
            best_id = child.name
    return best_id


def _run_info(
    context: AppContext,
    run_id: str,
    *,
    include_output: bool = True,
) -> dict[str, Any] | None:
    if not _RUN_ID_RE.fullmatch(run_id):
        return None
    run_dir = context.runs_dir / run_id
    if not run_dir.is_dir():
        return None
    status = _read_status(run_dir)
    with context.lock:
        process = context.active_process
        active = (
            process is not None
            and context.active_run_id == run_id
            and process.poll() is None
        )
        output_tail = context.output_tail if context.active_run_id == run_id else ""
        exit_code = context.exit_code if context.active_run_id == run_id else None
    status_name = status.get("status") if status else None
    stage = status.get("stage") if status else None
    final_path = run_dir / "final" / "approved-draft.md"
    result_available = status_name == "approved" and final_path.is_file()
    mode = _run_mode(context, run_id)[0] or _mode_from_metadata(run_dir)
    can_resume = (
        status_name in RESUMABLE_STATUSES and not active and mode is not None
    )
    info: dict[str, Any] = {
        "run_id": run_id,
        "exists": True,
        "title": _brief_title(run_dir),
        "status": status_name,
        "status_text": STATUS_TEXT.get(status_name, status_name or "Неизвестно"),
        "stage": stage,
        "stage_text": STAGE_TEXT.get(stage, stage or ""),
        "iteration": status.get("iteration") if status else None,
        "reason_code": status.get("reason_code") if status else None,
        "reason_text": status.get("reason_text") if status else None,
        "created_at": status.get("created_at") if status else None,
        "updated_at": status.get("updated_at") if status else None,
        "active": active,
        "can_resume": can_resume,
        "result_available": result_available,
        "download_url": f"/api/runs/{run_id}/download" if result_available else None,
        "mode": mode,
        "provider": _provider_for_run(run_dir),
        "exit_code": exit_code,
    }
    if include_output:
        info["output_tail"] = output_tail[-MAX_OUTPUT_TAIL:]
    return info


def _allowed_word_range(limits: Mapping[str, Any]) -> tuple[int, int]:
    deliverable = limits["deliverable"]
    allowed = deliverable.get("allowed_word_count")
    if not isinstance(allowed, Mapping):
        allowed = deliverable["word_count"]
    minimum = allowed.get("min")
    maximum = allowed.get("max")
    if (
        type(minimum) is not int
        or type(maximum) is not int
        or minimum <= 0
        or maximum < minimum
    ):
        raise ValueError("Допустимый диапазон объёма задан некорректно.")
    return minimum, maximum


def _default_profile(limits: Mapping[str, Any]) -> dict[str, Any]:
    deliverable = limits["deliverable"]
    raw_word_count = deliverable["word_count"]
    return {
        "id": "article",
        "label": "Статья",
        "description": "Профиль по умолчанию из лимитов проекта.",
        "word_count": {
            "min": raw_word_count["min"],
            "max": raw_word_count["max"],
        },
        "required_sections": [
            "Введение",
            "Основная часть",
            "Практические шаги",
            "Источники",
        ],
        "audience": "Широкая аудитория",
        "goal": (
            "Подготовить понятный и полезный материал по теме брифа "
            "на основе предоставленных источников."
        ),
        "tone": "Спокойный, понятный, без канцелярита и агрессивных призывов.",
    }


def _validate_profile(
    raw: Any,
    limits: Mapping[str, Any],
    index: int,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"Профиль {index}: ожидается JSON-объект.")
    profile_id = raw.get("id")
    label = raw.get("label")
    description = raw.get("description", "")
    word_count = raw.get("word_count")
    sections = raw.get("required_sections")
    if not isinstance(profile_id, str) or not _PROFILE_ID_RE.fullmatch(profile_id):
        raise ValueError(f"Профиль {index}: недопустимый id.")
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"Профиль {index}: не задано название.")
    if not isinstance(description, str):
        raise ValueError(f"Профиль {index}: описание должно быть строкой.")
    if not isinstance(word_count, Mapping):
        raise ValueError(f"Профиль {index}: word_count должен быть объектом.")
    minimum = word_count.get("min")
    maximum = word_count.get("max")
    if (
        type(minimum) is not int
        or type(maximum) is not int
        or minimum <= 0
        or maximum < minimum
    ):
        raise ValueError(f"Профиль {index}: некорректный диапазон объёма.")
    allowed_min, allowed_max = _allowed_word_range(limits)
    if minimum < allowed_min or maximum > allowed_max:
        raise ValueError(
            f"Профиль {index}: объём должен быть в пределах "
            f"{allowed_min}–{allowed_max} слов."
        )
    if (
        not isinstance(sections, list)
        or not sections
        or not all(isinstance(section, str) and section.strip() for section in sections)
    ):
        raise ValueError(
            f"Профиль {index}: required_sections должен быть непустым списком строк."
        )
    result: dict[str, Any] = {
        "id": profile_id,
        "label": label.strip(),
        "description": description.strip(),
        "word_count": {"min": minimum, "max": maximum},
        "required_sections": [section.strip() for section in sections],
    }
    for field_name in ("audience", "goal", "tone"):
        value = raw.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Профиль {index}: поле {field_name!r} должно быть строкой.")
        result[field_name] = value.strip()
    return result


def _load_profiles(
    context: AppContext,
    limits: Mapping[str, Any],
) -> list[dict[str, Any]]:
    path = context.project_root / "config" / "profiles.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [_default_profile(limits)]
    except (OSError, ValueError) as exc:
        raise ValueError(f"Не удалось прочитать профили форматов: {exc}") from exc
    if not isinstance(raw, Mapping) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("config/profiles.json: неверная версия или формат файла.")
    profiles_raw = raw.get("profiles")
    if not isinstance(profiles_raw, list) or not profiles_raw:
        raise ValueError("config/profiles.json: список profiles должен быть непустым.")
    profiles: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(profiles_raw, start=1):
        profile = _validate_profile(item, limits, index)
        if profile["id"] in seen_ids:
            raise ValueError(
                f"config/profiles.json: профиль {profile['id']!r} указан дважды."
            )
        seen_ids.add(profile["id"])
        profiles.append(profile)
    return profiles


def _save_profile(
    context: AppContext,
    name: str,
    brief_metadata: Mapping[str, Any],
    limits: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    name = name.strip()
    if not name:
        raise ValueError("Укажите название профиля.")
    if len(name) > 80:
        raise ValueError("Название профиля должно быть не длиннее 80 символов.")
    profiles = _load_profiles(context, limits)
    existing = next(
        (item for item in profiles if item["label"].casefold() == name.casefold()),
        None,
    )
    if existing is not None:
        profile_id = existing["id"]
        description = existing.get("description") or "Пользовательский профиль формата."
    else:
        base = "profile-" + time.strftime("%Y%m%d-%H%M%S")
        while True:
            profile_id = f"{base}-{secrets.token_hex(2)}"
            if not any(item["id"] == profile_id for item in profiles):
                break
        description = "Пользовательский профиль формата."
    word_count = brief_metadata["word_count"]
    profile = _validate_profile(
        {
            "id": profile_id,
            "label": name,
            "description": description,
            "word_count": {
                "min": word_count["min"],
                "max": word_count["max"],
            },
            "required_sections": list(brief_metadata["required_sections"]),
            "audience": brief_metadata["audience"],
            "goal": brief_metadata["goal"],
            "tone": brief_metadata["tone"],
        },
        limits,
        len(profiles) + 1,
    )
    if existing is None:
        profiles.append(profile)
    else:
        index = profiles.index(existing)
        profiles[index] = profile
    write_json_atomic(
        context.project_root / "config" / "profiles.json",
        {"schema_version": SCHEMA_VERSION, "profiles": profiles},
    )
    return profiles, profile


def _bootstrap(context: AppContext) -> dict[str, Any]:
    registry = load_registry(context.registry_path)
    selection: dict[str, Any]
    warning = None
    try:
        selection = load_selection(context.selection_path, registry)
    except ModelSelectionError:
        selection = fallback_selection(registry)
        if context.selection_path.exists():
            warning = "Текущий выбор моделей не прошёл проверку; показаны значения по умолчанию."
    limits = read_yaml(context.limits_path)
    try:
        profiles = _load_profiles(context, limits)
    except (ValueError, KeyError, TypeError) as exc:
        profiles = [_default_profile(limits)]
        profile_warning = f"Профили форматов: {exc}"
        warning = f"{warning} {profile_warning}" if warning else profile_warning
    default_profile = profiles[0]
    custom_provider = next(
        (
            provider["id"]
            for provider in registry["providers"]
            if provider.get("allow_any_model")
        ),
        None,
    )
    return {
        "app_id": APP_ID,
        "version": ORCHESTRATOR_VERSION,
        "csrf_token": context.csrf_token,
        "registry": registry,
        "selection": selection,
        "profiles": profiles,
        "default_profile": default_profile["id"],
        "word_count": default_profile["word_count"],
        "custom_provider": custom_provider,
        "warning": warning,
    }


def _render_page(context: AppContext) -> str:
    template = context.page_path.read_text(encoding="utf-8")
    bootstrap = json.dumps(_bootstrap(context), ensure_ascii=False)
    bootstrap = bootstrap.replace("<", "\\u003c")
    page = template.replace("{{CSRF_TOKEN}}", html.escape(context.csrf_token, quote=True))
    page = page.replace("{{BOOTSTRAP_JSON}}", bootstrap)
    return page


def _browser_command_args(command: str, url: str) -> list[str] | None:
    """Подставить URL в команду открытия браузера из реестра Windows."""
    try:
        tokens = shlex.split(command, posix=False)
    except ValueError:
        return None
    if not tokens:
        return None
    executable = tokens[0].strip('"')
    if not executable:
        return None
    args: list[str] = []
    inserted = False
    for token in tokens[1:]:
        cleaned = token.strip('"')
        if "%1" in cleaned or "%L" in cleaned:
            args.append(
                cleaned.replace("%1", url).replace("%L", url)
            )
            inserted = True
        else:
            args.append(token)
    if not inserted:
        args.append(url)
    return [executable, *args]


def _default_browser_args(url: str) -> list[str] | None:
    if os.name != "nt":
        return None
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\Shell\Associations"
            r"\UrlAssociations\http\UserChoice",
        ) as key:
            prog_id, _kind = winreg.QueryValueEx(key, "ProgId")
        if not isinstance(prog_id, str) or not prog_id:
            return None
        with winreg.OpenKey(
            winreg.HKEY_CLASSES_ROOT,
            rf"{prog_id}\shell\open\command",
        ) as key:
            command, _kind = winreg.QueryValueEx(key, "")
    except OSError:
        return None
    if not isinstance(command, str) or not command.strip():
        return None
    args = _browser_command_args(os.path.expandvars(command), url)
    if not args or not os.path.isabs(args[0]) or not os.path.isfile(args[0]):
        return None
    return args


def _candidate_browsers() -> list[str]:
    candidates: list[str] = []
    local = os.environ.get("LOCALAPPDATA", "")
    for base in (
        os.environ.get("ProgramFiles", ""),
        os.environ.get("ProgramFiles(x86)", ""),
    ):
        if not base:
            continue
        candidates.extend(
            [
                os.path.join(
                    base, "Google", "Chrome", "Application", "chrome.exe"
                ),
                os.path.join(
                    base, "Microsoft", "Edge", "Application", "msedge.exe"
                ),
                os.path.join(
                    base, "Yandex", "YandexBrowser", "Application", "browser.exe"
                ),
                os.path.join(base, "Mozilla Firefox", "firefox.exe"),
                os.path.join(base, "Opera", "opera.exe"),
            ]
        )
    if local:
        candidates.extend(
            [
                os.path.join(
                    local, "Google", "Chrome", "Application", "chrome.exe"
                ),
                os.path.join(
                    local,
                    "Yandex",
                    "YandexBrowser",
                    "Application",
                    "browser.exe",
                ),
                os.path.join(local, "Programs", "Opera", "opera.exe"),
            ]
        )
    seen: set[str] = set()
    result: list[str] = []
    for candidate in candidates:
        normalized = os.path.normcase(os.path.abspath(candidate))
        if normalized in seen or not os.path.isfile(candidate):
            continue
        seen.add(normalized)
        result.append(candidate)
    return result


def _launch_browser_args(args: list[str]) -> bool:
    try:
        subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        return True
    except OSError:
        return False


def _browser_attempts(url: str) -> list[Any]:
    """Способы открыть адрес по очереди: браузер по умолчанию, затем другие."""
    attempts: list[Any] = []
    if os.name == "nt":
        args = _default_browser_args(url)
        if args:
            attempts.append(
                lambda command=args: _launch_browser_args(command)
            )
        attempts.append(
            lambda: _launch_browser_args(
                [os.environ.get("COMSPEC", "cmd.exe"), "/c", "start", "", url]
            )
        )
        for executable in _candidate_browsers():
            name = os.path.basename(executable).lower()
            command = [executable]
            if name in ("browser.exe", "chrome.exe", "msedge.exe", "opera.exe"):
                command.append("--new-window")
            command.append(url)
            attempts.append(
                lambda args=command: _launch_browser_args(args)
            )

    def via_webbrowser() -> bool:
        try:
            return bool(webbrowser.open(url))
        except Exception:
            return False

    attempts.append(via_webbrowser)
    return attempts


def _open_browser(url: str) -> bool:
    """Открыть адрес, не полагаясь только на os.startfile."""
    for attempt in _browser_attempts(url):
        if attempt():
            return True
    return False


def _open_browser_for_server(context: AppContext, url: str) -> None:
    """Открыть браузер и убедиться, что он действительно загрузил страницу."""
    context.page_opened.clear()
    for attempt in _browser_attempts(url):
        try:
            started = bool(attempt())
        except Exception:
            started = False
        if not started:
            continue
        if context.page_opened.wait(BROWSER_WAIT_SECONDS):
            return
    print(
        f"Не удалось открыть браузер автоматически. Откройте {url} вручную.",
        flush=True,
    )


def _open_browser_for_existing(port: int, url: str) -> bool:
    """Открыть браузер для уже работающего экземпляра и проверить загрузку."""
    health = _health_payload(port)
    if not isinstance(health, dict) or "browser_probe" not in health:
        return False
    probe = secrets.token_urlsafe(18)
    probe_url = f"{url}?browser_probe={probe}"
    for attempt in _browser_attempts(probe_url):
        try:
            started = bool(attempt())
        except Exception:
            started = False
        if not started:
            continue
        deadline = time.monotonic() + BROWSER_WAIT_SECONDS
        while time.monotonic() < deadline:
            payload = _health_payload(port)
            if isinstance(payload, dict) and payload.get("browser_probe") == probe:
                return True
            time.sleep(0.2)
    return False


def _find_labeled_value(text: str, labels: list[str]) -> str | None:
    names = "|".join(re.escape(label) for label in labels)
    match = re.search(
        rf"^\s*(?:{names})\s*[:\-—]\s*(.+?)\s*$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    return match.group(1).strip() if match else None


def _plain_brief_title(text: str) -> str:
    labeled = _find_labeled_value(text, ["Название", "Заголовок", "Тема"])
    if labeled:
        return " ".join(labeled.split())[:160]
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(
            r"^(?:аудитория|цель|тон|разделы|структура|тема)\s*[:\-—]",
            stripped,
            re.IGNORECASE,
        ):
            continue
        title = re.sub(r"^#{1,6}\s*", "", stripped).strip().strip("\"«»")
        if title:
            return " ".join(title.split())[:160]
    return "Материал по текстовому брифу"


def _plain_brief_sections(
    text: str,
    default: list[str] | None = None,
) -> list[str]:
    if default is None:
        default = ["Введение", "Основная часть", "Практические шаги", "Источники"]
    value = _find_labeled_value(text, ["Разделы", "Структура"])
    if not value:
        return list(default)
    sections = [
        part.strip(" .")
        for part in re.split(r"[;,]", value)
        if part.strip(" .")
    ]
    if not sections:
        return list(default)
    if not any(section.lower() == "источники" for section in sections):
        sections.append("Источники")
    return sections


def _source_value(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _next_text_brief_id(context: AppContext) -> str:
    base = time.strftime("text-%Y%m%d-%H%M%S")
    while True:
        candidate = f"{base}-{secrets.token_hex(2)}"
        if not (context.briefs_dir / f"{candidate}.md").exists():
            return candidate


def convert_plain_brief(
    plain_text: str,
    sources: Any,
    limits: dict[str, Any],
    brief_id: str,
    profile: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Собрать бриф с YAML-шапкой из обычного текста и списка источников."""
    if not isinstance(plain_text, str) or not plain_text.strip():
        raise BriefValidationError("Вставьте текст задания.")
    if len(plain_text) > MAX_BRIEF_CHARS:
        raise BriefValidationError("Текст задания слишком большой.")
    if plain_text.lstrip().startswith("---"):
        raise BriefValidationError(
            "Текст начинается с YAML-шапки. Используйте вкладку «Готовый бриф»."
        )
    if not isinstance(sources, list):
        raise BriefValidationError("Источники должны быть списком.")
    normalized_sources: list[dict[str, str]] = []
    for index, raw in enumerate(sources, start=1):
        if not isinstance(raw, dict):
            raise BriefValidationError(f"Источник {index}: ожидается объект.")
        normalized_sources.append(
            {
                "id": f"S{index}",
                "title": _source_value(raw.get("title")),
                "publisher": _source_value(raw.get("publisher")),
                "url": _source_value(raw.get("url")),
                "retrieved_at": _source_value(raw.get("retrieved_at")),
                "excerpt": _source_value(raw.get("excerpt")),
            }
        )

    try:
        deliverable = limits["deliverable"]
        default_word_count = {
            "min": deliverable["word_count"]["min"],
            "max": deliverable["word_count"]["max"],
        }
        language = deliverable["language"]
        output_format = deliverable["format"]
    except (KeyError, TypeError) as exc:
        raise BriefValidationError("Не удалось прочитать лимиты брифа.") from exc

    profile_data = profile if isinstance(profile, Mapping) else {}
    profile_word_count = profile_data.get("word_count")
    if isinstance(profile_word_count, Mapping):
        word_count = {
            "min": profile_word_count.get("min"),
            "max": profile_word_count.get("max"),
        }
    else:
        word_count = default_word_count
    profile_sections = profile_data.get("required_sections")
    default_sections = (
        [item for item in profile_sections if isinstance(item, str)]
        if isinstance(profile_sections, list)
        else None
    )
    text = plain_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    title = _plain_brief_title(text)
    frontmatter = {
        "brief_id": brief_id,
        "brief_version": "1.0",
        "title": title,
        "language": language,
        "format": output_format,
        "word_count": word_count,
        "audience": _find_labeled_value(text, ["Аудитория"])
        or profile_data.get("audience")
        or "Широкая аудитория",
        "goal": _find_labeled_value(text, ["Цель"])
        or profile_data.get("goal")
        or (
            "Подготовить понятный и полезный материал по теме брифа "
            "на основе предоставленных источников."
        ),
        "tone": _find_labeled_value(text, ["Тон"])
        or profile_data.get("tone")
        or "Спокойный, понятный, без канцелярита и агрессивных призывов.",
        "required_sections": _plain_brief_sections(text, default_sections),
        "sources": normalized_sources,
    }
    body = (
        f"# {title}\n\n"
        "## Задание\n\n"
        f"{text}\n\n"
        "## Дополнительные требования\n\n"
        "- Опираться только на пакет источников из этой шапки.\n"
        "- Ссылаться на источники метками `[S1]`, `[S2]` и так далее.\n"
        "- Завершить черновик разделом «Источники».\n"
        "- Не добавлять внешние источники, ссылки и факты, которых нет в пакете.\n"
        "- Писать на языке, указанном в поле `language`.\n"
    )
    markdown = (
        "---\n"
        + yaml.safe_dump(
            frontmatter,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )
        + "---\n\n"
        + body
        + "\n"
    )
    parse_brief(markdown, limits)
    return markdown, frontmatter


def _write_url_file(context: AppContext, url: str) -> None:
    path = context.project_root / ".tmp" / "web-url.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, url + "\n")
    except OSError:
        pass


def _error_page(title: str, message: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 3rem; line-height: 1.5; }}
    code {{ background: #f1f3f5; padding: 0.1rem 0.3rem; border-radius: 4px; }}
  </style>
</head>
<body>
  <main>
    <h1>{html.escape(title)}</h1>
    <p>{html.escape(message)}</p>
    <p><a href="/">Вернуться на главную</a></p>
  </main>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# HTTP-сервер
# ---------------------------------------------------------------------------


class WebServer(ThreadingHTTPServer):
    daemon_threads = True
    # На Windows SO_REUSEADDR позволяет нескольким серверам занять один порт,
    # поэтому там эксклюзивный bind обязателен.
    allow_reuse_address = os.name != "nt"

    def __init__(
        self,
        server_address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        context: AppContext,
    ) -> None:
        self.context = context
        super().__init__(server_address, handler)

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                self.socket.setsockopt(
                    socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1
                )
            except OSError:
                pass
        super().server_bind()


class WebHandler(BaseHTTPRequestHandler):
    server: WebServer

    def log_message(self, format: str, *args: object) -> None:
        return

    # -- ответы -----------------------------------------------------------------

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
        csp: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if csp:
            self.send_header("Content-Security-Policy", csp)
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, status: int, page: str, *, scripts: bool = False) -> None:
        script = "'unsafe-inline'" if scripts else "'none'"
        csp = (
            "default-src 'none'; style-src 'unsafe-inline'; "
            f"script-src {script}; connect-src 'self'; img-src 'self' data:; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        )
        self._send_bytes(
            status,
            page.encode("utf-8"),
            "text/html; charset=utf-8",
            csp=csp,
        )

    def _send_json(self, status: int, payload: Any) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            status,
            data,
            "application/json; charset=utf-8",
            csp="default-src 'none'",
        )

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"ok": False, "error": message})

    def _send_html_error(self, status: int, title: str, message: str) -> None:
        self._send_html(status, _error_page(title, message))

    def _ensure_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in self.server.context.allowed_hosts:
            self._send_error_json(400, "Недопустимый заголовок Host.")
            return False
        return True

    def _ensure_origin(self) -> bool:
        origin = (self.headers.get("Origin") or "").strip().lower()
        if not origin:
            return True
        parsed = urlsplit(origin)
        if parsed.scheme != "http" or parsed.netloc.lower() not in self.server.context.allowed_hosts:
            self._send_error_json(403, "Запрос с недопустимого источника отклонён.")
            return False
        return True

    def _ensure_csrf(self) -> bool:
        token = self.headers.get("X-CSRF-Token") or ""
        if not secrets.compare_digest(token, self.server.context.csrf_token):
            self._send_error_json(403, "Форма устарела. Обновите страницу и повторите.")
            return False
        return True

    def _read_json_body(self) -> dict[str, Any] | None:
        content_type = (
            (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        )
        if content_type != "application/json":
            self._send_error_json(415, "Ожидается JSON-запрос.")
            return None
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_error_json(411, "Не указан размер запроса.")
            return None
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_error_json(413, "Слишком большой запрос.")
            return None
        body = self.rfile.read(length)
        if len(body) != length:
            self._send_error_json(400, "Запрос оборван.")
            return None
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_error_json(400, "Некорректный JSON.")
            return None
        if not isinstance(payload, dict):
            self._send_error_json(400, "Ожидается JSON-объект.")
            return None
        return payload

    # -- проверка модели ---------------------------------------------------------

    def _build_selection(
        self,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        context = self.server.context
        try:
            registry = load_registry(context.registry_path)
        except ModelSelectionError as exc:
            return None, None, str(exc)
        provider = payload.get("provider")
        if not isinstance(provider, str) or not provider:
            return None, None, "Не выбран провайдер."
        provider_entry = next(
            (item for item in registry["providers"] if item["id"] == provider),
            None,
        )
        if provider_entry is None:
            return None, None, "Неизвестный провайдер."
        author_model = payload.get("author_model")
        verifier_model = payload.get("verifier_model")
        if not isinstance(author_model, str) or not author_model.strip():
            return None, None, "Не указана модель автора."
        if not isinstance(verifier_model, str) or not verifier_model.strip():
            return None, None, "Не указана модель проверяющего."
        raw_selection: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
        base_url = payload.get("base_url")
        for role, model in (
            ("author", author_model.strip()),
            ("verifier", verifier_model.strip()),
        ):
            entry: dict[str, Any] = {"provider": provider, "model": model}
            if provider_entry.get("allow_any_model"):
                if not isinstance(base_url, str) or not base_url.strip():
                    return None, None, "Не указан адрес OpenAI-совместимого API."
                entry["base_url"] = base_url.strip()
            raw_selection[role] = entry
        try:
            selection = validate_selection(raw_selection, registry)
        except ModelSelectionError as exc:
            return None, None, str(exc)
        return selection, registry, None

    # -- запуск дочернего процесса ----------------------------------------------

    def _record_run(self, run_id: str, mode: str, provider: str | None) -> None:
        context = self.server.context
        _register_run_mode(context, run_id, mode, provider)

    def _pump(
        self,
        process: subprocess.Popen[str],
        run_id: str,
        log_path: Path,
    ) -> None:
        context = self.server.context
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log:
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    with context.lock:
                        if context.active_run_id == run_id:
                            context.output_tail = (
                                context.output_tail + line
                            )[-MAX_OUTPUT_TAIL:]
                code = process.wait()
                with context.lock:
                    if context.active_run_id == run_id:
                        context.exit_code = code
        except Exception as exc:  # noqa: BLE001 - фоновый поток не должен падать молча
            with context.lock:
                if context.active_run_id == run_id:
                    context.output_tail = (
                        context.output_tail
                        + f"\nОшибка чтения вывода процесса: {exc}\n"
                    )[-MAX_OUTPUT_TAIL:]
                    context.exit_code = -1

    def _spawn(
        self,
        run_id: str,
        mode: str | None,
        api_key: str,
        provider: str | None,
    ) -> subprocess.Popen[str]:
        context = self.server.context
        pipeline_args = [
            "resume",
            "--run-id",
            run_id,
            "--project-root",
            str(context.project_root),
            "--runs-dir",
            str(context.runs_dir),
        ]
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--pipeline", *pipeline_args]
        else:
            command = [
                sys.executable,
                "-B",
                str(context.script_path),
                *pipeline_args,
            ]
        if mode in ("stub", "api"):
            command += ["--agent-backend", mode]
        env = os.environ.copy()
        if api_key:
            if provider == CUSTOM_PROVIDER_ID:
                env[CUSTOM_API_KEY_ENV] = api_key
            elif provider == "deepseek":
                env[DEEPSEEK_API_KEY_ENV] = api_key
            else:
                env[DEEPSEEK_API_KEY_ENV] = api_key
                env[CUSTOM_API_KEY_ENV] = api_key
        process = subprocess.Popen(
            command,
            cwd=str(context.project_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        # Вызывающий уже держит context.lock.
        context.active_process = process
        context.active_run_id = run_id
        context.active_mode = mode
        context.output_tail = ""
        context.exit_code = None
        log_path = context.logs_dir / f"web-{run_id}.log"
        thread = threading.Thread(
            target=self._pump,
            args=(process, run_id, log_path),
            daemon=True,
            name=f"web-run-{run_id}",
        )
        thread.start()
        return process

    # -- GET ---------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        if not self._ensure_host():
            return
        context = self.server.context
        parsed = urlsplit(self.path)
        path = parsed.path

        if path == "/favicon.ico":
            self._send_bytes(204, b"", "image/x-icon")
            return
        if path in ("/", "/index.html"):
            context.page_opened.set()
            probe_values = parse_qs(parsed.query).get("browser_probe")
            if probe_values:
                probe = probe_values[0].strip()
                if probe and len(probe) <= 128 and re.fullmatch(
                    r"[A-Za-z0-9_-]+", probe
                ):
                    context.browser_probe = probe
            try:
                page = _render_page(context)
            except (OSError, ModelSelectionError, PipelineCommonError) as exc:
                self._send_html_error(500, "Не удалось открыть страницу", str(exc))
                return
            self._send_html(200, page, scripts=True)
            return
        if path == "/api/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "app": APP_ID,
                    "version": ORCHESTRATOR_VERSION,
                    "features": SERVER_FEATURES,
                    "browser_probe": context.browser_probe,
                },
            )
            return
        if path == "/api/brief-template":
            try:
                data = context.brief_template_path.read_bytes()
            except OSError as exc:
                self._send_error_json(404, f"Шаблон брифа недоступен: {exc}")
                return
            self._send_bytes(
                200,
                data,
                "text/markdown; charset=utf-8",
                extra_headers={
                    "Content-Disposition": 'attachment; filename="brief-template.md"'
                },
                csp="default-src 'none'",
            )
            return
        if path == "/api/run/latest":
            run_id = _latest_run_id(context)
            self._send_json(
                200,
                {"ok": True, "run": _run_info(context, run_id) if run_id else None},
            )
            return
        match = re.fullmatch(r"/api/runs/([a-z0-9][a-z0-9-]{2,127})", path)
        if match:
            info = _run_info(context, match.group(1))
            if info is None:
                self._send_error_json(404, "Запуск не найден.")
                return
            self._send_json(200, {"ok": True, "run": info})
            return
        match = re.fullmatch(
            r"/api/runs/([a-z0-9][a-z0-9-]{2,127})/download", path
        )
        if match:
            run_id = match.group(1)
            run_dir = context.runs_dir / run_id
            final_path = run_dir / "final" / "approved-draft.md"
            if not final_path.is_file():
                self._send_error_json(404, "Готовый черновик ещё не создан.")
                return
            try:
                data = final_path.read_bytes()
            except OSError as exc:
                self._send_error_json(500, f"Не удалось прочитать черновик: {exc}")
                return
            self._send_bytes(
                200,
                data,
                "text/markdown; charset=utf-8",
                extra_headers={
                    "Content-Disposition": f'attachment; filename="{run_id}.md"'
                },
                csp="default-src 'none'",
            )
            return
        self._send_error_json(404, "Страница не найдена.")

    # -- POST --------------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802
        if not self._ensure_host() or not self._ensure_origin():
            return
        context = self.server.context
        parsed = urlsplit(self.path)
        path = parsed.path
        if not path.startswith("/api/"):
            self._send_error_json(404, "Страница не найдена.")
            return
        if not self._ensure_csrf():
            return
        payload = self._read_json_body()
        if payload is None:
            return
        if path == "/api/preflight":
            self._handle_preflight(payload)
        elif path == "/api/convert-brief":
            self._handle_convert_brief(payload)
        elif path == "/api/profiles":
            self._handle_save_profile(payload)
        elif path == "/api/runs":
            self._handle_start(payload)
        else:
            match = re.fullmatch(
                r"/api/runs/([a-z0-9][a-z0-9-]{2,127})/resume", path
            )
            if match:
                self._handle_resume(match.group(1), payload)
            else:
                self._send_error_json(404, "Страница не найдена.")

    def _handle_preflight(self, payload: dict[str, Any]) -> None:
        context = self.server.context
        brief_text = payload.get("brief_text")
        if not isinstance(brief_text, str) or not brief_text.strip():
            self._send_json(200, {"ok": False, "error": "Вставьте или загрузите бриф."})
            return
        if len(brief_text) > MAX_BRIEF_CHARS:
            self._send_json(200, {"ok": False, "error": "Бриф слишком большой."})
            return
        try:
            limits = read_yaml(context.limits_path)
            metadata = parse_brief(brief_text, limits)
        except (PipelineCommonError, BriefValidationError, KeyError, TypeError) as exc:
            self._send_json(200, {"ok": False, "error": str(exc)})
            return
        brief_id = metadata["brief_id"]
        brief_path = context.briefs_dir / f"{brief_id}.md"
        self._send_json(
            200,
            {
                "ok": True,
                "brief_id": brief_id,
                "title": metadata.get("title", ""),
                "topic": metadata.get("topic", ""),
                "existing": brief_path.exists(),
            },
        )

    def _handle_convert_brief(self, payload: dict[str, Any]) -> None:
        context = self.server.context
        plain_text = payload.get("plain_text")
        if not isinstance(plain_text, str) or not plain_text.strip():
            self._send_json(
                200, {"ok": False, "error": "Вставьте текст задания."}
            )
            return
        if len(plain_text) > MAX_BRIEF_CHARS:
            self._send_json(
                200, {"ok": False, "error": "Текст задания слишком большой."}
            )
            return
        try:
            limits = read_yaml(context.limits_path)
            profiles = _load_profiles(context, limits)
            profile_id = payload.get("profile_id")
            if isinstance(profile_id, str) and profile_id:
                profile = next(
                    (item for item in profiles if item["id"] == profile_id),
                    None,
                )
                if profile is None:
                    raise ValueError("Профиль формата не найден.")
            else:
                profile = profiles[0]
            brief_id = _next_text_brief_id(context)
            markdown, frontmatter = convert_plain_brief(
                plain_text,
                payload.get("sources"),
                limits,
                brief_id,
                profile=profile,
            )
        except (
            BriefValidationError,
            PipelineCommonError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            self._send_json(200, {"ok": False, "error": str(exc)})
            return
        self._send_json(
            200,
            {
                "ok": True,
                "brief_markdown": markdown,
                "brief_id": brief_id,
                "title": frontmatter["title"],
            },
        )

    def _handle_save_profile(self, payload: dict[str, Any]) -> None:
        context = self.server.context
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            self._send_json(
                200, {"ok": False, "error": "Укажите название профиля."}
            )
            return
        brief_text = payload.get("brief_text")
        if not isinstance(brief_text, str) or not brief_text.strip():
            self._send_json(
                200, {"ok": False, "error": "Вставьте бриф для сохранения профиля."}
            )
            return
        try:
            limits = read_yaml(context.limits_path)
            metadata = parse_brief(brief_text, limits)
            profiles, profile = _save_profile(
                context, name, metadata, limits
            )
        except (
            BriefValidationError,
            PipelineCommonError,
            ValueError,
            KeyError,
            TypeError,
            OSError,
        ) as exc:
            self._send_json(200, {"ok": False, "error": str(exc)})
            return
        self._send_json(
            200,
            {"ok": True, "profile": profile, "profiles": profiles},
        )

    def _handle_start(self, payload: dict[str, Any]) -> None:
        context = self.server.context
        brief_text = payload.get("brief_text")
        if not isinstance(brief_text, str) or not brief_text.strip():
            self._send_error_json(400, "Вставьте или загрузите бриф.")
            return
        if len(brief_text) > MAX_BRIEF_CHARS:
            self._send_error_json(413, "Бриф слишком большой.")
            return
        mode = payload.get("mode")
        if mode not in ("stub", "api"):
            self._send_error_json(400, "Неизвестный режим запуска.")
            return
        api_key = payload.get("api_key")
        api_key = api_key.strip() if isinstance(api_key, str) else ""
        try:
            limits = read_yaml(context.limits_path)
            metadata = parse_brief(brief_text, limits)
        except (PipelineCommonError, BriefValidationError, KeyError, TypeError) as exc:
            self._send_error_json(400, f"Бриф не прошёл проверку: {exc}")
            return
        selection, _registry, error = self._build_selection(payload)
        if error is not None or selection is None:
            self._send_error_json(400, error or "Ошибка выбора модели.")
            return
        if mode == "api" and not api_key:
            self._send_error_json(400, "Укажите API-ключ для запуска через API.")
            return
        provider = payload.get("provider")
        assert isinstance(provider, str)

        with context.lock:
            process = context.active_process
            if process is not None and process.poll() is None:
                self._send_error_json(
                    409,
                    f"Уже выполняется запуск {context.active_run_id}. "
                    "Дождитесь его завершения.",
                )
                return
            try:
                save_selection(context.selection_path, selection, _registry)
                brief_path = context.briefs_dir / f"{metadata['brief_id']}.md"
                brief_path.parent.mkdir(parents=True, exist_ok=True)
                write_text_atomic(brief_path, brief_text)
                run_id = next_run_id(context.runs_dir, metadata["brief_id"])
                initialize_run(
                    context.project_root,
                    context.runs_dir,
                    metadata["brief_id"],
                    run_id=run_id,
                )
            except Exception as exc:  # noqa: BLE001 - ошибки возвращаем в форму
                self._send_error_json(400, f"Не удалось создать запуск: {exc}")
                return
            self._record_run(run_id, mode, provider)
            try:
                self._spawn(run_id, mode, api_key if mode == "api" else "", provider)
            except OSError as exc:
                self._send_error_json(500, f"Не удалось запустить конвейер: {exc}")
                return
        self._send_json(201, {"ok": True, "run_id": run_id})

    def _handle_resume(self, run_id: str, payload: dict[str, Any]) -> None:
        context = self.server.context
        run_dir = context.runs_dir / run_id
        if not run_dir.is_dir():
            self._send_error_json(404, "Запуск не найден.")
            return
        status = _read_status(run_dir)
        status_name = status.get("status") if status else None
        if status_name in TERMINAL_STATUSES:
            self._send_error_json(409, "Запуск уже завершён.")
            return
        api_key = payload.get("api_key")
        api_key = api_key.strip() if isinstance(api_key, str) else ""
        sidecar_mode, sidecar_provider = _run_mode(context, run_id)
        mode = sidecar_mode or _mode_from_metadata(run_dir)
        provider = sidecar_provider or _provider_for_run(run_dir)
        if mode is None:
            self._send_error_json(
                409,
                "Не удалось определить режим этого запуска. "
                "Продолжите его из командной строки.",
            )
            return
        if mode == "api" and not api_key:
            self._send_error_json(400, "Укажите API-ключ, чтобы продолжить запуск.")
            return
        with context.lock:
            process = context.active_process
            if process is not None and process.poll() is None:
                self._send_error_json(
                    409,
                    f"Уже выполняется запуск {context.active_run_id}. "
                    "Дождитесь его завершения.",
                )
                return
            if status_name is not None and status_name not in RESUMABLE_STATUSES:
                self._send_error_json(409, "Этот запуск нельзя продолжить.")
                return
            try:
                self._spawn(
                    run_id,
                    mode,
                    api_key if mode != "stub" else "",
                    provider,
                )
            except OSError as exc:
                self._send_error_json(500, f"Не удалось запустить конвейер: {exc}")
                return
        self._send_json(200, {"ok": True, "run_id": run_id})


# ---------------------------------------------------------------------------
# Запуск
# ---------------------------------------------------------------------------


def _port_number(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("порт должен быть целым числом") from exc
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("порт должен быть от 0 до 65535")
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Локальный веб-сервис контентного конвейера."
    )
    parser.add_argument(
        "--port",
        type=_port_number,
        default=DEFAULT_PORT,
        help="Порт на 127.0.0.1 (по умолчанию 8765; 0 — выбрать свободный)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Не открывать браузер автоматически",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help=argparse.SUPPRESS,
    )
    return parser


def _health_payload(port: int) -> dict[str, Any] | None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request(
            "GET",
            "/api/health",
            headers={"Host": f"127.0.0.1:{port}"},
        )
        response = connection.getresponse()
        data = response.read(4096)
        if response.status != 200:
            return None
        payload = json.loads(data.decode("utf-8"))
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        connection.close()
    return payload if isinstance(payload, dict) else None


def _existing_app(port: int) -> bool:
    payload = _health_payload(port)
    return isinstance(payload, dict) and payload.get("app") == APP_ID


def _bind_server(
    context: AppContext,
    port: int,
) -> tuple[WebServer | None, int, bool]:
    """Вернуть сервер, порт и признак уже запущенного экземпляра."""
    candidates: list[int] = []
    if port == 0:
        candidates = [0]
    else:
        candidates = [port] + list(range(port + 1, port + 21)) + [0]
    for candidate in candidates:
        try:
            server = WebServer(("127.0.0.1", candidate), WebHandler, context)
        except OSError:
            if candidate != 0 and _existing_app(candidate):
                return None, candidate, True
            continue
        return server, server.server_address[1], False
    raise OSError("не удалось подобрать свободный порт")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    context = create_context(args.project_root)
    if not context.page_path.is_file():
        print(f"Не найдена страница интерфейса: {context.page_path}", file=sys.stderr)
        return 2
    try:
        server, port, already_running = _bind_server(context, args.port)
    except OSError as exc:
        print(f"Не удалось запустить локальный сервер: {exc}", file=sys.stderr)
        return 2
    url = f"http://127.0.0.1:{port}/"
    _write_url_file(context, url)
    if already_running:
        print("Сервис уже запущен:")
        print(f"  {url}")
        print("Открываю существующий экземпляр в браузере.")
        if not args.no_browser and not _open_browser_for_existing(port, url):
            print(
                "Не удалось открыть браузер. Если сервис был запущен до "
                "обновления, закройте его окно и запустите start.bat снова."
            )
            print(f"Либо откройте {url} вручную.")
        return 0
    assert server is not None
    context.allowed_hosts = {
        f"127.0.0.1:{port}".lower(),
        f"localhost:{port}".lower(),
    }
    print("Локальный сервис контентного конвейера запущен:")
    print(f"  {url}")
    print("Для остановки нажмите Ctrl+C или закройте это окно.")
    if not args.no_browser:
        threading.Thread(
            target=_open_browser_for_server,
            args=(context, url),
            daemon=True,
            name="browser-open",
        ).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
