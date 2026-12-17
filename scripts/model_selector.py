"""Локальная HTML-форма выбора провайдера и модели для ролей конвейера.

Запускается только на loopback-интерфейсе. Форма читает статический реестр
из config/model-registry.json и сохраняет выбор в config/model-selection.json.
"""

from __future__ import annotations

import argparse
import html
import json
import secrets
import sys
import threading
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from model_selection import (
    ROLE_LABELS,
    ROLES,
    SCHEMA_VERSION,
    ModelSelectionError,
    fallback_selection,
    load_registry,
    load_selection,
    save_selection,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "config" / "model-registry.json"
DEFAULT_SELECTION_PATH = PROJECT_ROOT / "config" / "model-selection.json"
DEFAULT_TEMPLATE_PATH = PROJECT_ROOT / "web" / "model-selection.html"
MAX_FORM_BYTES = 32 * 1024


@dataclass
class SelectorContext:
    registry_path: Path
    selection_path: Path
    template_path: Path
    csrf_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    allowed_hosts: set[str] = field(default_factory=set)
    save_lock: threading.Lock = field(default_factory=threading.Lock)


def _relative_or_absolute(path: Path) -> str:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(PROJECT_ROOT)
    except ValueError:
        return resolved.as_posix()
    return relative.as_posix()


def _option_label(label: str, identifier: str) -> str:
    if label == identifier:
        return identifier
    return f"{label} ({identifier})"


def _provider_label(provider: dict[str, Any]) -> str:
    if provider["label"] == provider["id"]:
        return provider["label"]
    return f"{provider['label']} ({provider['id']})"


def _option_value(provider_id: str, model_id: str) -> str:
    return json.dumps(
        {"provider": provider_id, "model": model_id},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def render_options(registry: dict[str, Any], selected: dict[str, str] | None) -> str:
    """Сформировать optgroup/option для одного select."""
    selected_provider = selected.get("provider") if selected else None
    selected_model = selected.get("model") if selected else None
    chunks: list[str] = []

    for provider in registry["providers"]:
        chunks.append(
            f'<optgroup label="{html.escape(_provider_label(provider), quote=True)}">'
        )
        for model in provider["models"]:
            value = _option_value(provider["id"], model["id"])
            display = _option_label(model["label"], model["id"])
            selected_attr = ""
            if provider["id"] == selected_provider and model["id"] == selected_model:
                selected_attr = " selected"
            chunks.append(
                f'<option value="{html.escape(value, quote=True)}"{selected_attr}>'
                f"{html.escape(display)}</option>"
            )
        chunks.append("</optgroup>")

    return "\n".join(chunks)


def _message_html(kind: str, text: str) -> str:
    return f'<div class="notice {kind}"><p>{html.escape(text)}</p></div>'


def _load_form_selection(
    context: SelectorContext,
    registry: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    messages: list[tuple[str, str]] = []
    try:
        selection = load_selection(context.selection_path, registry)
    except ModelSelectionError as exc:
        if context.selection_path.exists():
            messages.append(("warning", f"Текущий выбор не прошёл проверку: {exc}"))
        else:
            messages.append(
                ("warning", "Файл выбора ещё не создан; показаны значения по умолчанию.")
            )
        selection = fallback_selection(registry)
    return selection, messages


def render_page(
    context: SelectorContext,
    registry: dict[str, Any],
    selection: dict[str, Any],
    notices: list[tuple[str, str]] | None = None,
) -> str:
    template = context.template_path.read_text(encoding="utf-8")
    notice_html = "".join(
        _message_html(kind, text)
        for kind, text in (notices or [])
    )
    replacements = {
        "{{AUTHOR_OPTIONS}}": render_options(registry, selection.get("author")),
        "{{VERIFIER_OPTIONS}}": render_options(registry, selection.get("verifier")),
        "{{CSRF_TOKEN}}": html.escape(context.csrf_token, quote=True),
        "{{MESSAGE}}": notice_html,
        "{{SELECTION_PATH}}": html.escape(
            _relative_or_absolute(context.selection_path),
        ),
    }
    for marker, value in replacements.items():
        template = template.replace(marker, value)
    return template


def _error_page(title: str, message: str, *, home_link: bool = True) -> str:
    link = '<p><a href="/">Вернуться к форме</a></p>' if home_link else ""
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
</head>
<body>
  <main>
    <h1>{html.escape(title)}</h1>
    <p>{html.escape(message)}</p>
    {link}
  </main>
</body>
</html>
"""


class SelectorServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        context: SelectorContext,
    ) -> None:
        self.context = context
        super().__init__(server_address, handler)


class SelectorHandler(BaseHTTPRequestHandler):
    server: SelectorServer

    def log_message(self, format: str, *args: object) -> None:
        return

    # -- transport helpers -------------------------------------------------

    def _ensure_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in self.server.context.allowed_hosts:
            self._send_plain(400, "Недопустимый заголовок Host.")
            return False
        return True

    def _send_html(self, status: int, page: str) -> None:
        data = page.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
            "base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def _send_plain(self, status: int, message: str) -> None:
        data = (message + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error_page(self, status: int, title: str, message: str) -> None:
        self._send_html(status, _error_page(title, message))

    def _send_redirect(self, location: str) -> None:
        self.send_response(303)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_no_content(self) -> None:
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _current_selection(
        self,
        context: SelectorContext,
        registry: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            return load_selection(context.selection_path, registry)
        except ModelSelectionError:
            return fallback_selection(registry)

    # -- HTTP methods ------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        if not self._ensure_host():
            return

        context = self.server.context
        parsed = urlsplit(self.path)

        if parsed.path == "/favicon.ico":
            self._send_no_content()
            return

        if parsed.path not in ("/", "/index.html"):
            self._send_error_page(404, "Страница не найдена", "Проверьте адрес страницы.")
            return

        try:
            registry = load_registry(context.registry_path)
        except ModelSelectionError as exc:
            self._send_error_page(500, "Ошибка реестра моделей", str(exc))
            return

        notices: list[tuple[str, str]] = []
        if parse_qs(parsed.query).get("saved") == ["1"]:
            notices.append(("success", "Выбор сохранён."))

        selection, load_messages = _load_form_selection(context, registry)
        notices.extend(load_messages)

        try:
            page = render_page(context, registry, selection, notices)
        except OSError as exc:
            self._send_error_page(500, "Ошибка шаблона формы", str(exc))
            return

        self._send_html(200, page)

    def do_POST(self) -> None:  # noqa: N802
        if not self._ensure_host():
            return

        context = self.server.context
        parsed = urlsplit(self.path)
        if parsed.path != "/save":
            self._send_error_page(404, "Страница не найдена", "Проверьте адрес формы.")
            return

        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/x-www-form-urlencoded":
            self._send_error_page(
                415,
                "Неподдерживаемый формат запроса",
                "Ожидается отправка HTML-формы.",
            )
            return

        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_error_page(411, "Не указан размер запроса", "Обновите страницу и повторите.")
            return
        if length < 0:
            self._send_error_page(400, "Некорректный размер запроса", "Обновите страницу и повторите.")
            return
        if length > MAX_FORM_BYTES:
            self._send_error_page(413, "Слишком большой запрос", "Обновите страницу и повторите.")
            return

        body = self.rfile.read(length)
        if len(body) != length:
            self._send_error_page(400, "Запрос оборван", "Обновите страницу и повторите.")
            return

        try:
            fields = parse_qs(
                body.decode("utf-8"),
                keep_blank_values=True,
                max_num_fields=20,
            )
        except (UnicodeDecodeError, ValueError):
            self._send_error_page(400, "Некорректный запрос", "Обновите страницу и повторите.")
            return

        token = fields.get("csrf_token", [""])[0]
        if not secrets.compare_digest(token, context.csrf_token):
            self._send_error_page(
                403,
                "Запрос отклонён",
                "Форма устарела. Обновите страницу и повторите.",
            )
            return

        try:
            registry = load_registry(context.registry_path)
        except ModelSelectionError as exc:
            self._send_error_page(500, "Ошибка реестра моделей", str(exc))
            return

        try:
            raw_selection: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
            for role in ROLES:
                values = fields.get(role)
                if not values or len(values) != 1:
                    raise ModelSelectionError(
                        f"Не выбран вариант для роли «{ROLE_LABELS[role]}»."
                    )
                try:
                    value = json.loads(values[0])
                except json.JSONDecodeError as exc:
                    raise ModelSelectionError(
                        f"Некорректное значение для роли «{ROLE_LABELS[role]}»."
                    ) from exc
                if not isinstance(value, dict):
                    raise ModelSelectionError(
                        f"Некорректное значение для роли «{ROLE_LABELS[role]}»."
                    )
                raw_selection[role] = value

            with context.save_lock:
                saved = save_selection(context.selection_path, raw_selection, registry)
        except ModelSelectionError as exc:
            current = self._current_selection(context, registry)
            message = f"Не удалось сохранить выбор: {exc}"
            page = render_page(context, registry, current, [("error", message)])
            self._send_html(400, page)
            return
        except OSError as exc:
            self._send_error_page(
                500,
                "Не удалось записать файл выбора",
                f"{context.selection_path}: {exc}",
            )
            return

        print(
            "Сохранён выбор: "
            f"author={saved['author']['provider']}/{saved['author']['model']}; "
            f"verifier={saved['verifier']['provider']}/{saved['verifier']['model']}",
            flush=True,
        )
        self._send_redirect("/?saved=1")


# -- запуск ----------------------------------------------------------------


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
        description=(
            "Локальная HTML-форма выбора провайдера и модели для ролей "
            "автора и проверяющего."
        )
    )
    parser.add_argument(
        "--port",
        type=_port_number,
        default=8765,
        help="Порт на 127.0.0.1 (по умолчанию 8765; 0 — выбрать свободный)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Не открывать браузер автоматически",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=DEFAULT_SELECTION_PATH,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=DEFAULT_TEMPLATE_PATH,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    registry_path = args.registry.resolve()
    selection_path = args.selection.resolve()
    template_path = args.template.resolve()

    try:
        load_registry(registry_path)
    except ModelSelectionError as exc:
        print(f"Ошибка реестра моделей: {exc}", file=sys.stderr)
        return 2
    if not template_path.is_file():
        print(f"Не найден шаблон формы: {template_path}", file=sys.stderr)
        return 2

    context = SelectorContext(
        registry_path=registry_path,
        selection_path=selection_path,
        template_path=template_path,
    )
    try:
        server = SelectorServer(("127.0.0.1", args.port), SelectorHandler, context)
    except OSError as exc:
        print(f"Не удалось запустить локальный сервер на 127.0.0.1:{args.port}: {exc}", file=sys.stderr)
        return 2

    port = server.server_address[1]
    context.allowed_hosts = {
        f"127.0.0.1:{port}".lower(),
        f"localhost:{port}".lower(),
    }
    url = f"http://127.0.0.1:{port}/"

    print("Локальная форма выбора моделей запущена:")
    print(f"  {url}")
    print(f"Реестр: {_relative_or_absolute(registry_path)}")
    print(f"Выбор:  {_relative_or_absolute(selection_path)}")
    print("Для остановки нажмите Ctrl+C.", flush=True)

    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            print(f"Не удалось открыть браузер автоматически. Откройте {url} вручную.")

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
