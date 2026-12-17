from __future__ import annotations

import http.client
import json
import shutil
import sys
import threading
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))


def make_workdir() -> Path:
    path = TESTS_DIR / f".work-{uuid.uuid4().hex}"
    path.mkdir()
    return path


@contextmanager
def temporary_directory():
    path = make_workdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)

from model_selection import (  # noqa: E402
    ModelSelectionError,
    fallback_selection,
    load_registry,
    load_selection,
    save_selection,
    validate_registry,
    validate_selection,
)
from model_selector import (  # noqa: E402
    SelectorContext,
    SelectorHandler,
    SelectorServer,
)

REGISTRY = {
    "schema_version": "1.0",
    "providers": [
        {
            "id": "deepseek",
            "label": "DeepSeek",
            "models": [
                {"id": "deepseek-flash", "label": "DeepSeek V4.1 Flash"},
                {"id": "deepseek-v4-pro", "label": "DeepSeek V4 Pro"},
            ],
        }
    ],
}

SELECTION = {
    "schema_version": "1.0",
    "author": {"provider": "deepseek", "model": "deepseek-flash"},
    "verifier": {"provider": "deepseek", "model": "deepseek-v4-pro"},
}

CUSTOM_REGISTRY = {
    "schema_version": "1.0",
    "providers": [
        *REGISTRY["providers"],
        {
            "id": "openai-compatible",
            "label": "Другой (OpenAI-совместимый)",
            "allow_any_model": True,
            "models": [],
        },
    ],
}

CUSTOM_SELECTION = {
    "schema_version": "1.0",
    "author": {
        "provider": "openai-compatible",
        "model": "provider/model-author",
        "base_url": "https://openrouter.ai/api/v1/",
    },
    "verifier": {
        "provider": "openai-compatible",
        "model": "provider/model-verifier",
        "base_url": "https://openrouter.ai/api/v1/",
    },
}


class ModelSelectionUnitTests(unittest.TestCase):
    def test_project_registry_and_selection_load(self) -> None:
        registry = load_registry(ROOT / "config" / "model-registry.json")
        selection = load_selection(ROOT / "config" / "model-selection.json", registry)
        self.assertEqual(selection["author"]["provider"], "deepseek")
        self.assertEqual(selection["author"]["model"], "deepseek-flash")
        self.assertEqual(selection["verifier"]["provider"], "deepseek")
        self.assertEqual(selection["verifier"]["model"], "deepseek-v4-pro")

    def test_registry_and_selection_validate(self) -> None:
        registry = validate_registry(REGISTRY)
        selection = validate_selection(SELECTION, registry)
        self.assertEqual(selection["author"]["model"], "deepseek-flash")
        self.assertEqual(selection["verifier"]["model"], "deepseek-v4-pro")

    def test_registry_rejects_duplicate_model(self) -> None:
        broken = json.loads(json.dumps(REGISTRY))
        broken["providers"][0]["models"].append(
            {"id": "deepseek-flash", "label": "Duplicate"}
        )
        with self.assertRaises(ModelSelectionError):
            validate_registry(broken)

    def test_selection_rejects_unknown_model(self) -> None:
        broken = json.loads(json.dumps(SELECTION))
        broken["verifier"]["model"] = "not-a-model"
        with self.assertRaises(ModelSelectionError):
            validate_selection(broken, validate_registry(REGISTRY))

    def test_selection_rejects_unknown_provider(self) -> None:
        broken = json.loads(json.dumps(SELECTION))
        broken["author"]["provider"] = "unknown"
        with self.assertRaises(ModelSelectionError):
            validate_selection(broken, validate_registry(REGISTRY))

    def test_fallback_uses_first_and_second_model(self) -> None:
        fallback = fallback_selection(validate_registry(REGISTRY))
        self.assertEqual(fallback["author"]["model"], "deepseek-flash")
        self.assertEqual(fallback["verifier"]["model"], "deepseek-v4-pro")

    def test_custom_provider_accepts_any_model_and_base_url(self) -> None:
        registry = validate_registry(CUSTOM_REGISTRY)
        selection = validate_selection(CUSTOM_SELECTION, registry)
        self.assertEqual(selection["author"]["provider"], "openai-compatible")
        self.assertEqual(selection["author"]["model"], "provider/model-author")
        self.assertEqual(selection["author"]["base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(selection["verifier"]["base_url"], "https://openrouter.ai/api/v1")

    def test_custom_provider_requires_valid_base_url(self) -> None:
        registry = validate_registry(CUSTOM_REGISTRY)
        for value in (None, "", "ftp://example.com/v1", "https://user:pass@example.com/v1",
                      "https://example.com/v1?x=1", "not a url"):
            with self.subTest(value=value):
                broken = json.loads(json.dumps(CUSTOM_SELECTION))
                if value is None:
                    broken["author"].pop("base_url")
                else:
                    broken["author"]["base_url"] = value
                with self.assertRaises(ModelSelectionError):
                    validate_selection(broken, registry)

    def test_custom_provider_rejects_bad_model_identifier(self) -> None:
        registry = validate_registry(CUSTOM_REGISTRY)
        broken = json.loads(json.dumps(CUSTOM_SELECTION))
        broken["author"]["model"] = "bad model name"
        with self.assertRaises(ModelSelectionError):
            validate_selection(broken, registry)

    def test_custom_selection_roundtrip(self) -> None:
        with temporary_directory() as directory:
            path = directory / "model-selection.json"
            registry = validate_registry(CUSTOM_REGISTRY)
            saved = save_selection(path, CUSTOM_SELECTION, registry)
            loaded = load_selection(path, registry)
            self.assertEqual(loaded, saved)
            self.assertEqual(loaded["author"]["base_url"], "https://openrouter.ai/api/v1")

    def test_allow_any_model_must_be_boolean(self) -> None:
        broken = json.loads(json.dumps(CUSTOM_REGISTRY))
        broken["providers"][1]["allow_any_model"] = "yes"
        with self.assertRaises(ModelSelectionError):
            validate_registry(broken)

    def test_save_and_load_roundtrip(self) -> None:
        with temporary_directory() as directory:
            path = directory / "model-selection.json"
            registry = validate_registry(REGISTRY)
            saved = save_selection(path, SELECTION, registry)
            self.assertEqual(saved, SELECTION)
            self.assertEqual(load_selection(path, registry), SELECTION)
            self.assertTrue(path.read_text(encoding="utf-8").endswith("\n"))

    def test_invalid_selection_does_not_overwrite_file(self) -> None:
        with temporary_directory() as directory:
            path = directory / "model-selection.json"
            registry = validate_registry(REGISTRY)
            save_selection(path, SELECTION, registry)
            before = path.read_text(encoding="utf-8")
            broken = json.loads(json.dumps(SELECTION))
            broken["author"]["model"] = "missing"
            with self.assertRaises(ModelSelectionError):
                save_selection(path, broken, registry)
            self.assertEqual(path.read_text(encoding="utf-8"), before)


class ModelSelectorHttpTests(unittest.TestCase):
    csrf = "test-csrf-token"

    def setUp(self) -> None:
        self.workdir = make_workdir()
        self.registry_path = self.workdir / "model-registry.json"
        self.selection_path = self.workdir / "model-selection.json"
        self.registry_path.write_text(json.dumps(REGISTRY), encoding="utf-8")
        self.selection_path.write_text(json.dumps(SELECTION), encoding="utf-8")

        self.context = SelectorContext(
            registry_path=self.registry_path,
            selection_path=self.selection_path,
            template_path=ROOT / "web" / "model-selection.html",
            csrf_token=self.csrf,
        )
        self.server = SelectorServer(("127.0.0.1", 0), SelectorHandler, self.context)
        self.port = self.server.server_address[1]
        self.context.allowed_hosts = {
            f"127.0.0.1:{self.port}",
            f"localhost:{self.port}",
        }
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
        shutil.rmtree(self.workdir)

    def request(
        self,
        method: str,
        path: str,
        body: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], str]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        data = response.read().decode("utf-8")
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        status = response.status
        connection.close()
        return status, response_headers, data

    def form_body(self, *, csrf: str | None = None, author: dict | None = None, verifier: dict | None = None) -> str:
        return urlencode(
            {
                "csrf_token": self.csrf if csrf is None else csrf,
                "author": json.dumps(author or SELECTION["author"]),
                "verifier": json.dumps(verifier or SELECTION["verifier"]),
            }
        )

    def form_headers(self) -> dict[str, str]:
        return {"Content-Type": "application/x-www-form-urlencoded"}

    def test_page_renders_two_role_selects(self) -> None:
        status, headers, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn('name="author"', page)
        self.assertIn('name="verifier"', page)
        self.assertIn("DeepSeek V4.1 Flash (deepseek-flash)", page)
        self.assertIn("DeepSeek V4 Pro (deepseek-v4-pro)", page)
        self.assertNotIn("{{AUTHOR_OPTIONS}}", page)
        self.assertEqual(headers.get("cache-control"), "no-store")

    def test_save_selection_redirects(self) -> None:
        new_selection = {
            "author": {"provider": "deepseek", "model": "deepseek-v4-pro"},
            "verifier": {"provider": "deepseek", "model": "deepseek-flash"},
        }
        status, headers, _ = self.request(
            "POST",
            "/save",
            self.form_body(author=new_selection["author"], verifier=new_selection["verifier"]),
            self.form_headers(),
        )
        self.assertEqual(status, 303)
        self.assertEqual(headers.get("location"), "/?saved=1")
        saved = json.loads(self.selection_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["author"], new_selection["author"])
        self.assertEqual(saved["verifier"], new_selection["verifier"])

        status, _, page = self.request("GET", "/?saved=1")
        self.assertEqual(status, 200)
        self.assertIn("Выбор сохранён.", page)
        self.assertIn("notice success", page)

    def test_invalid_csrf_is_rejected(self) -> None:
        before = self.selection_path.read_text(encoding="utf-8")
        status, _, page = self.request(
            "POST",
            "/save",
            self.form_body(csrf="wrong-token"),
            self.form_headers(),
        )
        self.assertEqual(status, 403)
        self.assertIn("Форма устарела", page)
        self.assertEqual(self.selection_path.read_text(encoding="utf-8"), before)

    def test_unknown_model_is_rejected(self) -> None:
        before = self.selection_path.read_text(encoding="utf-8")
        status, _, page = self.request(
            "POST",
            "/save",
            self.form_body(author={"provider": "deepseek", "model": "not-a-model"}),
            self.form_headers(),
        )
        self.assertEqual(status, 400)
        self.assertIn("Не удалось сохранить выбор", page)
        self.assertEqual(self.selection_path.read_text(encoding="utf-8"), before)

    def test_foreign_host_is_rejected(self) -> None:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.putrequest("GET", "/", skip_host=True)
        connection.putheader("Host", "evil.example")
        connection.endheaders()
        response = connection.getresponse()
        body = response.read().decode("utf-8")
        status = response.status
        connection.close()
        self.assertEqual(status, 400)
        self.assertIn("Недопустимый заголовок Host", body)

    def test_missing_selection_falls_back_with_warning(self) -> None:
        self.selection_path.unlink()
        status, _, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Файл выбора ещё не создан", page)
        self.assertIn("DeepSeek V4.1 Flash (deepseek-flash)", page)
        self.assertNotIn("{{MESSAGE}}", page)


if __name__ == "__main__":
    unittest.main()
