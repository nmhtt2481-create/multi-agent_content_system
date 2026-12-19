from __future__ import annotations

import http.client
import json
import re
import shutil
import sys
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from orchestrator import initialize_run  # noqa: E402
from pipeline_common import parse_brief, read_yaml  # noqa: E402
from validate_artifacts import validate_run  # noqa: E402
from web_app import (  # noqa: E402
    WebHandler,
    WebServer,
    _browser_command_args,
    _open_browser_for_server,
    _write_url_file,
    create_context,
)


class WebAppHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workdir = TESTS_DIR / f".work-{uuid.uuid4().hex}"
        self.workdir.mkdir()
        self.project = self.workdir / "project"
        for name in ("config", "schemas", "templates"):
            shutil.copytree(ROOT / name, self.project / name)
        (self.project / "briefs").mkdir()
        for fixture in (TESTS_DIR / "fixtures").glob("*.md"):
            shutil.copyfile(fixture, self.project / "briefs" / fixture.name)

        self.context = create_context(self.project)
        self.server = WebServer(("127.0.0.1", 0), WebHandler, self.context)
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
        self.brief_text = (TESTS_DIR / "fixtures" / "brief-01.md").read_text(encoding="utf-8")
        status, _headers, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        match = re.search(r'<meta name="csrf-token" content="([^"]+)"', page)
        self.assertIsNotNone(match)
        self.csrf = match.group(1)

    def tearDown(self) -> None:
        process = self.context.active_process
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except Exception:
                    process.kill()
            if process.stdout is not None:
                process.stdout.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        shutil.rmtree(self.workdir, ignore_errors=True)

    def request(
        self,
        method: str,
        path: str,
        body: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], str]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=40)
        if isinstance(body, str):
            body = body.encode("utf-8")
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        data = response.read().decode("utf-8")
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        status = response.status
        connection.close()
        return status, response_headers, data

    def post_json(
        self,
        path: str,
        payload: dict,
        *,
        csrf: bool = True,
    ) -> tuple[int, dict]:
        headers = {"Content-Type": "application/json"}
        if csrf:
            headers["X-CSRF-Token"] = self.csrf
        status, _headers, body = self.request(
            "POST",
            path,
            json.dumps(payload, ensure_ascii=False),
            headers,
        )
        return status, json.loads(body)

    def wait_for_run(self, run_id: str, timeout: float = 45.0) -> dict:
        deadline = time.monotonic() + timeout
        last: dict | None = None
        while time.monotonic() < deadline:
            status, _headers, body = self.request(
                "GET", f"/api/runs/{run_id}"
            )
            if status == 200:
                last = json.loads(body)["run"]
                if not last["active"] and last["status"] in (
                    "approved",
                    "needs_human",
                    "failed",
                    "cancelled",
                ):
                    return last
            time.sleep(0.2)
        self.fail(f"Запуск не завершился вовремя: {last}")

    def test_page_health_and_bootstrap(self) -> None:
        status, _headers, body = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        health = json.loads(body)
        self.assertEqual(health["app"], "content-pipeline-web")
        self.assertIn("convert-brief", health["features"])
        self.assertIn("profiles", health["features"])

        status, headers, page = self.request(
            "GET", "/?browser_probe=probe-test-1"
        )
        self.assertEqual(status, 200)
        self.assertTrue(self.context.page_opened.is_set())
        status, _headers, body = self.request("GET", "/api/health")
        self.assertEqual(json.loads(body)["browser_probe"], "probe-test-1")
        self.assertIn("name=\"csrf-token\"", page)

        _write_url_file(self.context, "http://127.0.0.1:8765/")
        self.assertEqual(
            (self.project / ".tmp" / "web-url.txt").read_text(
                encoding="utf-8"
            ).strip(),
            "http://127.0.0.1:8765/",
        )
        self.assertIn("id=\"brief-text\"", page)
        self.assertIn("id=\"mode-plain\"", page)
        self.assertIn("id=\"plain-panel\"", page)
        self.assertIn("id=\"sources-list\"", page)
        self.assertIn("id=\"convert-btn\"", page)
        self.assertIn("id=\"profile-select\"", page)
        self.assertIn("id=\"queue-add-btn\"", page)
        self.assertIn("id=\"queue-list\"", page)
        self.assertIn("id=\"provider\"", page)
        self.assertNotIn("{{BOOTSTRAP_JSON}}", page)
        self.assertNotIn("{{CSRF_TOKEN}}", page)
        bootstrap = re.search(
            r'<script id="bootstrap" type="application/json">(.*?)</script>',
            page,
            re.S,
        )
        self.assertIsNotNone(bootstrap)
        data = json.loads(bootstrap.group(1))
        provider_ids = [item["id"] for item in data["registry"]["providers"]]
        self.assertIn("deepseek", provider_ids)
        self.assertIn("openai-compatible", provider_ids)
        self.assertEqual(data["custom_provider"], "openai-compatible")
        self.assertIn("profiles", data)
        self.assertTrue(any(item["id"] == "short-post" for item in data["profiles"]))
        self.assertIn("connect-src 'self'", headers.get("content-security-policy", ""))

    def test_preflight_accepts_and_rejects(self) -> None:
        status, data = self.post_json(
            "/api/preflight", {"brief_text": self.brief_text}
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["brief_id"], "brief-01")

        status, data = self.post_json(
            "/api/preflight", {"brief_text": "Текст без шапки"}
        )
        self.assertEqual(status, 200)
        self.assertFalse(data["ok"])
        self.assertIn("YAML", data["error"])

    @staticmethod
    def plain_sources() -> list[dict[str, str]]:
        return [
            {
                "title": f"Источник {index}",
                "publisher": "Издатель",
                "url": f"https://example.org/source-{index}",
                "retrieved_at": "2026-12-18",
                "excerpt": f"Факт из источника {index}.",
            }
            for index in range(1, 4)
        ]

    def test_convert_plain_text_and_sources_to_brief(self) -> None:
        plain_text = (
            "Название: Как это работает\n"
            "Аудитория: Разработчики\n"
            "Цель: Проверить преобразование обычного текста\n"
            "Тон: Спокойный и понятный\n"
            "Разделы: Введение; Основная часть; Заключение\n\n"
            "Нужно объяснить, как сервис собирает бриф из обычного текста."
        )
        status, data = self.post_json(
            "/api/convert-brief",
            {"plain_text": plain_text, "sources": self.plain_sources()},
        )
        self.assertEqual(status, 200, data)
        self.assertTrue(data["ok"])
        self.assertTrue(data["brief_id"].startswith("text-"))
        self.assertFalse(
            (self.project / "briefs" / f"{data['brief_id']}.md").exists()
        )

        limits = read_yaml(self.project / "config" / "limits.yaml")
        metadata = parse_brief(data["brief_markdown"], limits)
        self.assertEqual(metadata["brief_id"], data["brief_id"])
        self.assertEqual(metadata["title"], "Как это работает")
        self.assertEqual(metadata["audience"], "Разработчики")
        self.assertEqual(
            metadata["goal"], "Проверить преобразование обычного текста"
        )
        self.assertEqual(metadata["tone"], "Спокойный и понятный")
        self.assertEqual(
            metadata["required_sections"],
            ["Введение", "Основная часть", "Заключение", "Источники"],
        )
        self.assertEqual([source["id"] for source in metadata["sources"]], ["S1", "S2", "S3"])
        self.assertIn(
            "Нужно объяснить, как сервис собирает бриф",
            data["brief_markdown"],
        )

        status, preflight = self.post_json(
            "/api/preflight", {"brief_text": data["brief_markdown"]}
        )
        self.assertEqual(status, 200)
        self.assertTrue(preflight["ok"])

    def test_convert_plain_text_rejects_incomplete_sources_and_structured_brief(
        self,
    ) -> None:
        status, data = self.post_json(
            "/api/convert-brief",
            {"plain_text": "Обычный текст задания", "sources": []},
        )
        self.assertEqual(status, 200)
        self.assertFalse(data["ok"])
        self.assertIn("1–5", data["error"])

        status, data = self.post_json(
            "/api/convert-brief",
            {
                "plain_text": "Обычный текст задания",
                "sources": self.plain_sources()[:1],
            },
        )
        self.assertEqual(status, 200, data)
        self.assertTrue(data["ok"])
        metadata = parse_brief(
            data["brief_markdown"],
            read_yaml(self.project / "config" / "limits.yaml"),
        )
        self.assertEqual(len(metadata["sources"]), 1)

        status, data = self.post_json(
            "/api/convert-brief",
            {
                "plain_text": "---\nbrief_id: brief-01\n---\n\nТекст",
                "sources": self.plain_sources(),
            },
        )
        self.assertEqual(status, 200)
        self.assertFalse(data["ok"])
        self.assertIn("Готовый бриф", data["error"])

    def test_convert_plain_text_uses_selected_profile(self) -> None:
        status, data = self.post_json(
            "/api/convert-brief",
            {
                "plain_text": "Короткая заметка о том, как выбрать формат материала.",
                "sources": self.plain_sources(),
                "profile_id": "short-post",
            },
        )
        self.assertEqual(status, 200, data)
        self.assertTrue(data["ok"])
        metadata = parse_brief(
            data["brief_markdown"],
            read_yaml(self.project / "config" / "limits.yaml"),
        )
        self.assertEqual(metadata["word_count"], {"min": 80, "max": 160})
        self.assertEqual(
            metadata["required_sections"],
            ["Основная мысль", "Практический совет", "Источники"],
        )
        self.assertEqual(metadata["audience"], "Аудитория социальных сетей")

    def test_save_profile_endpoint(self) -> None:
        status, converted = self.post_json(
            "/api/convert-brief",
            {
                "plain_text": "Материал для сохранённого профиля.",
                "sources": self.plain_sources(),
                "profile_id": "short-post",
            },
        )
        self.assertEqual(status, 200, converted)
        self.assertTrue(converted["ok"])

        status, saved = self.post_json(
            "/api/profiles",
            {
                "name": "Тестовый формат",
                "brief_text": converted["brief_markdown"],
            },
        )
        self.assertEqual(status, 200, saved)
        self.assertTrue(saved["ok"])
        self.assertEqual(saved["profile"]["label"], "Тестовый формат")
        self.assertEqual(
            saved["profile"]["word_count"], {"min": 80, "max": 160}
        )
        profiles_file = json.loads(
            (self.project / "config" / "profiles.json").read_text(
                encoding="utf-8"
            )
        )
        labels = [item["label"] for item in profiles_file["profiles"]]
        self.assertIn("Тестовый формат", labels)

    def test_csrf_and_foreign_host_are_rejected(self) -> None:
        status, data = self.post_json(
            "/api/preflight", {"brief_text": self.brief_text}, csrf=False
        )
        self.assertEqual(status, 403)
        self.assertFalse(data["ok"])

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.putrequest("GET", "/api/health", skip_host=True)
        connection.putheader("Host", "evil.example")
        connection.endheaders()
        response = connection.getresponse()
        body = response.read().decode("utf-8")
        connection.close()
        self.assertEqual(response.status, 400)
        self.assertIn("Host", body)

    def test_start_stub_run_and_download(self) -> None:
        status, data = self.post_json(
            "/api/runs",
            {
                "brief_text": self.brief_text,
                "mode": "stub",
                "provider": "deepseek",
                "author_model": "deepseek-flash",
                "verifier_model": "deepseek-v4-pro",
                "base_url": "",
                "api_key": "",
            },
        )
        self.assertEqual(status, 201, data)
        run_id = data["run_id"]
        info = self.wait_for_run(run_id)
        self.assertEqual(info["status"], "approved")
        self.assertTrue(info["result_available"])
        self.assertFalse(info["active"])
        self.assertIn("Тестовый бриф", info["title"])

        status, headers, body = self.request("GET", f"/api/runs/{run_id}/download")
        self.assertEqual(status, 200)
        self.assertIn(f'filename="{run_id}.md"', headers.get("content-disposition", ""))
        self.assertTrue(body.startswith("# "))
        self.assertEqual(validate_run(self.project / "runs" / run_id), [])

        status, _headers, body = self.request("GET", "/api/run/latest")
        self.assertEqual(status, 200)
        latest = json.loads(body)["run"]
        self.assertEqual(latest["run_id"], run_id)

    def test_custom_provider_stub_run_records_base_url(self) -> None:
        status, data = self.post_json(
            "/api/runs",
            {
                "brief_text": self.brief_text,
                "mode": "stub",
                "provider": "openai-compatible",
                "author_model": "provider/author-model",
                "verifier_model": "provider/verifier-model",
                "base_url": "https://aggregator.example/v1",
                "api_key": "",
            },
        )
        self.assertEqual(status, 201, data)
        run_id = data["run_id"]
        info = self.wait_for_run(run_id)
        self.assertEqual(info["status"], "approved", info.get("output_tail", ""))
        manifest = json.loads(
            (self.project / "runs" / run_id / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            manifest["models"]["author"]["provider"], "openai-compatible"
        )
        self.assertEqual(
            manifest["models"]["author"]["base_url"],
            "https://aggregator.example/v1",
        )
        self.assertEqual(
            manifest["models"]["verifier"]["model"], "provider/verifier-model"
        )

    def test_api_mode_requires_key_and_known_model(self) -> None:
        payload = {
            "brief_text": self.brief_text,
            "mode": "api",
            "provider": "deepseek",
            "author_model": "deepseek-flash",
            "verifier_model": "deepseek-v4-pro",
            "base_url": "",
            "api_key": "",
        }
        status, data = self.post_json("/api/runs", payload)
        self.assertEqual(status, 400)
        self.assertIn("API-ключ", data["error"])

        payload["author_model"] = "unknown-model"
        payload["api_key"] = "sk-test-secret-must-not-be-stored"
        status, data = self.post_json("/api/runs", payload)
        self.assertEqual(status, 400)
        self.assertFalse((self.project / "runs").exists() and any(
            (self.project / "runs").iterdir()
        ))
        for path in self.project.rglob("*"):
            if path.is_file():
                self.assertNotIn(
                    "sk-test-secret-must-not-be-stored",
                    path.read_text(encoding="utf-8", errors="ignore"),
                    str(path),
                )

    def test_resume_queued_run(self) -> None:
        run_id = "run-resume-test"
        initialize_run(
            self.project,
            self.project / "runs",
            "brief-01",
            run_id=run_id,
        )
        status, _headers, body = self.request("GET", f"/api/runs/{run_id}")
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)["run"]["can_resume"])

        status, data = self.post_json(
            f"/api/runs/{run_id}/resume", {"api_key": ""}
        )
        self.assertEqual(status, 409)
        self.assertIn("из командной строки", data["error"])

        index_path = self.project / "logs" / "web-runs.json"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(
            json.dumps({run_id: {"mode": "stub", "provider": "deepseek"}}),
            encoding="utf-8",
        )
        status, data = self.post_json(
            f"/api/runs/{run_id}/resume", {"api_key": ""}
        )
        self.assertEqual(status, 200, data)
        info = self.wait_for_run(run_id)
        self.assertEqual(
            info["status"],
            "approved",
            json.dumps(info, ensure_ascii=False, indent=2),
        )


class BrowserLaunchTests(unittest.TestCase):
    def test_open_browser_falls_back_when_page_is_not_loaded(self) -> None:
        context = create_context(ROOT)
        context.page_opened.set()
        calls: list[str] = []

        def first() -> bool:
            calls.append("first")
            return True

        def second() -> bool:
            calls.append("second")
            timer = threading.Timer(0.05, context.page_opened.set)
            timer.daemon = True
            timer.start()
            return True

        with patch("web_app._browser_attempts", return_value=[first, second]), patch(
            "web_app.BROWSER_WAIT_SECONDS", 0.2
        ):
            _open_browser_for_server(context, "http://127.0.0.1:1/")
        self.assertEqual(calls, ["first", "second"])
        self.assertTrue(context.page_opened.is_set())

    def test_browser_command_arguments(self) -> None:
        url = "http://127.0.0.1:8765/"
        cases = [
            (
                r'"C:\Program Files\Yandex\YandexBrowser\Application\browser.exe" '
                "--single-argument %1",
                [
                    r"C:\Program Files\Yandex\YandexBrowser\Application\browser.exe",
                    "--single-argument",
                    url,
                ],
            ),
            (
                r'"C:\Chrome\chrome.exe" --new-window',
                [r"C:\Chrome\chrome.exe", "--new-window", url],
            ),
            ('"C:\\broken', None),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(_browser_command_args(command, url), expected)


if __name__ == "__main__":
    unittest.main()
