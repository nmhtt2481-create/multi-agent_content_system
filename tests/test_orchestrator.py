from __future__ import annotations

import io
import json
import shutil
import sys
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from agent_backend import AgentPolicyBlockError, AgentReply, AgentTransientError  # noqa: E402
from orchestrator import Orchestrator, initialize_run  # noqa: E402
from pipeline_common import count_words, read_json, read_yaml, sha256_file  # noqa: E402
from run_pipeline import main as cli_main  # noqa: E402
from stub_agents import StubAgentBackend  # noqa: E402
from validate_artifacts import validate_run  # noqa: E402


class TransientSafetyOnce(StubAgentBackend):
    def __init__(self, scenario: str = "approve") -> None:
        super().__init__(scenario)
        self.safety_calls = 0

    def safety_gate(self, request):
        self.safety_calls += 1
        if self.safety_calls == 1:
            raise AgentTransientError("Тестовая временная ошибка входного гейта")
        return super().safety_gate(request)


class PersistentSafetyFailure(StubAgentBackend):
    def __init__(self, scenario: str = "approve") -> None:
        super().__init__(scenario)
        self.safety_calls = 0

    def safety_gate(self, request):
        self.safety_calls += 1
        raise AgentTransientError("Постоянная тестовая ошибка входного гейта")


class PolicyBlockSafetyBackend(StubAgentBackend):
    def safety_gate(self, request):
        raise AgentPolicyBlockError("Ответ заблокирован политикой провайдера")


class InvalidVerdictOnce(StubAgentBackend):
    def __init__(self, scenario: str = "approve") -> None:
        super().__init__(scenario)
        self.review_calls = 0

    def verifier_review(self, request):
        self.review_calls += 1
        reply = super().verifier_review(request)
        if self.review_calls == 1:
            payload = dict(reply.payload)
            payload["non_blocking_total"] = 0
            return AgentReply(payload=payload, report_markdown=reply.report_markdown)
        return reply


class InterruptingAuthorBackend(StubAgentBackend):
    def author_draft(self, request):
        raise KeyboardInterrupt()


class RecordingBackend(StubAgentBackend):
    def __init__(self, scenario: str = "approve") -> None:
        super().__init__(scenario)
        self.safety_requests = []
        self.author_requests = []
        self.review_requests = []

    def safety_gate(self, request):
        self.safety_requests.append(request)
        return super().safety_gate(request)

    def author_draft(self, request):
        self.author_requests.append(request)
        return super().author_draft(request)

    def verifier_review(self, request):
        self.review_requests.append(request)
        return super().verifier_review(request)


class OrchestratorIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workdir = TESTS_DIR / f".work-{uuid.uuid4().hex}"
        self.workdir.mkdir()
        self.project = self.workdir / "project"
        for name in ("config", "schemas", "templates"):
            shutil.copytree(ROOT / name, self.project / name)
        (self.project / "briefs").mkdir()
        for brief in (TESTS_DIR / "fixtures").glob("*.md"):
            shutil.copyfile(brief, self.project / "briefs" / brief.name)
        self.runs_dir = self.project / "runs"
        self.runs_dir.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)

    def _init_run(self, run_id: str, brief_id: str = "brief-01") -> Path:
        return initialize_run(
            self.project,
            self.runs_dir,
            brief_id,
            run_id=run_id,
        )

    def _execute(
        self,
        run_dir: Path,
        scenario: str = "approve",
        *,
        backend=None,
        sleep=None,
    ):
        agent = backend if backend is not None else StubAgentBackend(scenario)
        orchestrator = Orchestrator(
            run_dir,
            agent,
            sleep=sleep if sleep is not None else (lambda _delay: None),
        )
        result = orchestrator.execute()
        return orchestrator, result

    @staticmethod
    def _events(run_dir: Path) -> list[dict]:
        lines = (run_dir / "audit" / "run.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    @classmethod
    def _actions(cls, run_dir: Path) -> list[str]:
        return [event["action"] for event in cls._events(run_dir)]

    def _assert_valid(self, run_dir: Path) -> None:
        errors = validate_run(run_dir)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_initialize_run_freezes_inputs_and_queues(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        self._assert_valid(run_dir)

        manifest = read_json(run_dir / "manifest.json")
        status = read_json(run_dir / "status.json")
        events = self._events(run_dir)
        source_pipeline = read_yaml(self.project / "config" / "pipeline.yaml")
        required_ids = [
            entry["id"] for entry in source_pipeline["inputs"]["required"]
        ]

        self.assertEqual(manifest["run_id"], "run-01-brief-01")
        self.assertEqual(manifest["brief"], {"id": "brief-01", "version": "1.0"})
        self.assertEqual(
            manifest["models"]["author"]["provider"],
            "deepseek",
        )
        self.assertEqual(manifest["models"]["author"]["model"], "deepseek-flash")
        self.assertEqual(manifest["models"]["verifier"]["model"], "deepseek-v4-pro")
        self.assertEqual(manifest["models"]["author"]["generation"]["thinking"], "disabled")
        self.assertEqual(manifest["models"]["verifier"]["generation"]["thinking"], "enabled")
        self.assertEqual(manifest["models"]["author"]["generation"]["max_output_tokens"], 4096)
        self.assertEqual(
            manifest["models"]["verifier"]["generation"]["max_output_tokens"],
            16384,
        )
        self.assertEqual([entry["id"] for entry in manifest["inputs"]], required_ids)

        for entry in manifest["inputs"]:
            source = self.project / entry["source"]
            snapshot = run_dir / entry["snapshot"]
            self.assertTrue(snapshot.is_file(), entry["id"])
            self.assertEqual(sha256_file(snapshot), entry["sha256"], entry["id"])
            self.assertEqual(source.read_bytes(), snapshot.read_bytes(), entry["id"])

        self.assertEqual(status["status"], "queued")
        self.assertEqual(status["stage"], "intake")
        self.assertEqual(status["iteration"], 0)
        self.assertEqual([event["action"] for event in events], ["run_created"])
        self.assertEqual(status["last_event_id"], events[-1]["event_id"])
        self.assertEqual(events[0]["previous_hash"], "0" * 64)

    def test_approved_run_binds_draft_verdict_and_final(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        manifest_hash_before = sha256_file(run_dir / "manifest.json")

        _, result = self._execute(run_dir, "approve")

        self.assertEqual(result["status"], "approved")
        self.assertEqual(sha256_file(run_dir / "manifest.json"), manifest_hash_before)
        self.assertEqual(
            self._actions(run_dir),
            [
                "run_created",
                "run_started",
                "safety_gate_completed",
                "draft_created",
                "review_completed",
                "run_approved",
            ],
        )

        draft_path = run_dir / "author" / "drafts" / "iteration-01.md"
        final_path = run_dir / "final" / "approved-draft.md"
        verdict_path = run_dir / "verifier" / "verdicts" / "iteration-01.json"
        approval = read_json(run_dir / "final" / "approval.json")
        status = read_json(run_dir / "status.json")

        self.assertEqual(final_path.read_bytes(), draft_path.read_bytes())
        words = count_words(draft_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(words, 700)
        self.assertLessEqual(words, 900)
        self.assertEqual(approval["iteration"], 1)
        self.assertEqual(
            approval["approved_draft"]["sha256"],
            sha256_file(final_path),
        )
        self.assertEqual(
            approval["reviewed_draft"]["sha256"],
            sha256_file(draft_path),
        )
        self.assertEqual(approval["verdict"]["sha256"], sha256_file(verdict_path))
        self.assertEqual(
            approval["approved_draft"]["sha256"],
            approval["reviewed_draft"]["sha256"],
        )
        self.assertEqual(status["status"], "approved")
        self.assertEqual(status["stage"], "finalize")
        self.assertEqual(status["last_event_id"], len(self._events(run_dir)))
        self.assertTrue((run_dir / "system" / "execution-metadata.json").is_file())
        self._assert_valid(run_dir)

    def test_revision_once_uses_second_draft_and_resolves_issue(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        _, result = self._execute(run_dir, "revision_once")

        self.assertEqual(result["status"], "approved")
        self.assertEqual(
            self._actions(run_dir),
            [
                "run_created",
                "run_started",
                "safety_gate_completed",
                "draft_created",
                "review_completed",
                "draft_created",
                "review_completed",
                "run_approved",
            ],
        )
        draft_1 = run_dir / "author" / "drafts" / "iteration-01.md"
        draft_2 = run_dir / "author" / "drafts" / "iteration-02.md"
        verdict_1 = read_json(run_dir / "verifier" / "verdicts" / "iteration-01.json")
        verdict_2 = read_json(run_dir / "verifier" / "verdicts" / "iteration-02.json")
        approval = read_json(run_dir / "final" / "approval.json")

        self.assertEqual(verdict_1["decision"], "revision_required")
        self.assertEqual(verdict_2["decision"], "approved")
        self.assertEqual(
            [item["status"] for item in verdict_2["previous_issues"]],
            ["resolved"],
        )
        self.assertNotEqual(draft_1.read_text(encoding="utf-8"), draft_2.read_text(encoding="utf-8"))
        self.assertEqual(
            (run_dir / "final" / "approved-draft.md").read_bytes(),
            draft_2.read_bytes(),
        )
        self.assertEqual(approval["iteration"], 2)
        self.assertEqual(result["iteration"], 2)
        self._assert_valid(run_dir)

    def test_iteration_limit_escalates_after_three_drafts(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        _, result = self._execute(run_dir, "always_revise")

        self.assertEqual(result["status"], "needs_human")
        self.assertEqual(result["reason_code"], "iteration_limit_reached")
        self.assertEqual(result["stage"], "escalate")
        self.assertEqual(result["iteration"], 3)
        events = self._events(run_dir)
        self.assertEqual(
            len([event for event in events if event["action"] == "draft_created"]),
            3,
        )
        self.assertEqual(
            len([event for event in events if event["action"] == "review_completed"]),
            3,
        )
        self.assertEqual(
            [event["action"] for event in events][-2:],
            ["revision_limit_reached", "run_needs_human"],
        )
        self.assertFalse((run_dir / "final" / "approval.json").exists())
        self.assertFalse((run_dir / "final" / "approved-draft.md").exists())
        self._assert_valid(run_dir)

    def test_safety_gate_terminal_decisions(self) -> None:
        cases = [
            (
                "safety_needs_human",
                "needs_human",
                "verifier_requested_human",
                "run_needs_human",
                "escalate",
            ),
            (
                "safety_reject",
                "cancelled",
                "safety_reject",
                "run_cancelled",
                "cancel",
            ),
        ]
        for index, (scenario, status, reason_code, terminal_action, stage) in enumerate(
            cases,
            start=1,
        ):
            with self.subTest(scenario=scenario):
                run_dir = self._init_run(f"run-{index:02d}-brief-01")
                _, result = self._execute(run_dir, scenario)
                events = self._events(run_dir)

                self.assertEqual(result["status"], status)
                self.assertEqual(result["reason_code"], reason_code)
                self.assertEqual(result["stage"], stage)
                self.assertEqual(result["iteration"], 0)
                self.assertEqual(events[-1]["action"], terminal_action)
                self.assertEqual(
                    list((run_dir / "author" / "drafts").glob("*.md")),
                    [],
                )
                self._assert_valid(run_dir)

    def test_review_needs_human_stops_after_first_review(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        _, result = self._execute(run_dir, "review_needs_human")

        verdict = read_json(run_dir / "verifier" / "verdicts" / "iteration-01.json")
        self.assertEqual(result["status"], "needs_human")
        self.assertEqual(result["reason_code"], "verifier_requested_human")
        self.assertEqual(result["iteration"], 1)
        self.assertEqual(result["stage"], "escalate")
        self.assertEqual(verdict["decision"], "needs_human")
        self.assertEqual(result["reason_text"], verdict["needs_human_reason"])
        self.assertEqual(
            len(
                [
                    event
                    for event in self._events(run_dir)
                    if event["action"] == "draft_created"
                ]
            ),
            1,
        )
        self.assertFalse((run_dir / "final" / "approval.json").exists())
        self._assert_valid(run_dir)

    def test_needs_human_after_revision_keeps_previous_issue_visible(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        _, result = self._execute(run_dir, "revision_then_needs_human")

        verdict_2 = read_json(run_dir / "verifier" / "verdicts" / "iteration-02.json")
        self.assertEqual(result["status"], "needs_human")
        self.assertEqual(result["iteration"], 2)
        self.assertEqual(verdict_2["decision"], "needs_human")
        self.assertEqual(
            [item["status"] for item in verdict_2["previous_issues"]],
            ["open"],
        )
        self.assertEqual(len(verdict_2["required_changes"]), 1)
        self._assert_valid(run_dir)

    def test_safety_constraints_reach_author_and_verifier(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        backend = RecordingBackend("safe_with_constraints")

        _, result = self._execute(run_dir, backend=backend)

        gate = read_json(run_dir / "safety" / "intake-gate.json")
        expected = tuple(gate["constraints"])
        self.assertEqual(result["status"], "approved")
        self.assertEqual(gate["decision"], "safe_with_constraints")
        self.assertTrue(expected)
        self.assertEqual(len(backend.author_requests), 1)
        self.assertEqual(backend.author_requests[0].safety_constraints, expected)
        self.assertEqual(len(backend.review_requests), 1)
        self.assertEqual(backend.review_requests[0].safety_constraints, expected)
        self._assert_valid(run_dir)

    def test_transient_error_is_retried(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        backend = TransientSafetyOnce("approve")
        sleeps: list[float] = []

        _, result = self._execute(run_dir, backend=backend, sleep=sleeps.append)

        events = self._events(run_dir)
        error_files = list((run_dir / "system" / "errors").glob("error-*.json"))
        self.assertEqual(result["status"], "approved")
        self.assertEqual(backend.safety_calls, 2)
        self.assertEqual(sleeps, [5.0])
        self.assertEqual(
            len([event for event in events if event["action"] == "model_call_failed"]),
            1,
        )
        self.assertEqual(len(error_files), 1)
        self._assert_valid(run_dir)

    def test_invalid_review_output_is_retried_without_new_iteration(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        backend = InvalidVerdictOnce("approve")
        sleeps: list[float] = []

        _, result = self._execute(run_dir, backend=backend, sleep=sleeps.append)

        events = self._events(run_dir)
        self.assertEqual(result["status"], "approved")
        self.assertEqual(backend.review_calls, 2)
        self.assertEqual(sleeps, [5.0])
        self.assertEqual(
            len([event for event in events if event["action"] == "draft_created"]),
            1,
        )
        self.assertEqual(
            len([event for event in events if event["action"] == "review_completed"]),
            1,
        )
        self.assertEqual(
            len([event for event in events if event["action"] == "model_call_failed"]),
            1,
        )
        self._assert_valid(run_dir)

    def test_provider_policy_block_escalates_to_needs_human(self) -> None:
        run_dir = self._init_run("run-01-brief-01")

        _, result = self._execute(
            run_dir,
            backend=PolicyBlockSafetyBackend("approve"),
        )

        self.assertEqual(result["status"], "needs_human")
        self.assertEqual(result["reason_code"], "policy_block")
        self.assertEqual(result["stage"], "escalate")
        self.assertEqual(
            self._actions(run_dir),
            [
                "run_created",
                "run_started",
                "model_call_failed",
                "run_needs_human",
            ],
        )
        self.assertEqual(
            len(list((run_dir / "system" / "errors").glob("error-*.json"))),
            1,
        )
        self.assertFalse((run_dir / "safety" / "intake-gate.json").exists())
        self.assertFalse(list((run_dir / "author" / "drafts").glob("*.md")))
        self._assert_valid(run_dir)

    def test_persistent_failure_marks_run_failed(self) -> None:
        run_dir = self._init_run("run-01-brief-01")
        backend = PersistentSafetyFailure("approve")
        sleeps: list[float] = []

        _, result = self._execute(run_dir, backend=backend, sleep=sleeps.append)

        events = self._events(run_dir)
        error_files = list((run_dir / "system" / "errors").glob("error-*.json"))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["reason_code"], "technical_error")
        self.assertEqual(result["stage"], "safety_gate")
        self.assertEqual(backend.safety_calls, 3)
        self.assertEqual(sleeps, [5.0, 20.0])
        self.assertEqual(
            [event["action"] for event in events],
            [
                "run_created",
                "run_started",
                "model_call_failed",
                "model_call_failed",
                "model_call_failed",
                "run_failed",
            ],
        )
        self.assertEqual(len(error_files), 3)
        self.assertFalse(list((run_dir / "author" / "drafts").glob("*.md")))
        self._assert_valid(run_dir)

    def test_interrupted_author_call_resumes_from_completed_stage(self) -> None:
        run_dir = self._init_run("run-01-brief-01")

        with self.assertRaises(KeyboardInterrupt):
            self._execute(run_dir, backend=InterruptingAuthorBackend("approve"))

        status_after_interrupt = read_json(run_dir / "status.json")
        self.assertEqual(
            self._actions(run_dir),
            ["run_created", "run_started", "safety_gate_completed"],
        )
        self.assertEqual(status_after_interrupt["status"], "running")
        self.assertEqual(status_after_interrupt["stage"], "author_draft")
        self.assertFalse((run_dir / "author" / "drafts" / "iteration-01.md").exists())
        self._assert_valid(run_dir)

        _, result = self._execute(run_dir, "approve")

        self.assertEqual(result["status"], "approved")
        self.assertIn("run_resumed", self._actions(run_dir))
        self.assertTrue((run_dir / "author" / "drafts" / "iteration-01.md").is_file())
        self._assert_valid(run_dir)

    def test_second_brief_reproduces_the_same_path(self) -> None:
        first_run = self._init_run("run-01-brief-01", "brief-01")
        second_run = self._init_run("run-02-brief-02", "brief-02")

        _, first_result = self._execute(first_run, "approve")
        _, second_result = self._execute(second_run, "approve")

        self.assertEqual(first_result["status"], "approved")
        self.assertEqual(second_result["status"], "approved")
        self.assertEqual(self._actions(first_run), self._actions(second_run))
        self.assertEqual(
            read_json(first_run / "manifest.json")["brief"]["version"],
            "1.0",
        )
        self.assertEqual(
            read_json(second_run / "manifest.json")["brief"]["version"],
            "1.1",
        )
        self.assertNotEqual(
            (first_run / "author" / "drafts" / "iteration-01.md").read_text(encoding="utf-8"),
            (second_run / "author" / "drafts" / "iteration-01.md").read_text(encoding="utf-8"),
        )
        self._assert_valid(first_run)
        self._assert_valid(second_run)

    def test_validator_detects_tampering(self) -> None:
        base_run = self._init_run("run-01-brief-01")
        self._execute(base_run, "approve")
        self._assert_valid(base_run)

        def tamper_final(run_dir: Path) -> None:
            path = run_dir / "final" / "approved-draft.md"
            path.write_text(path.read_text(encoding="utf-8") + "\nTAMPER\n", encoding="utf-8")

        def tamper_audit(run_dir: Path) -> None:
            path = run_dir / "audit" / "run.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            event = json.loads(lines[0])
            event["reason"] = "tampered"
            lines[0] = json.dumps(
                event,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        def remove_approval(run_dir: Path) -> None:
            (run_dir / "final" / "approval.json").unlink()

        def tamper_input(run_dir: Path) -> None:
            path = run_dir / "inputs" / "brief.md"
            path.write_text(path.read_text(encoding="utf-8") + "\nTAMPER\n", encoding="utf-8")

        cases = [
            ("final-draft", tamper_final, "approved_draft"),
            ("audit", tamper_audit, "event_hash"),
            ("approval-missing", remove_approval, "approved"),
            ("input-hash", tamper_input, "Хеш входа"),
        ]
        for name, mutate, expected_fragment in cases:
            with self.subTest(case=name):
                copy_dir = self.workdir / f"tampered-{name}"
                shutil.copytree(base_run, copy_dir)
                mutate(copy_dir)
                errors = validate_run(copy_dir)
                self.assertTrue(errors, name)
                self.assertTrue(
                    any(expected_fragment in error for error in errors),
                    f"{name}: {errors}",
                )

    def test_cli_run_and_validation_exit_code(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = cli_main(
                [
                    "run",
                    "--project-root",
                    str(self.project),
                    "--runs-dir",
                    str(self.runs_dir),
                    "--brief-id",
                    "brief-01",
                    "--run-id",
                    "run-cli-01",
                    "--scenario",
                    "approve",
                ]
            )

        self.assertEqual(code, 0, output.getvalue())
        self.assertIn("Проверка артефактов: OK", output.getvalue())
        self.assertEqual(
            read_json(self.runs_dir / "run-cli-01" / "status.json")["status"],
            "approved",
        )


if __name__ == "__main__":
    unittest.main()
