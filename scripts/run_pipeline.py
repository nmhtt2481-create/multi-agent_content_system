"""CLI оркестратора: заглушки и реальный API выбранного провайдера."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from deepseek_backend import DeepSeekAgentBackend
from orchestrator import (
    Orchestrator,
    OrchestratorError,
    initialize_run,
    next_run_id,
)
from pipeline_common import PipelineCommonError, read_yaml
from stub_agents import SCENARIOS, StubAgentBackend
from validate_artifacts import validate_run


def _common_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Корень проекта (по умолчанию — каталог выше scripts).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Каталог запусков (по умолчанию <project-root>/runs).",
    )
    parser.add_argument(
        "--agent-backend",
        choices=("stub", "api"),
        default=None,
        help=(
            "Бэкенд агентов: stub (без ИИ) или api (DeepSeek с ключом из "
            "DEEPSEEK_API_KEY либо OpenAI-совместимый провайдер с ключом из "
            "OPENAI_COMPATIBLE_API_KEY)."
        ),
    )
    return parser


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Файловый контентный конвейер с ролями автора и проверяющего.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        parents=[_common_parser()],
        help="Создать запуск и пройти его (по умолчанию — на заглушках).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_parser.add_argument("--brief-id", required=True, help="Идентификатор брифа.")
    run_parser.add_argument("--run-id", default=None, help="Явный идентификатор запуска.")
    run_parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="approve",
        help="Сценарий детерминированной заглушки; для --agent-backend api не используется.",
    )

    resume_parser = subparsers.add_parser(
        "resume",
        parents=[_common_parser()],
        help="Продолжить незавершённый запуск.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    resume_parser.add_argument("--run-id", required=True, help="Идентификатор запуска.")
    resume_parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default=None,
        help="Сценарий заглушки; для stub по умолчанию берётся из execution-metadata.",
    )
    return parser


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    default_project_root = Path(
        os.environ.get(
            "CONTENT_PIPELINE_HOME",
            str(Path(__file__).resolve().parent.parent),
        )
    )
    project_root = (args.project_root or default_project_root).resolve()
    runs_dir = args.runs_dir if args.runs_dir is not None else project_root / "runs"
    runs_dir = Path(runs_dir).resolve()
    return project_root, runs_dir


def _backend_from_metadata(run_dir: Path) -> tuple[str | None, str | None]:
    try:
        metadata = json.loads(
            (run_dir / "system" / "execution-metadata.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None, None
    backend = metadata.get("agent_backend")
    if isinstance(backend, str):
        if backend.startswith("stub:"):
            scenario = backend.split(":", 1)[1]
            return "stub", scenario if scenario in SCENARIOS else None
        if backend == "api" or backend.startswith("api:"):
            return "api", None
    return None, None


def _build_backend(name: str, scenario: str | None, run_dir: Path | None = None):
    if name == "stub":
        return StubAgentBackend(scenario or "approve")
    if name == "api":
        timeout = 180.0
        if run_dir is not None:
            try:
                limits = read_yaml(run_dir / "inputs" / "limits.yaml")
                value = limits["model_calls"]["timeout_seconds"]
                if isinstance(value, (int, float)) and value > 0:
                    timeout = float(value)
            except (PipelineCommonError, KeyError, TypeError):
                pass
        return DeepSeekAgentBackend(timeout=timeout)
    raise OrchestratorError(f"Неизвестный бэкенд агентов: {name}")


def _print_backend(name: str, scenario: str | None, run_dir: Path) -> None:
    if name == "stub":
        print(
            f"Бэкенд: stub (сценарий {scenario or 'approve'}); "
            "вызовы ИИ не выполняются."
        )
        return
    print("Бэкенд: api (выбранный провайдер); выполняются реальные вызовы ИИ.")
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        author = manifest["models"]["author"]
        verifier = manifest["models"]["verifier"]
        print(
            "Модели: "
            f"автор {author['provider']}/{author['model']}, "
            f"проверяющий {verifier['provider']}/{verifier['model']}."
        )
    except (OSError, ValueError, KeyError, TypeError):
        pass


def _print_result(run_dir: Path, result: dict[str, object], *, check_artifacts: bool) -> int:
    print(f"Запуск: {run_dir}")
    print(f"Статус: {result.get('status')}")
    if result.get("reason_code"):
        print(f"Причина: {result.get('reason_code')} — {result.get('reason_text')}")
    if result.get("status") == "approved":
        print(f"Итог: {run_dir / 'final' / 'approved-draft.md'}")
    if not check_artifacts:
        return 1

    errors = validate_run(run_dir)
    if errors:
        print("Проверка артефактов не пройдена:")
        for error in errors:
            print(f"- {error}")
        return 2
    print("Проверка артефактов: OK")
    return 0 if result.get("status") == "approved" else 1


def _run_command(args: argparse.Namespace, project_root: Path, runs_dir: Path) -> int:
    backend_name = args.agent_backend or "stub"
    scenario = args.scenario if backend_name == "stub" else None
    run_id = args.run_id or next_run_id(runs_dir, args.brief_id)
    run_dir = initialize_run(project_root, runs_dir, args.brief_id, run_id=run_id)
    print(f"Создан запуск: {run_dir}")
    _print_backend(backend_name, scenario, run_dir)
    try:
        backend = _build_backend(backend_name, scenario, run_dir)
        orchestrator = Orchestrator(run_dir, backend)
        result = orchestrator.execute()
    except KeyboardInterrupt:
        print(f"Прервано. Продолжение: {run_id}")
        return 130
    except OrchestratorError as exc:
        print(f"Ошибка оркестратора: {exc}", file=sys.stderr)
        print(f"Запуск сохранён для диагностики: {run_dir}")
        return 2
    return _print_result(run_dir, dict(result), check_artifacts=True)


def _resume_command(args: argparse.Namespace, runs_dir: Path) -> int:
    run_dir = runs_dir / args.run_id
    if not run_dir.is_dir():
        print(f"Запуск не найден: {run_dir}", file=sys.stderr)
        return 2
    stored_backend, stored_scenario = _backend_from_metadata(run_dir)
    backend_name = args.agent_backend or stored_backend or "stub"
    if backend_name == "stub":
        scenario = (
            args.scenario
            or (stored_scenario if stored_backend == "stub" else None)
            or "approve"
        )
    else:
        scenario = None
    print(f"Продолжение запуска: {run_dir}")
    _print_backend(backend_name, scenario, run_dir)
    try:
        backend = _build_backend(backend_name, scenario, run_dir)
        orchestrator = Orchestrator(run_dir, backend)
        result = orchestrator.execute()
    except KeyboardInterrupt:
        print(f"Прервано. Повторите: resume --run-id {args.run_id}")
        return 130
    except OrchestratorError as exc:
        print(f"Ошибка оркестратора: {exc}", file=sys.stderr)
        return 2
    return _print_result(run_dir, dict(result), check_artifacts=True)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    project_root, runs_dir = _resolve_paths(args)
    try:
        if args.command == "run":
            return _run_command(args, project_root, runs_dir)
        return _resume_command(args, runs_dir)
    except OrchestratorError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
