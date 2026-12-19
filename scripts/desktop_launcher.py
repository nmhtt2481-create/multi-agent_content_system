"""Единая точка входа для PyInstaller и запуска из исходников.

В упакованном виде сначала копирует стартовые данные из распакованного
PyInstaller-бандла в пользовательскую папку и запускает либо веб-сервис, либо
дочерний CLI-процесс конвейера.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

SEED_DIRS = ("config", "web", "templates", "schemas", "briefs")
SEED_FILES = ("README.md", "LICENSE")


def _resource_root() -> Path | None:
    if not getattr(sys, "frozen", False):
        return None
    base = getattr(sys, "_MEIPASS", None)
    return Path(base) if base else None


def _data_home() -> Path:
    override = os.environ.get("CONTENT_PIPELINE_HOME")
    if override:
        return Path(override).expanduser().resolve()
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(
        Path.home()
    )
    return (Path(base) / "ContentPipeline").resolve()


def _seed_data(resource_root: Path, home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    for name in SEED_DIRS:
        source = resource_root / name
        if not source.is_dir():
            continue
        target = home / name
        target.mkdir(parents=True, exist_ok=True)
        for item in source.rglob("*"):
            if not item.is_file():
                continue
            destination = target / item.relative_to(source)
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
    for name in SEED_FILES:
        source = resource_root / name
        destination = home / name
        if source.is_file() and not destination.exists():
            shutil.copy2(source, destination)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    resource_root = _resource_root()
    if resource_root is not None:
        home = _data_home()
        _seed_data(resource_root, home)
        os.environ["CONTENT_PIPELINE_HOME"] = str(home)
        if not args or args[0] != "--pipeline":
            print(f"Папка данных: {home}", flush=True)
    if args and args[0] == "--pipeline":
        from run_pipeline import main as pipeline_main

        return pipeline_main(args[1:])
    from web_app import main as web_main

    return web_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
