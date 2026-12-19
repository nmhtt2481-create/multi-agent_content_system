# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

root = Path(SPECPATH).parent

datas = [
    (str(root / "config"), "config"),
    (str(root / "web"), "web"),
    (str(root / "templates"), "templates"),
    (str(root / "schemas"), "schemas"),
    (str(root / "briefs"), "briefs"),
    (str(root / "README.md"), "."),
    (str(root / "LICENSE"), "."),
]

a = Analysis(
    [str(root / "scripts" / "desktop_launcher.py")],
    pathex=[str(root / "scripts")],
    binaries=[],
    datas=datas,
    hiddenimports=["run_pipeline", "web_app"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="ContentPipeline",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
