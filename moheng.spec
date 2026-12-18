# -*- mode: python ; coding: utf-8 -*-
"""Windowed 墨衡.app. Bundle id: local.moheng.app."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

root = Path(SPECPATH)

datas = []
binaries = []
hidden = [
    "objc",
    "Quartz",
    "Cocoa",
    "Foundation",
    "AppKit",
    "CoreFoundation",
]
for package in ("PySide6", "shiboken6", "pikepdf", "psd_tools", "PIL"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hidden += pkg_hidden
hidden += collect_submodules("moheng")

a = Analysis(
    [str(root / "src" / "moheng" / "__main__.py")],
    pathex=[str(root / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="墨衡",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="墨衡",
)
app = BUNDLE(
    coll,
    name="墨衡.app",
    icon=None,
    bundle_identifier="local.moheng.app",
    version="0.3.0",
    info_plist={
        "CFBundleName": "墨衡",
        "CFBundleDisplayName": "墨衡",
        "CFBundleIdentifier": "local.moheng.app",
        "CFBundleShortVersionString": "0.3.0",
        "CFBundleVersion": "0.3.0",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "11.0",
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeName": "PDF",
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
                "LSItemContentTypes": ["com.adobe.pdf"],
            },
            {
                "CFBundleTypeName": "TIFF",
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
                "LSItemContentTypes": ["public.tiff"],
            },
            {
                "CFBundleTypeName": "PSD",
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
                "LSItemContentTypes": ["com.adobe.photoshop-image"],
            },
            {
                "CFBundleTypeName": "JPEG",
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
                "LSItemContentTypes": ["public.jpeg"],
            },
            {
                "CFBundleTypeName": "PNG",
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
                "LSItemContentTypes": ["public.png"],
            },
        ],
    },
)
