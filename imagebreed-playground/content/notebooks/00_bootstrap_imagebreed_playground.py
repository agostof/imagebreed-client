"""Bootstrap helper for ImageBreed Playground notebooks.

Run this once per new notebook session to:
1) add vendored package path,
2) optionally pre-install runtime bundle packages,
3) optionally run a custom user prestart hook.
"""

from __future__ import annotations

import asyncio
import importlib
from importlib import metadata
import sys
from pathlib import Path
from typing import Iterable

# The build writes the distribution name beside this notebook.
_distribution_file = Path("imagebreed-distribution.generated.txt")
DISTRIBUTION = (
    _distribution_file.read_text(encoding="utf-8").strip()
    if _distribution_file.is_file()
    else "imagebreed"
)
DEFAULT_RUNTIME_PACKAGES = (
    "numpy",
    "requests",
    "rasterio",
    "shapely",
    "pandas",
    "pillow",
    "matplotlib",
    "opencv-python",
    DISTRIBUTION,
    "ipywidgets",
    "anywidget",
    "plotly",
)


def add_vendor_path() -> Path:
    vendor_root = Path.cwd().parent / "vendor"
    if str(vendor_root) not in sys.path:
        sys.path.append(str(vendor_root))
    return vendor_root


async def _install_if_missing(package: str) -> None:
    module_name = {"pillow": "PIL", "opencv-python": "cv2"}.get(
        package, package.replace("-", "_")
    )
    try:
        if package == DISTRIBUTION:
            metadata.version(DISTRIBUTION)
        else:
            importlib.import_module(module_name)
        print(f"[bootstrap] already available: {package}")
        return
    except Exception:
        pass

    import piplite

    print(f"[bootstrap] installing: {package}")
    await piplite.install(package)


async def preinstall_runtime_packages(packages: Iterable[str] = DEFAULT_RUNTIME_PACKAGES) -> None:
    for package in packages:
        await _install_if_missing(package)


async def run_prestart(packages: Iterable[str] = DEFAULT_RUNTIME_PACKAGES) -> None:
    await preinstall_runtime_packages(packages=packages)

    try:
        hook = importlib.import_module("runtime_prestart_hook")
    except ModuleNotFoundError:
        print("[bootstrap] no runtime_prestart_hook.py found (optional).")
        return

    entrypoint = getattr(hook, "run", None)
    if entrypoint is None:
        print("[bootstrap] runtime_prestart_hook.py found but has no run() function.")
        return

    result = entrypoint()
    if asyncio.iscoroutine(result):
        await result
    print("[bootstrap] custom runtime_prestart_hook.py completed.")


vendor_root = add_vendor_path()
print(f"Added vendor path: {vendor_root}")
print("Run: await run_prestart()")
print("This will pre-install runtime packages and then run optional runtime_prestart_hook.py.")
