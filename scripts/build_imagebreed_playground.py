#!/usr/bin/env python3
"""Build and refresh the imagebreed-playground JupyterLite distribution."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
PLAYGROUND_DIR = ROOT / "imagebreed-playground"
CONTENT_NOTEBOOKS = PLAYGROUND_DIR / "content" / "notebooks"
VENDOR_DIR = PLAYGROUND_DIR / "content" / "vendor" / "imagebreed"
PYODIDE_RUNTIME_PACKAGES = PLAYGROUND_DIR / "pyodide-runtime-packages.txt"
PRESTART_TEMPLATE = PLAYGROUND_DIR / "scripts" / "prestart.js"
PRESTART_SCRIPT = PRESTART_TEMPLATE.with_name("prestart.generated.js")
PROJECT_PLACEHOLDER = "{project}"


def project_distribution_name() -> str:
    with (ROOT / "pyproject.toml").open("rb") as config:
        return tomllib.load(config)["project"]["name"]


BASELINE_BUILD_DEPENDENCIES = {
    "jupyter_server": "2.17.0",
    "ipywidgets": "8.1.8",
    "anywidget": "0.10.0",
    "plotly": "6.7.0",
}

def pypi_latest(name: str, fallback: str) -> str:
    """Return the latest version from PyPI, or fallback on failure."""
    url = f"https://pypi.org/pypi/{name}/json"
    try:
        with urlopen(url, timeout=10) as response:  # nosec B310 (trusted PyPI JSON endpoint)
            data = json.load(response)
        version = data["info"]["version"]
        if isinstance(version, str) and version.strip():
            return version
    except Exception:
        pass
    return fallback


def sync_vendor_package(vendor_mode: str) -> None:
    src_pkg = ROOT / "imagebreed"
    if VENDOR_DIR.exists() or VENDOR_DIR.is_symlink():
        if VENDOR_DIR.is_symlink() or VENDOR_DIR.is_file():
            VENDOR_DIR.unlink()
        else:
            shutil.rmtree(VENDOR_DIR)
    VENDOR_DIR.parent.mkdir(parents=True, exist_ok=True)

    if vendor_mode == "symlink":
        VENDOR_DIR.symlink_to(src_pkg, target_is_directory=True)
        return

    shutil.copytree(src_pkg, VENDOR_DIR)


def write_prestart_files(distribution: str) -> None:
    packages = [
        line.strip().replace(PROJECT_PLACEHOLDER, distribution)
        for line in PYODIDE_RUNTIME_PACKAGES.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    template = PRESTART_TEMPLATE.read_text(encoding="utf-8")
    PRESTART_SCRIPT.write_text(template.replace("/* runtime packages */ []", json.dumps(packages)), encoding="utf-8")
    (CONTENT_NOTEBOOKS / "imagebreed-distribution.generated.txt").write_text(
        distribution + "\n", encoding="utf-8"
    )


def patch_threadpool_for_pyodide() -> None:
    """Patch vendored analysis.py to force single-thread behavior on Pyodide."""
    target = VENDOR_DIR / "analysis.py"
    text = target.read_text(encoding="utf-8")

    if "PYODIDE_THREADPOOL_WARNING" in text:
        return

    text = text.replace(
        "import logging\n",
        "import logging\nimport sys\n",
        1,
    )

    marker = "logger = logging.getLogger(__name__)\n\nBAND_NAMES = (\"red\", \"green\", \"blue\", \"nir\")\n"
    inject = (
        "logger = logging.getLogger(__name__)\n\n"
        "PYODIDE_THREADPOOL_WARNING = (\n"
        "    \"Pyodide/WebAssembly runtime detected; forcing process_all_areas to single-worker mode.\"\n"
        ")\n\n"
        "def _is_pyodide_runtime() -> bool:\n"
        "    return sys.platform == \"emscripten\"\n\n"
        "BAND_NAMES = (\"red\", \"green\", \"blue\", \"nir\")\n"
    )
    if marker in text:
        text = text.replace(marker, inject, 1)

    parallel_block = (
        "    # Parallel execution\n"
        "    results: Dict[str, AreaResult] = {}\n\n"
        "    with ThreadPoolExecutor(max_workers=max_workers) as executor:\n"
    )
    replacement = (
        "    # Parallel execution\n"
        "    results: Dict[str, AreaResult] = {}\n\n"
        "    if _is_pyodide_runtime() and max_workers != 1:\n"
        "        logger.warning(PYODIDE_THREADPOOL_WARNING)\n"
        "        max_workers = 1\n\n"
        "    with ThreadPoolExecutor(max_workers=max_workers) as executor:\n"
    )
    if parallel_block in text:
        text = text.replace(parallel_block, replacement, 1)
    else:
        raise RuntimeError("Could not locate expected ThreadPoolExecutor block in vendored analysis.py")

    target.write_text(text, encoding="utf-8")


def write_requirements_dynamic_version(with_xeus_python: bool) -> None:
    core = pypi_latest("jupyterlite-core", "0.7.4")
    pyodide_kernel = pypi_latest("jupyterlite-pyodide-kernel", "0.7.1")
    open_url = pypi_latest("jupyterlab-open-url-parameter", "0.3.0")
    terminal = pypi_latest("jupyterlite-terminal", "1.3.1")
    jupyter_server = pypi_latest("jupyter_server", BASELINE_BUILD_DEPENDENCIES["jupyter_server"])
    ipywidgets = pypi_latest("ipywidgets", BASELINE_BUILD_DEPENDENCIES["ipywidgets"])
    anywidget = pypi_latest("anywidget", BASELINE_BUILD_DEPENDENCIES["anywidget"])
    plotly = pypi_latest("plotly", BASELINE_BUILD_DEPENDENCIES["plotly"])
    # this has incompatibilities between terminal and pyodide kernels, so we conditionally include it in write_requirements()

    #  jupyterlite-core==0.7.3
    # jupyterlite-pyodide-kernel==0.7.1
    # jupyterlite-terminal==1.3.1
    # jupyterlab-open-url-parameter==0.3.0
    lines = [
        f"jupyterlite-core=={core}",
        f"jupyterlite-pyodide-kernel=={pyodide_kernel}",
        f"jupyterlab-open-url-parameter=={open_url}",
        f"jupyterlite-terminal=={terminal}",
        f"jupyter_server=={jupyter_server}",
        f"ipywidgets=={ipywidgets}",
        f"anywidget=={anywidget}",
        f"plotly=={plotly}",
    ]

    if with_xeus_python:
        xeus = pypi_latest("jupyterlite-xeus", "4.5.1")
        lines.append(f"jupyterlite-xeus=={xeus}")

    out = PLAYGROUND_DIR / "requirements.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

def write_requirements(with_xeus_python: bool, dynamic_version: bool = False) -> None:
    if dynamic_version:
        write_requirements_dynamic_version(with_xeus_python)
        return

    lines = [
        "jupyterlite-core==0.7.3",
        "jupyterlite-pyodide-kernel==0.7.1",
        "jupyterlab-open-url-parameter==0.3.0",
        "jupyterlite-terminal==1.3.1",
        f"jupyter_server=={BASELINE_BUILD_DEPENDENCIES['jupyter_server']}",
        f"ipywidgets=={BASELINE_BUILD_DEPENDENCIES['ipywidgets']}",
        f"anywidget=={BASELINE_BUILD_DEPENDENCIES['anywidget']}",
        f"plotly=={BASELINE_BUILD_DEPENDENCIES['plotly']}",
    ]

    if with_xeus_python:
        xeus = pypi_latest("jupyterlite-xeus", "4.5.1")
        lines.append(f"jupyterlite-xeus=={xeus}")

    out = PLAYGROUND_DIR / "requirements.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

def build_imagebreed_wheel(output_dir: Path) -> Path:
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(output_dir), str(ROOT)],
        check=True,
        cwd=ROOT,
    )
    (wheel,) = output_dir.glob("*.whl")
    return wheel


def write_xeus_python_environment() -> None:
    env_text = """\
name: xeus-python-env
channels:
  - https://repo.prefix.dev/emscripten-forge-4x
  - https://repo.prefix.dev/conda-forge
dependencies:
  - xeus-python
  - numpy
  - pandas
  - matplotlib
  - requests
  - pillow
"""
    (PLAYGROUND_DIR / "environment.yml").write_text(env_text, encoding="utf-8")

def build_site(
    skip_build: bool, with_r_kernel: bool, with_xeus_python: bool, runtime_wheels_dir: Path | None
) -> None:
    if skip_build:
        return

    config_path = PLAYGROUND_DIR / "jupyter-lite.json"
    output_path = PLAYGROUND_DIR / "dist"

    if with_r_kernel:
        config_path = PLAYGROUND_DIR / "config" / "jupyter-lite-r-kernel.json"
        output_path = PLAYGROUND_DIR / "dist-r"
    elif with_xeus_python:
        config_path = PLAYGROUND_DIR / "config" / "jupyter-lite-xeus-python.json"
        output_path = PLAYGROUND_DIR / "dist-xeus-python"
        write_xeus_python_environment()

    cmd = [
        sys.executable,
        "-m",
        "jupyter",
        "lite",
        "build",
        "--LiteBuildConfig.extra_ignore_lite_config=/dist-r/",
        "--lite-dir",
        str(PLAYGROUND_DIR),
        "--config",
        str(config_path),
    ]

    variant_config = json.loads(config_path.read_text(encoding="utf-8"))
    for content in variant_config.get("LiteBuildConfig", {}).get("contents", []):
        cmd.extend(["--contents", str(PLAYGROUND_DIR / content)])

    runtime_env = os.environ.copy()
    runtime_env["PATH"] = f"{Path(sys.executable).parent}:{runtime_env.get('PATH', '')}"

    # JupyterLite carries old wheels into its new index when reusing an output directory.
    with tempfile.TemporaryDirectory(prefix=".playground-build-", dir=PLAYGROUND_DIR) as temp_dir:
        if not with_xeus_python:
            wheel_dir = Path(temp_dir) / "wheel"
            wheel_dir.mkdir()
            wheel = build_imagebreed_wheel(wheel_dir)
            cmd.extend(["--piplite-wheels", str(wheel)])
            if runtime_wheels_dir is not None:
                distribution = wheel.name.split("-", 1)[0].lower()
                for bundled_wheel in sorted(runtime_wheels_dir.resolve(strict=True).glob("*.whl")):
                    if bundled_wheel.name.split("-", 1)[0].lower() != distribution:
                        cmd.extend(["--piplite-wheels", str(bundled_wheel)])

        staged_output = Path(temp_dir) / output_path.name
        subprocess.run(
            [*cmd, "--output-dir", str(staged_output)],
            check=True,
            cwd=temp_dir,
            env=runtime_env,
        )
        # The R build config lives under config/, where Lite only reads build options.
        if with_r_kernel:
            page_config_path = staged_output / "jupyter-lite.json"
            page_config = json.loads(page_config_path.read_text(encoding="utf-8"))
            page_config["jupyter-config-data"]["appName"] = variant_config["jupyter-config-data"]["appName"]
            page_config_path.write_text(json.dumps(page_config, indent=2) + "\n", encoding="utf-8")

        previous_output = Path(temp_dir) / "previous"
        if output_path.exists() or output_path.is_symlink():
            output_path.rename(previous_output)
        try:
            staged_output.rename(output_path)
        except OSError:
            if previous_output.exists() or previous_output.is_symlink():
                previous_output.rename(output_path)
            raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-r-kernel",
        action="store_true",
        help="Build the experimental R-kernel site using requirements-r-kernel.txt.",
    )
    parser.add_argument(
        "--patch-threadpool",
        action="store_true",
        help="Patch vendored imagebreed/analysis.py to warn + force max_workers=1 on Pyodide.",
    )
    parser.add_argument(
        "--vendor-mode",
        choices=("copy", "symlink"),
        default="copy",
        help="How to populate imagebreed-playground/content/vendor/imagebreed.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Only refresh files/manifests; do not invoke jupyter lite build.",
    )
    parser.add_argument(
        "--with-xeus-python",
        action="store_true",
        help="Build an alternate xeus-python distribution with prebundled packages.",
    )
    parser.add_argument("--runtime-wheels-dir", type=Path, help="Index wheels from this directory in the built site.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    sync_vendor_package(vendor_mode=args.vendor_mode)
    write_prestart_files(project_distribution_name())
    if args.patch_threadpool:
        patch_threadpool_for_pyodide()
    write_requirements(with_xeus_python=args.with_xeus_python)
    build_site(
        skip_build=args.skip_build,
        with_r_kernel=args.with_r_kernel,
        with_xeus_python=args.with_xeus_python,
        runtime_wheels_dir=args.runtime_wheels_dir,
    )

    print("imagebreed-playground refresh complete")
    print(f"  requirements: {PLAYGROUND_DIR / 'requirements.txt'}")
    print(f"  notebooks: {CONTENT_NOTEBOOKS}")
    print(f"  vendored package: {VENDOR_DIR} ({args.vendor_mode})")
    if args.patch_threadpool:
        print("  threadpool patch: enabled for vendored package")
    if args.with_r_kernel:
        print("  experimental R build requirements: requirements-r-kernel.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
