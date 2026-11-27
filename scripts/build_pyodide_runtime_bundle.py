#!/usr/bin/env python3
"""Build a local wheel bundle for Pyodide/Piplite runtime packages.

This script downloads wheel files for a requested package list and writes a JSON
fragment that can be copied into JupyterLite's `PipliteAddon.piplite_urls`.

Important:
  - Pyodide can only import packages that are pure-Python wheels, or wheels
    compiled specifically for Pyodide/WebAssembly.
  - Standard Linux/macOS/Windows binary wheels (manylinux, win_amd64, etc.) are
    not importable in-browser.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from build_imagebreed_playground import PROJECT_PLACEHOLDER, ROOT, project_distribution_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requirements",
        default="imagebreed-playground/pyodide-bundle-packages.txt",
        help="Requirements file listing runtime packages to bundle.",
    )
    parser.add_argument(
        "--output-dir",
        default="imagebreed-playground/content/pypi-runtime",
        help="Directory to place downloaded wheel artifacts.",
    )
    parser.add_argument(
        "--piplite-prefix",
        default="./content/pypi-runtime",
        help="Prefix used when generating piplite_urls entries.",
    )
    parser.add_argument(
        "--json-output",
        default="imagebreed-playground/config/piplite-runtime-urls.generated.json",
        help="Where to write generated JSON fragment with piplite_urls.",
    )
    parser.add_argument(
        "--allow-nonpure",
        action="store_true",
        help="Allow non-pure wheels (generally incompatible with Pyodide).",
    )
    parser.add_argument(
        "--exclude-package",
        action="append",
        default=[],
        help="Package name to exclude from pip download (use with --local-wheel).",
    )
    parser.add_argument(
        "--local-wheel",
        action="append",
        default=[],
        help="Path to a prebuilt local wheel to include in output bundle.",
    )
    return parser.parse_args()


def is_pure_python_wheel(filename: str) -> bool:
    # Wheel file names are {dist}-{version}(-{build})?-{py tag}-{abi tag}-{plat tag}.whl
    # For broad Pyodide compatibility with piplite, pure wheels are typically
    # `py3-none-any` (or similar pure tags).
    return filename.endswith("-none-any.whl")


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def prepare_requirements(
    requirements: Path, filtered: Path, distribution: str, excludes: list[str]
) -> bool:
    excluded = {normalize_name(name) for name in excludes}
    include_project = False
    lines = []
    for raw in requirements.read_text(encoding="utf-8").splitlines():
        line = raw.replace(PROJECT_PLACEHOLDER, distribution)
        match = re.match(r"^\s*([A-Za-z0-9_.-]+)", line)
        if match:
            name = normalize_name(match[1])
            if name in excluded:
                continue
            if name == normalize_name(distribution):
                include_project = True
                continue
        lines.append(line)
    filtered.write_text("\n".join(lines) + os.linesep, encoding="utf-8")
    return include_project


def main() -> int:
    args = parse_args()
    requirements = Path(args.requirements)
    output_dir = Path(args.output_dir)
    json_output = Path(args.json_output)

    if not requirements.exists():
        raise FileNotFoundError(f"Requirements file not found: {requirements}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    platform_args = [] if args.allow_nonpure else ["--platform", "any"]
    distribution = project_distribution_name()
    with tempfile.TemporaryDirectory(prefix="pyodide-runtime-") as scratch:
        filtered_requirements = Path(scratch) / "requirements.txt"
        local_wheels = list(args.local_wheel)
        excludes = [
            *args.exclude_package,
            *(Path(wheel).name.split("-", 1)[0] for wheel in local_wheels),
        ]
        if prepare_requirements(requirements, filtered_requirements, distribution, excludes):
            run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", scratch, str(ROOT)])
            (wheel,) = Path(scratch).glob("*.whl")
            shutil.copy2(wheel, output_dir / wheel.name)
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--requirement",
                str(filtered_requirements),
                "--dest",
                str(output_dir),
                "--only-binary=:all:",
                *platform_args,
            ]
        )
    for wheel_path in local_wheels:
        src = Path(wheel_path)
        if not src.exists():
            raise FileNotFoundError(f"Local wheel not found: {src}")
        shutil.copy2(src, output_dir / src.name)

    wheels = sorted(p for p in output_dir.iterdir() if p.suffix == ".whl")
    if not wheels:
        raise RuntimeError("No wheels were downloaded. Check package names/versions.")

    nonpure = [wheel.name for wheel in wheels if not is_pure_python_wheel(wheel.name)]
    if nonpure and not args.allow_nonpure:
        formatted = "\n".join(f"  - {name}" for name in nonpure)
        raise RuntimeError(
            "Found non-pure wheels (likely not importable by Pyodide):\n"
            f"{formatted}\n"
            "Re-run with --allow-nonpure to keep artifacts for manual triage."
        )

    piplite_urls = [f"{args.piplite_prefix}/{wheel.name}" for wheel in wheels]
    payload = {
        "PipliteAddon": {
            "piplite_urls": piplite_urls,
        }
    }

    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(payload, indent=2) + os.linesep, encoding="utf-8")

    print(f"Wrote {len(wheels)} wheel(s) to: {output_dir}")
    print(f"Wrote piplite JSON fragment: {json_output}")
    if nonpure:
        print("WARNING: non-pure wheels were kept (--allow-nonpure):")
        for name in nonpure:
            print(f"  - {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
