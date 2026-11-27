# imagebreed-playground

`imagebreed-playground` is a JupyterLite distribution intended for browser-first analysis startup
from ImageBreed template notebooks.

## What this build includes

- Latest compatible JupyterLite core + Pyodide kernel (pinned in `requirements.txt`).
- `jupyterlab-open-url-parameter` extension for URL-driven notebook opening.
- Starter templates maintained in `content/notebooks/`:
  - `Analysis_CEPD_Template.py`
  - `Mask_Transfer_Template.py`
- Generated vendored `imagebreed` package under `content/vendor/imagebreed` (not committed; produced by build script).

## Refresh/build workflow

From repository root:

```bash
python scripts/build_imagebreed_playground.py --skip-build --vendor-mode copy
python -m pip install -r imagebreed-playground/requirements.txt
python scripts/build_imagebreed_playground.py
```

Why ordering matters:

- `scripts/build_imagebreed_playground.py --skip-build` regenerates `imagebreed-playground/requirements.txt`.
- Build dependencies must be installed **after** that regeneration so JupyterLite packaging can discover required plugins/extensions.
- In particular, baseline build deps include `jupyter_server`, `ipywidgets`, `anywidget`, and `plotly`, which are needed during build-time extension resolution.

Optional flags:

- `--patch-threadpool`: patch vendored `imagebreed/analysis.py` to warn and force
  `max_workers=1` in Pyodide runtimes.
- `--with-r-kernel`: build with the xeus R kernel using `requirements-r-kernel.txt`
  and `config/environment-r.yml` (output: `dist-r/`). Local builds require `micromamba` on `PATH`.
- `--skip-build`: refresh copied assets/requirements only.
- `--vendor-mode {copy,symlink}`: choose whether vendored package is copied (default) or symlinked to `../imagebreed` for local development.

## Build-time dependencies vs runtime package availability

- Build-time dependencies are Python packages installed in the build environment from `imagebreed-playground/requirements.txt` (or `requirements-r-kernel.txt`).
- Runtime package availability in the browser is controlled separately by JupyterLite config (for example `PipliteAddon.piplite_urls` in `jupyter-lite.json`) and does **not** automatically mirror all build-time packages.
- Current default runtime wheel exposure remains explicit and minimal; do not assume a package is browser-installable unless it is configured for runtime distribution.

## Building a Pyodide runtime bundle

The default bundle builds the local distribution named in the checkout’s `pyproject.toml` and pure-Python packages listed in `imagebreed-playground/pyodide-bundle-packages.txt`. JupyterLite indexes these wheels for `piplite.install()` and the notebook bootstrap. Compiled packages such as NumPy, Rasterio, and OpenCV come from Pyodide’s package distribution. This mode still requires access to the Pyodide CDN.

### Generate a bundle in Docker

```bash
scripts/build-pyodide-runtime-container.sh --output-dir /tmp/imagebreed-pyodide-runtime
```

### Generate a bundle on the host

Run the bundler from the repository root with a Python environment that has `pip` installed.

```bash
python scripts/build_pyodide_runtime_bundle.py \
  --output-dir /tmp/imagebreed-pyodide-runtime/pypi-runtime \
  --json-output /tmp/imagebreed-pyodide-runtime/piplite-runtime-urls.generated.json
```

Custom requirements can be passed with `--requirements` to the Python or Docker bundler, or with `--runtime-requirements` to the unified build wrapper.

### Build-time prestart integration (`run_prestart`)

This project now includes `LiteBuildConfig.run_prestart` in Lite config, pointing to `imagebreed-playground/scripts/prestart.generated.js`.
The builder generates it from `scripts/prestart.js`, `pyodide-runtime-packages.txt`, and the project distribution name.

That prestart script runs in the app startup flow and attempts `piplite.install(...)` for each listed package.
Failures are logged as warnings and do not abort app load.

### Session prestart template (optional)

`content/notebooks/00_bootstrap_imagebreed_playground.py` now provides:

- `await run_prestart()` to pre-install the local distribution and its runtime dependencies, plus `ipywidgets`, `anywidget`, and `plotly`, if missing.
- Optional custom hook execution from `content/notebooks/runtime_prestart_hook.py` via `run()`.

Both distributions expose the same `import imagebreed` API.

You can customize `runtime_prestart_hook.py` as a template for extra per-session setup that should run after package preinstall.

## Serving

Local build and serving scripts look for Python 3.11 or newer as `python` or `python3`. If neither is available, they use `uv` to find or install Python. Docker builds use the Python supplied by the builder image.

Local dev serve after build:

```bash
python -m http.server --directory imagebreed-playground/dist 8000
```

Then open `http://localhost:8000/lab`.

For server deployment, publish the static `imagebreed-playground/dist/` directory.


For a static requirements file, use `requirements-r-kernel.txt` for R-enabled dependency sets.


## Build + deploy

For operator-focused build/deployment instructions, see [`DEPLOYMENT.md`](./DEPLOYMENT.md).

### Unified build wrapper (optional runtime bundle integration)

Use this wrapper when you want a single command that can either:

- run the standard Lite build, or
- generate a runtime bundle first and then build Lite with those runtime wheels exposed.

Standard build mode (default behavior):

```bash
scripts/build_imagebreed_playground_with_runtime.sh
```

Custom runtime bundle + Lite build:

```bash
scripts/build_imagebreed_playground_with_runtime.sh \
  --with-runtime-bundle \
  --runtime-output-dir /tmp/imagebreed-pyodide-runtime
```

For diagnostic builds, `--allow-nonpure` permits host-native wheels. Browser Pyodide cannot install those wheels.

```bash
scripts/build_imagebreed_playground_with_runtime.sh \
  --with-runtime-bundle \
  --allow-nonpure
```

Notes:

- Runtime bundle integration currently supports default and `--with-r-kernel` builds.
- `--with-xeus-python` is not yet supported with `--with-runtime-bundle`.
- The wrapper prints step banners and pauses between major phases (default `3` seconds).
- Pause length can be adjusted with `--step-sleep-seconds <n>` or env var `STEP_SLEEP_SECONDS`.
- Local site builds require Node.js 14 or newer, npm, and `micromamba` on `PATH`. The runtime wrapper falls back to the Docker site build when it cannot run one of these tools.
- If `--with-runtime-bundle` is used and `--output-dir` is not explicitly provided, the wrapper defaults artifact output to `--runtime-output-dir`.

Preferred artifact build command:

```bash
scripts/build_imagebreed_playground_artifacts.sh
```

Default behavior creates an isolated temporary Python virtual environment for the build,
to avoid modifying your currently active Python environment.

Use current environment instead:

```bash
scripts/build_imagebreed_playground_artifacts.sh --no-venv
```

Use a persistent virtual environment path:

```bash
scripts/build_imagebreed_playground_artifacts.sh --venv-path .venv/imagebreed-playground-build
```

R-kernel variant:

```bash
scripts/build_imagebreed_playground_artifacts.sh --with-r-kernel
```

Write outputs outside `imagebreed-playground/` (dist + artifacts archive):

```bash
scripts/build_imagebreed_playground_artifacts.sh --output-dir /tmp/imagebreed-playground-build
```

Containerized isolated build (source mounted read-only, build happens in container temp copy):

```bash
scripts/build-jupyterlite-container.sh --output-dir /tmp/imagebreed-playground-build
```

Serve a chosen build destination:

```bash
scripts/serve_imagebreed_playground_build.sh --build-dir /tmp/imagebreed-playground-build
```

Serve over HTTPS with custom certificate and key:

```bash
scripts/serve_imagebreed_playground_build.sh \
  --build-dir /tmp/imagebreed-playground-build \
  --ssl-certfile /path/to/tls.crt \
  --ssl-keyfile /path/to/tls.key
```

## Clean up local build files

After builds finish, preview the cleanup, then run it without `--dry-run`.

```bash
scripts/clean_imagebreed_playground_build.sh --dry-run
scripts/clean_imagebreed_playground_build.sh
```

Add `--venv-path .venv/imagebreed-playground-build` to remove a reusable build environment created with that path. The artifact wrapper removes its default temporary virtual environment when it exits. Cleanup keeps built sites, deployment archives, runtime bundle outputs, and shared package-manager caches.
