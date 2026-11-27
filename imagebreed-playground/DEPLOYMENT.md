# imagebreed-playground build and deployment guide

## 1) Build deployable artifacts

From repository root:

```bash
scripts/build_imagebreed_playground_artifacts.sh
```

What this does:

1. Installs JupyterLite build dependencies from `imagebreed-playground/requirements.txt`.
2. Generates vendored package payload at `imagebreed-playground/content/vendor/imagebreed` in **copy** mode.
3. Applies optional Pyodide threadpool mitigation to generated vendor code (`--patch-threadpool`).
4. Runs `jupyter lite build` and outputs static site to `imagebreed-playground/dist`.
5. Packs a deployment archive at `imagebreed-playground/artifacts/imagebreed-playground-<timestamp>.tar.gz`.

## 2) Optional R-kernel build

```bash
scripts/build_imagebreed_playground_artifacts.sh --with-r-kernel
```

This uses:

- `imagebreed-playground/requirements-r-kernel.txt`
- `imagebreed-playground/config/environment-r.yml` to install the WebAssembly R kernel with `micromamba`
- output directory `imagebreed-playground/dist-r`

## 3) Useful build flags

- `--skip-build`: refresh notebooks/vendor/requirements without running `jupyter lite build`.
- `--no-install`: skip dependency installation.

Example:

```bash
scripts/build_imagebreed_playground_artifacts.sh --no-install --skip-build
```

## 4) Deploy static site

Upload/extract contents of the build output directory (`dist/` or `dist-r/`) to any static web host.

Examples:

- NGINX/Apache static root
- S3 + CloudFront
- Netlify/Vercel static site
- internal artifact/static file server

Set the site root to the directory contents and use `/lab` as the primary entry route.

## 5) Local verification before deployment

```bash
python -m http.server --directory imagebreed-playground/dist 8000
```

Then open:

- `http://localhost:8000/lab`

For R build output:

```bash
python -m http.server --directory imagebreed-playground/dist-r 8001
```

Then open:

- `http://localhost:8001/lab`
