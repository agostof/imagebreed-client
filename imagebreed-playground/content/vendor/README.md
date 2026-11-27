# Generated vendor assets

`imagebreed-playground/content/vendor/imagebreed` is intentionally **not committed**.

Populate it with:

```bash
python scripts/build_imagebreed_playground.py --skip-build
```

Use `--vendor-mode symlink` to link to the repo package for local development,
or `--vendor-mode copy` (default) for distributable builds.
