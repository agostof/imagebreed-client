async function prestart(app) {
  console.log('[imagebreed-playground prestart] Installing runtime packages...');
  const piplite = app?.serviceManager?.piplite;
  if (!piplite) {
    console.warn('[imagebreed-playground prestart] Piplite service unavailable; skipping.');
    return;
  }

  const packages = /* runtime packages */ [];
  for (const pkg of packages) {
    try {
      await piplite.install(pkg);
      console.log(`[imagebreed-playground prestart] Installed: ${pkg}`);
    } catch (err) {
      console.warn(`[imagebreed-playground prestart] Failed to install ${pkg}`, err);
    }
  }
}
