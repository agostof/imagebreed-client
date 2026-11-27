# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: python3
#     language: python
#     name: python3
# ---

# %%
"""Template notebook for CEPD analysis using imagebreed package APIs.

This template intentionally keeps orchestration lightweight and delegates
analysis logic to `imagebreed.analysis.analyze_field_from_server`.

`Analysis_CEPD.py` remains unchanged as the historical reference notebook.
"""

# %%
from __future__ import annotations

from typing import Mapping

import pandas as pd

from imagebreed.analysis import analyze_field_from_server
from imagebreed.api import load_geojson_polygons
from imagebreed.legacy_compat import ensure_projected_geometry_from_pixelpoints


# %%
def run_cepd_analysis(
    *,
    server: str,
    port: int,
    locator: str,
    date: str,
    geojson_path: str,
    nodes_all_areas: Mapping[str, list[str]],
    ndvi_thr: float | None = None,
    precalculated_area_masks: Mapping[str, tuple] | None = None,
) -> pd.DataFrame:
    """Run CEPD node-level analysis for one date and return a summary dataframe."""
    polygons = load_geojson_polygons(geojson_path)
    gj_proj = ensure_projected_geometry_from_pixelpoints(polygons, inplace=False, verbose=True)

    return analyze_field_from_server(
        server=server,
        port=port,
        locator=locator,
        date=date,
        nodes_all_areas=nodes_all_areas,
        gj_proj=gj_proj,
        ndvi_thr=ndvi_thr,
        precalculated_area_masks=precalculated_area_masks,
    )


# %%
# Example usage:
# nodes_all_areas = {
#     "Area 1": ["1@1", "1@2"],
#     "Area 2": ["2@1", "2@2"],
# }
#
# df = run_cepd_analysis(
#     server="128.84.17.75",
#     port=9001,
#     locator="9AB9AC",
#     date="20250729",
#     geojson_path="metadata/ortho_polygons_20250702-CEPD-MSI_9AB9AC.fixed.annotated.geojson",
#     nodes_all_areas=nodes_all_areas,
#     ndvi_thr=0.2,
# )
#
# df.head()
