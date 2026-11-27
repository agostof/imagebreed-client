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
"""Template notebook for transferring masks between dates/locators."""

# %%
from __future__ import annotations

from pathlib import Path

from rasterio.warp import Resampling

from imagebreed.mask_transfer import (
    MaskTransferPipelineConfig,
    run_mask_transfer_pipeline,
    export_mask_as_geotiff,
    save_mask_overlay_png,
)

# %%
# User configuration
server = "128.84.17.75"
port = 9001
locator = "9AB9AC"
other_locator = "D7DF8F"
date = "20250702"
other_date = "20250827"
area_name = "Area 4"
geojson_path = "metadata/ortho_polygons_20250702-CEPD-MSI_9AB9AC.fixed.annotated.geojson"
other_geojson_path = "metadata/ortho_polygons_20250822-CEPD-RGB-mosaic-group1_9AB9AC-4AREAS.fixed_v2.annotated.geojson"
mask_png_path = f"output/masks/rgb_composite_CEPD_20250702_{area_name.replace(' ', '_')}.mask.png"
output_dir = Path("output/masks")
output_dir.mkdir(parents=True, exist_ok=True)

# %%
pipeline = MaskTransferPipelineConfig(
    server=server,
    port=port,
    locator=locator,
    other_locator=other_locator,
    date=date,
    other_date=other_date,
    area_name=area_name,
    geojson_path=geojson_path,
    other_geojson_path=other_geojson_path,
    mask_png_path=mask_png_path,
    band="nir",
    threshold=128,
    invert=False,
    resampling=Resampling.bilinear,
    debug=True,
)
result, mask_data = run_mask_transfer_pipeline(pipeline)

# %%
mask_out = output_dir / f"CEPD_{area_name.replace(' ', '_')}_source_{date}_applied_to_{other_date}.mask.tif"
overlay_out = output_dir / f"CEPD_{area_name.replace(' ', '_')}_source_{date}_applied_to_{other_date}.overlay.png"
# making the data more explicit here for clarity, but could also just pass result.masked and result.aligned 
# # directly to the export/overlay functions since they handle the 2D vs 3D logic internally
# image_to_export is masked and are the "valid pixels"
image_to_export = result.masked[0] if result.masked.ndim == 3 else result.masked
# image_to_overlay is just the coutout image on the channel we selected
image_to_overlay = result.aligned[0] if result.aligned.ndim == 3 else result.aligned

# %% [markdown]

# We are exporting two images. One is the actual mask that you would use for analysis that has the 
# same geospatial metadata as the other date's ortho and can be used as a mask in GIS software or for further analysis. 
# The other is a visualization overlay that you can open in an image viewer to visually check the quality of the mask transfer.
# The overlay is just the masked pixels drawn on top of the aligned image background, 
# so you can see where the masked pixels fall relative to the underlying ortho (and check for good alignment/transfer)
# without needing to open in GIS software. 
# %%
# You can use the mask to extract valid pixels from other channels of the same ortho
export_mask_as_geotiff(image_to_export, result.aligned_meta, mask_out)
save_mask_overlay_png(image_to_overlay, # bg_layer
                      mask_data,        # fg_layer
                      overlay_out,
                      image_nodata=result.masked_meta.get("nodata"),
)

print("ouput files")
print(f"{mask_out}")
print(f"{overlay_out}")
# %% [markdown]
# Now we can visuzalize the exported mask in rasterio to check that it looks correct. You should see the masked pixels 
# in the correct locations relative to the underlying ortho, and the overall shape should match the other date's ortho extent.
# %%
import rasterio
from rasterio.plot import show
# w
show(image_to_export)

# %% [markdown]
# Now we can the overlay. You should see the masked pixels drawn on top of the aligned image background,
# so you can visually check the quality of the mask transfer without needing to open in GIS software.
# %%
from PIL import Image
# Note that the overlay is just a visualization and does not contain geospatial metadata, 
# so it's not meant for analysis but just for quick visual checks.
Image.open(overlay_out)