import rasterio
from rasterio.windows import from_bounds
import numpy as np

src_path = "balkumari_dem.tif"
dst_path = "balkumari_crop.tif"

# Balkumari approx center (you can tweak)
lat_c = 27.671
lon_c = 85.342

# Buffer in degrees (~2 km). 0.02° is about 2.2 km in latitude.
buf_deg = 0.02

left   = lon_c - buf_deg
right  = lon_c + buf_deg
bottom = lat_c - buf_deg
top    = lat_c + buf_deg

with rasterio.open(src_path) as src:
    win = from_bounds(left, bottom, right, top, transform=src.transform)
    win = win.round_offsets().round_lengths()

    data = src.read(1, window=win)
    transform = src.window_transform(win)

    profile = src.profile.copy()
    profile.update({
        "height": data.shape[0],
        "width": data.shape[1],
        "transform": transform
    })

    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(data, 1)

print("Wrote:", dst_path, "shape:", data.shape)
