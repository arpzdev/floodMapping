import sys, os, glob
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter, distance_transform_edt

from utils import load_config, ensure_dir

def read_tif(path):
    with rasterio.open(path) as ds:
        z = ds.read(1).astype(np.float32)
        nd = ds.nodata
        profile = ds.profile
        if nd is not None:
            z = np.where(z == nd, np.nan, z)
    return z, profile

def write_tif(path, arr, profile, nodata=-9999.0):
    prof = profile.copy()
    prof.update(dtype="float32", count=1, nodata=nodata, compress="lzw")
    out = arr.astype(np.float32)
    out = np.where(np.isfinite(out), out, nodata).astype(np.float32)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(out, 1)

def main(cfg_path: str):
    cfg = load_config(cfg_path)
    outdir = cfg["output_dir"]
    ensure_dir(outdir)

    # Use processed DEM if available
    dem_path = f"{outdir}/dem_utm.tif" if os.path.exists(f"{outdir}/dem_utm.tif") else cfg["dem_path"]
    z, profile = read_tif(dem_path)

    # Fill NaNs
    z = np.where(np.isfinite(z), z, np.nanmedian(z))

    # Smooth terrain a bit so flood looks natural
    zs = gaussian_filter(z, sigma=1.0)

    # Seeds: lowest 3% of elevations
    thresh = np.percentile(zs, 3)
    seeds = zs <= thresh

    # Distance from low areas (flood spreads outward)
    dist = distance_transform_edt(~seeds)  # distance in pixels

    # Normalize distance to 0..1
    distn = dist / (np.max(dist) + 1e-6)

    # Flood grows over time: 24 frames
    # You can tune these:
    max_depth = 0.6   # meters (visual)
    spread_strength = 2.2  # bigger = slower spread

    for hour in range(24):
        t = hour / 23.0  # 0..1

        # Front position expands with t
        front = np.clip(t ** 0.8, 0, 1)

        # Flood mask: everything within a growing radius from seeds
        mask = distn <= front

        # Depth higher near seeds / lower elevation:
        # Combine two effects: closeness to seeds + how low the cell is
        low_factor = np.clip((thresh - zs) / (np.std(zs) + 1e-6), 0, 2) / 2.0
        near_factor = np.clip(1 - distn / (front + 1e-6), 0, 1)

        h = max_depth * (0.35 * low_factor + 0.65 * near_factor)
        h = h * mask

        # Make it look smoother / watery
        h = gaussian_filter(h, sigma=1.0)
        h = np.clip(h, 0, max_depth)

        write_tif(f"{outdir}/depth_hour_{hour:02d}.tif", h, profile)

    # Also write a max depth
    files = sorted(glob.glob(f"{outdir}/depth_hour_*.tif"))
    hmax = None
    for f in files:
        with rasterio.open(f) as ds:
            a = ds.read(1).astype(np.float32)
            nd = ds.nodata
            if nd is not None:
                a = np.where(a == nd, np.nan, a)
        hmax = a if hmax is None else np.nanmax(np.stack([hmax, a]), axis=0)
    write_tif(f"{outdir}/max_depth.tif", hmax, profile)

    print("Dummy flood frames written to:", outdir)
    print("Now run: python .\\src\\animate.py .\\config.json")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python src/make_dummy_flood.py config.json")
    main(sys.argv[1])
