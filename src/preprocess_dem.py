import sys
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from pyproj import CRS, Transformer

from utils import load_config, ensure_dir, save_json

def guess_utm_epsg(lat, lon):
    zone = int((lon + 180) / 6) + 1
    return f"EPSG:{32600 + zone}" if lat >= 0 else f"EPSG:{32700 + zone}"

def dem_center_latlon(ds):
    b = ds.bounds
    cx = (b.left + b.right) / 2.0
    cy = (b.bottom + b.top) / 2.0
    crs = CRS.from_user_input(ds.crs)
    if crs.is_geographic:
        lon, lat = cx, cy
    else:
        tf = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True)
        lon, lat = tf.transform(cx, cy)
    return float(lat), float(lon)

def main(cfg_path: str):
    cfg = load_config(cfg_path)
    outdir = cfg["output_dir"]
    ensure_dir(outdir)

    src_path = cfg["dem_path"]
    force = bool(cfg.get("force_reproject_to_utm", True))
    forced_epsg = cfg.get("utm_epsg")

    with rasterio.open(src_path) as src:
        if src.crs is None:
            raise ValueError("DEM has no CRS.")
        src_crs = CRS.from_user_input(src.crs)

        if (not force) and (not src_crs.is_geographic):
            # already metric-ish
            dst_path = f"{outdir}/dem_metric.tif"
            # copy without changes
            profile = src.profile
            data = src.read(1)
            with rasterio.open(dst_path, "w", **profile) as dst:
                dst.write(data, 1)
            print("Copied DEM to:", dst_path)
            save_json(f"{outdir}/dem_info.json", {"dem_used": dst_path, "crs": str(src.crs)})
            return

        lat, lon = dem_center_latlon(src)
        dst_crs = forced_epsg or guess_utm_epsg(lat, lon)

        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )

        profile = src.profile.copy()
        profile.update(crs=dst_crs, transform=transform, width=width, height=height)

        dst_path = f"{outdir}/dem_utm.tif"
        with rasterio.open(dst_path, "w", **profile) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear
            )

        print("Reprojected DEM to:", dst_path)
        save_json(f"{outdir}/dem_info.json", {"dem_used": dst_path, "crs": dst_crs, "center_latlon": [lat, lon]})

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python src/preprocess_dem.py config.json")
    main(sys.argv[1])
